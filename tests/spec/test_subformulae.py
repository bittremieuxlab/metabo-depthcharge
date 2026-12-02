"""Tests for :mod:`metabo_depthcharge.spec.subformulae`."""

import numpy as np
import pytest

from metabo_depthcharge.mist_cf.common import chem_utils
from metabo_depthcharge.mist_cf.common.chem_utils import (
    ELEMENT_DIM,
    formula_mass,
    ion_to_mass,
)
from metabo_depthcharge.spec.subformulae import (
    ADDUCT_CARRIER,
    MAX_RDBE_GAIN,
    NO_CARRIER,
    PROTON_CARRIER,
    assign_peak_subformulae,
    carrier_ion,
    carriers,
    formula_to_dense,
    plausible_subformulae,
    rdbe,
)


def test_formula_to_dense():
    dense = formula_to_dense("C9H8O4")
    assert dense.dtype == np.int16
    assert dense.shape == (ELEMENT_DIM,)
    assert dense.sum() == 9 + 8 + 4  # total atom count

    assert formula_to_dense("").sum() == 0  # empty formula -> all-zero vector

    with pytest.raises(KeyError):
        formula_to_dense("Zn2")  # Zn is not a supported element


def test_assign_peak_subformulae():
    formula = "C9H8O4"
    parent = formula_to_dense(formula)
    matched_mz = formula_mass(formula) + ion_to_mass["[M+H]+"]
    mz = np.array([matched_mz, 9999.0])  # one matching peak, one far off

    vectors, parent_vec, valid = assign_peak_subformulae(mz, formula, "[M+H]+")
    np.testing.assert_array_equal(parent_vec, parent)
    assert valid.tolist() == [True, False]
    assert vectors.shape == (2 * ELEMENT_DIM,)
    # [M+H]+ matches the parent formula itself
    np.testing.assert_array_equal(vectors[:ELEMENT_DIM], parent)
    np.testing.assert_array_equal(vectors[ELEMENT_DIM:], np.zeros(ELEMENT_DIM))

    # every fallback path (bad/empty formula, bad/empty adduct, no peaks)
    # returns all-zero vectors and an all-False valid mask
    fallback_cases = [
        (mz, "", "[M+H]+"),
        (mz, "Zn2", "[M+H]+"),
        (mz, formula, ""),
        (mz, formula, "NOT-AN-ADDUCT"),
        (np.array([]), formula, "[M+H]+"),
    ]
    for args in fallback_cases:
        v, _p, val = assign_peak_subformulae(*args)
        assert not val.any()
        assert (v == 0).all()


def test_assign_peak_subformulae_either_carrier():
    """An [M+NH4]+ fragment that shed NH3 carries a plain proton; a formate
    adduct's fragment lacks one. Both match under the plain carrier."""
    formula = "C9H8O4"  # aspirin
    frag = (
        formula_mass("C7H6O3") + ion_to_mass["[M+H]+"]
    )  # salicylic acid (ketene loss), [F+H]+
    _v, _p, valid = assign_peak_subformulae(np.array([frag]), formula, "[M+NH4]+")
    assert valid.all()
    own = (
        formula_mass(formula) + ion_to_mass["[M+H3N+H]+"]
    )  # the intact adduct still matches
    _v, _p, valid = assign_peak_subformulae(np.array([own]), formula, "[M+NH4]+")
    assert valid.all()
    deprot = formula_mass("C7H6O3") + ion_to_mass["[M-H]-"]
    _v, _p, valid = assign_peak_subformulae(np.array([deprot]), formula, "[M+HCOOH-H]-")
    assert valid.all()


def test_assign_peak_subformulae_records_carriers():
    """return_carriers says per peak whether a plain proton or the adduct matched."""
    formula, frag = "C9H8O4", "C7H6O3"
    mz = np.array(
        [
            formula_mass(frag) + ion_to_mass["[M+H]+"],  # shed Na, took a proton
            formula_mass(frag) + ion_to_mass["[M+Na]+"],  # kept the Na
            9999.0,  # unmatched
        ]
    )
    vecs, _p, valid, peak_carriers = assign_peak_subformulae(
        mz, formula, "[M+Na]+", return_carriers=True
    )
    assert valid.tolist() == [True, True, False]
    assert peak_carriers.dtype == np.int8
    assert peak_carriers.tolist() == [PROTON_CARRIER, ADDUCT_CARRIER, NO_CARRIER]
    vecs = vecs.reshape(-1, ELEMENT_DIM)
    np.testing.assert_array_equal(vecs[0], formula_to_dense(frag))
    np.testing.assert_array_equal(vecs[1], formula_to_dense(frag))

    # the ions behind the codes reproduce the peaks' m/z
    for i in range(2):
        ion = carrier_ion("[M+Na]+", int(peak_carriers[i]))
        assert formula_mass(frag) + ion_to_mass[ion] == pytest.approx(mz[i])

    # [M+H]+: the adduct is the plain proton, so every match is PROTON_CARRIER
    _v, _p, _val, peak_carriers = assign_peak_subformulae(
        mz[:1], formula, "[M+H]+", return_carriers=True
    )
    assert peak_carriers.tolist() == [PROTON_CARRIER]

    # fallbacks return all-NO_CARRIER, and the default stays a 3-tuple
    _v, _p, _val, peak_carriers = assign_peak_subformulae(
        mz, "", "[M+Na]+", return_carriers=True
    )
    assert (peak_carriers == NO_CARRIER).all()
    assert len(assign_peak_subformulae(mz, formula, "[M+Na]+")) == 3


def test_carriers_per_adduct():
    assert carriers("[M+H]+") == [PROTON_CARRIER]
    assert carriers("[M-H]-") == [PROTON_CARRIER]
    assert carriers("[M]+") == [ADDUCT_CARRIER]
    assert carriers("[M+Na]+") == [PROTON_CARRIER, ADDUCT_CARRIER]
    assert carriers("[M+NH4]+") == [PROTON_CARRIER, ADDUCT_CARRIER]  # alias
    assert carrier_ion("[M+NH4]+", ADDUCT_CARRIER) == "[M+H3N+H]+"
    assert carrier_ion("[M+Cl]-", PROTON_CARRIER) == "[M-H]-"


def test_plausible_subformulae_rdbe_window():
    parent = formula_to_dense("C9H8O4")  # RDBE 6
    subsets, masses = plausible_subformulae(parent)
    r = rdbe(subsets.astype(float))
    assert r.min() >= 0 and r.max() <= 6 + MAX_RDBE_GAIN
    assert len(masses) == len(subsets)
    as_rows = {tuple(s) for s in subsets}
    assert tuple(formula_to_dense("C7H5O2")) in as_rows  # RDBE 5.5: kept
    assert (
        tuple(formula_to_dense("C9O4")) not in as_rows
    )  # H-stripped, RDBE 10: dropped
    assert tuple(formula_to_dense("CH8")) not in as_rows  # RDBE -2: dropped
    # an intrinsically charged precursor (RDBE < 0) keeps its own formula
    choline = formula_to_dense("C5H14NO")  # RDBE -0.5
    assert tuple(choline) in {tuple(s) for s in plausible_subformulae(choline)[0]}
    assert rdbe(formula_to_dense("SiH4").astype(float)) == 0  # Si counts as tetravalent


def test_assign_peak_subformulae_enumeration_failure(monkeypatch):
    def boom(_parent):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "metabo_depthcharge.spec.subformulae.plausible_subformulae", boom
    )

    formula = "C9H8O4"
    parent = formula_to_dense(formula)
    vectors, parent_vec, valid = assign_peak_subformulae(
        np.array([100.0, 200.0]), formula, "[M+H]+"
    )
    np.testing.assert_array_equal(parent_vec, parent)  # already computed before the try
    assert not valid.any()
    assert (vectors == 0).all()


def test_mistcf_assign_subforms_fragment_ions():
    """mist-cf's assignment records the ion each peak matched; on a tie (the
    same ion read two ways) the plain-proton reading wins."""
    formula = "C9H9NO4"
    frag = (
        formula_mass("C7H6O3") + ion_to_mass["[M+H]+"]
    )  # no N: only the plain reading fits
    tie = formula_mass(formula) + ion_to_mass["[M+H]+"]  # = C9H6O4 + NH4
    spec = np.array([[frag, 1.0], [tie, 0.5]])
    for assign in (chem_utils.assign_subforms, chem_utils.assign_subforms_mitm):
        tbl = assign(formula, spec, "[M+H3N+H]+")["output_tbl"]
        assert [formula_to_dense(f).tolist() for f in tbl["formula"]] == [
            formula_to_dense("C7H6O3").tolist(),
            formula_to_dense(formula).tolist(),
        ]
        assert tbl["ions"] == ["[M+H]+", "[M+H]+"]
        np.testing.assert_allclose(tbl["mono_mass"], spec[:, 0], atol=1e-9)
    # an intrinsic charge keeps its own ion
    assert chem_utils.fragment_ions("[M]+") == ["[M]+"]
    assert chem_utils.fragment_ions("[M+H3N+H]+") == ["[M+H]+", "[M+H3N+H]+"]


def test_mistcf_mitm_matches_full_enumeration():
    rng = np.random.default_rng(0)
    for formula in ["C20H25N3O", "C16H13ClN2O", "C33H35FN2O5"]:
        dense = formula_to_dense(formula)
        for ion in ["[M+H3N+H]+", "[M+HCOOH-H]-", "[M+Cl]-", "[M+Na]+"]:
            subs = rng.integers(0, dense + 1, size=(30, ELEMENT_DIM))
            ions = rng.choice(chem_utils.fragment_ions(ion), size=30)
            mz = subs @ chem_utils.VALID_MONO_MASSES + np.array(
                [ion_to_mass[i] for i in ions]
            )
            mz = mz[mz > 20] * (1 + rng.normal(0, 3e-6, (mz > 20).sum()))
            spec = np.stack([mz, np.ones_like(mz)], 1)
            full = chem_utils.assign_subforms(formula, spec, ion)["output_tbl"]
            mitm = chem_utils.assign_subforms_mitm(formula, spec, ion)["output_tbl"]
            assert full["formula"] == mitm["formula"] and full["ions"] == mitm["ions"]
