"""Peak subformula assignment, after MIST, with two changes: a peak may carry the
adduct or a plain proton gained/lost (NH4+, formate and Cl- adducts mostly shed
the adduct before fragmenting), and a subformula's RDBE must lie in a broad
window around its precursor's."""

import numpy as np

from metabo_depthcharge.mist_cf.common.chem_utils import (
    ELEMENT_DIM,
    ELEMENT_VECTORS,
    ION_LST,
    MAX_RDBE_GAIN,  # noqa: F401  (re-exported)
    clipped_ppm,
    closest_subforms,
    fragment_ions,
    get_all_subsets_dense,
    ion_remap,
    ion_to_mode,
    rdbe,  # noqa: F401  (re-exported)
)
from metabo_depthcharge.mist_cf.common.chem_utils import (
    formula_to_dense as _formula_to_dense,
)


#: Per-peak charge carrier codes, as stored in ``{name}_subformula_carrier``
#: (:meth:`~metabo_depthcharge.datasets.SpectrumDataset.add_subformulae`).
NO_CARRIER = 0  #: peak has no subformula
PROTON_CARRIER = 1  #: a plain proton gained (positive mode) or lost (negative mode)
ADDUCT_CARRIER = (
    2  #: the precursor's own adduct (only when it differs from a plain proton)
)


def carrier_ion(adduct: str, carrier: int) -> str:
    """The ion (mist-cf name, e.g. ``"[M+H]+"``) a fragment of an ``adduct``
    precursor has under ``carrier`` (:data:`PROTON_CARRIER` or
    :data:`ADDUCT_CARRIER`). Its mass is ``chem_utils.ion_to_mass[ion]``."""
    adduct = ion_remap.get(adduct, adduct)
    if carrier == ADDUCT_CARRIER:
        return adduct
    if carrier == PROTON_CARRIER:
        return "[M+H]+" if ion_to_mode[adduct] == "pos" else "[M-H]-"
    raise ValueError(f"no ion for carrier {carrier}")


def carriers(adduct: str) -> list[int]:
    """Carrier codes a fragment of an ``adduct`` precursor may have, in the
    order :func:`~metabo_depthcharge.mist_cf.common.chem_utils.fragment_ions`
    tries them: ``[PROTON_CARRIER, ADDUCT_CARRIER]``, or one of them when the
    adduct is a plain proton (``[M+H]+``, ``[M-H]-``) or an intrinsic charge
    (``[M]+``, ``[M]-``)."""
    adduct = ion_remap.get(adduct, adduct)
    return [
        PROTON_CARRIER if ion == carrier_ion(adduct, PROTON_CARRIER) else ADDUCT_CARRIER
        for ion in fragment_ions(adduct)
    ]


def plausible_subformulae(parent_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every sub-multiset of ``parent_vec`` with an RDBE in
    ``[min(0, RDBE(parent)), RDBE(parent) + MAX_RDBE_GAIN]``, and its mass.

    The same candidates mist-cf's subformula assignment uses
    (:func:`~metabo_depthcharge.mist_cf.common.chem_utils.rdbe_window`).

    Returns
    -------
    subsets : np.ndarray
        ``(S, ELEMENT_DIM)`` int16.
    masses : np.ndarray
        ``(S,)`` monoisotopic neutral masses.
    """
    subsets, masses = get_all_subsets_dense(parent_vec, ELEMENT_VECTORS)
    return subsets.astype(np.int16), masses


def formula_to_dense(formula: str) -> np.ndarray:
    """Convert a molecular formula string to a bag-of-atoms count vector as in MIST-CF.

    Parses ``formula`` into per-element atom counts: a dense vector of length
    ``ELEMENT_DIM`` (18). This is the representation consumed by
    :class:`~metabo_depthcharge.encoders.SubformulaEncoder`, and the building
    block applied per peak by :func:`assign_peak_subformulae`.

    Vector positions correspond, in order, to the supported elements::

        C, N, P, O, S, Si, I, H, Cl, F, Br, B, Se, Fe, Co, As, K, Na

    Thin wrapper around the vendored MIST-CF implementation
    (``metabo_depthcharge.mist_cf.common.chem_utils.formula_to_dense``).

    Parameters
    ----------
    formula : str
        Molecular formula, e.g. ``"C9H8O4"``. An empty string yields an
        all-zero vector.

    Returns
    -------
    np.ndarray
        Bag-of-atoms counts, shape ``(ELEMENT_DIM,)``, dtype ``int16``.

    Raises
    ------
    KeyError
        If ``formula`` references an element outside the supported set above.

    Examples
    --------
    >>> formula_to_dense("C9H8O4")
    array([9, 0, 0, 4, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=int16)
    """
    return _formula_to_dense(formula).astype(np.int16)


def assign_peak_subformulae(
    mz: np.ndarray,
    formula: str,
    adduct: str,
    ppm: float = 10.0,
    return_carriers: bool = False,
) -> tuple[np.ndarray, ...]:
    """Assign MIST-CF-style subformulae to spectrum peaks.

    For each peak, finds the closest subformula of ``formula`` within
    ``ppm`` and records its bag-of-atoms vector. Unmatched peaks get a
    zero vector. Candidates are the :func:`plausible_subformulae` (RDBE
    window), ionized with either charge carrier: ``adduct`` itself, or a
    plain proton gained (positive mode) or lost (negative mode), as in
    mist-cf (:func:`~metabo_depthcharge.mist_cf.common.chem_utils.closest_subforms`).
    With ``return_carriers=True``, also returns which carrier matched each
    peak. Returns zero vectors for empty, invalid, or unsupported
    formula/adduct combinations.

    Parameters
    ----------
    mz : np.ndarray
        Peak m/z values, shape ``(N_peaks,)``.
    formula : str
        Precursor molecular formula, e.g. ``"C9H8O4"``.
    adduct : str
        Adduct string, e.g. ``"[M+H]+"``.
    ppm : float
        Mass tolerance in ppm for subformula matching.
    return_carriers : bool
        Also return the per-peak charge carriers (fourth output).

    Returns
    -------
    vectors : np.ndarray
        Flattened bag-of-atoms vectors, shape ``(N_peaks * ELEMENT_DIM,)``,
        dtype ``int16``. Zero for unmatched peaks.
    parent_vec : np.ndarray
        Parent formula bag-of-atoms, shape ``(ELEMENT_DIM,)``, dtype ``int16``.
        Zero if formula is empty or invalid.
    valid : np.ndarray
        Boolean mask, shape ``(N_peaks,)``. ``True`` for peaks that were
        matched to a subformula within ``ppm``.
    carriers : np.ndarray
        Only with ``return_carriers=True``. Shape ``(N_peaks,)``, dtype
        ``int8``: :data:`PROTON_CARRIER` or :data:`ADDUCT_CARRIER` for matched
        peaks, :data:`NO_CARRIER` for the rest. :func:`carrier_ion` gives the
        matching ion.

    See Also
    --------
    ~metabo_depthcharge.datasets.SpectrumDataset.add_subformulae : Dataset-level
        method that applies this per spectrum across a whole ``SpectrumDataset``,
        baking the results into ``{name}_subformula_vec`` and
        ``{name}_parent_formula_vec`` columns.
    """
    n_peaks = len(mz)
    vectors = np.zeros((n_peaks, ELEMENT_DIM), dtype=np.int16)
    parent_vec = np.zeros(ELEMENT_DIM, dtype=np.int16)
    valid = np.zeros(n_peaks, dtype=bool)
    peak_carriers = np.full(n_peaks, NO_CARRIER, dtype=np.int8)

    def result():
        out = (vectors.flatten(), parent_vec, valid)
        return out + (peak_carriers,) if return_carriers else out

    if not isinstance(formula, str) or not formula:
        return result()
    try:
        parent_vec = formula_to_dense(formula)
    except Exception:
        return result()

    if not isinstance(adduct, str) or not adduct:
        return result()

    adduct = ion_remap.get(adduct, adduct)
    if adduct not in ION_LST or n_peaks == 0:
        return result()

    try:
        cross_prod, masses = plausible_subformulae(parent_vec)
    except Exception:
        return result()

    # either charge carrier: the adduct, or a plain proton gained/lost
    best_inds, min_abs_diff, ions = closest_subforms(mz, masses, adduct)
    rel_diff = clipped_ppm(min_abs_diff, mz)

    valid = rel_diff < ppm
    vectors[valid] = cross_prod[best_inds[valid]].astype(np.int16)
    proton = carrier_ion(adduct, PROTON_CARRIER)
    peak_carriers[valid] = np.where(
        ions[valid] == proton, PROTON_CARRIER, ADDUCT_CARRIER
    )
    return result()
