# Agent skill for coding assistants

`metabo-depthcharge` ships an agent skill: a single Markdown file,
[`metabo_depthcharge/skill/SKILL.md`](https://github.com/bittremieuxlab/metabo-depthcharge/blob/main/metabo_depthcharge/skill/SKILL.md),
written for AI coding assistants such as Claude Code. It tells an agent what the package
implements and how it should use the package.

## Installing it for Claude Code

Claude Code picks up skills from `~/.claude/skills/<name>/SKILL.md` (all projects) or from
`.claude/skills/<name>/SKILL.md` inside a project. Copy it from your installed version:

```bash
SKILL_DIR=$(python -c "import metabo_depthcharge, pathlib; print(pathlib.Path(metabo_depthcharge.__file__).parent / 'skill')")
mkdir -p ~/.claude/skills/metabo-depthcharge
cp "$SKILL_DIR/SKILL.md" ~/.claude/skills/metabo-depthcharge/
```

Other assistants that read Markdown instructions can be pointed at the same file.
