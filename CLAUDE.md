@AGENTS.md

# Claude Code Adapter

`AGENTS.md` is the canonical agent contract for `vllm-musa` (shared with
Antigravity and Codex).

- Repository skills live under `.claude/skills/<name>/SKILL.md` and are mirrored
  via relative symlinks under `.agents/skills/<name>` — keep both paths in sync
  whenever adding or renaming a skill.
- Read `.claude/skills/vllm-pin-upgrade/SKILL.md` before bumping
  `third_party/PINS`, and `.claude/skills/musa-patch-series/SKILL.md` before
  editing or backporting entries under `vllm_musa/patches/`.
