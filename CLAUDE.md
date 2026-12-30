# CLAUDE.md

A fast, dark-themed scanner app for Linux.

## Git workflow
- Solo project: commit and push directly to `main`. No feature branches or PRs
  unless the owner explicitly asks.
- If the session starts on its own branch (common in Claude Code on the web), don't
  commit to or push that branch. Commit on `main` (or push with `git push origin HEAD:main`).
