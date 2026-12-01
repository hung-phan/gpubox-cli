@AGENTS.md

## Claude Code notes

- Filter long command and test output (`| tail`, `rg`) instead of reading it whole; the test and build logs are large.
- Run paid real-cloud tiers in the background with their log in `/tmp`, then run `python -m tests.reaper.reap --verify` when they end.
- Subagents edit only their assigned files and never commit; the main session commits.
