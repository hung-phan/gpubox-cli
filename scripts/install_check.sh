#!/usr/bin/env bash
# What a person does first: `uv tool install <path-to-clone>`, then run gpubox. Every other test runs from the source
# tree, so only this proves the installed command works. Run it before a release, and after any change to pyproject's
# packaging or to a file gpubox reads at runtime.
#
# It installs into a directory of its own (never ~/.local/bin), runs with a HOME of its own (never the person's
# ~/.gpubox), makes no AWS call that needs credentials, and costs nothing. It reaches the Hugging Face Hub once, for
# `gpubox init`.
#
# Usage: scripts/install_check.sh [work-dir]        (default: build/install-check)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${1:-$REPO/build/install-check}"
MODEL="sentence-transformers/all-MiniLM-L6-v2"  # small, ungated, embeddings: one Hub read, no download

rm -rf "$WORK/tools" "$WORK/bin" "$WORK/home" "$WORK/app"
mkdir -p "$WORK"/{tools,bin,home,app}
cd "$WORK"

export UV_TOOL_DIR="$WORK/tools" UV_TOOL_BIN_DIR="$WORK/bin" HOME="$WORK/home"
unset AWS_PROFILE AWS_CONFIG_FILE AWS_SHARED_CREDENTIALS_FILE AWS_DEFAULT_REGION || true
export AWS_REGION=us-east-1
G="$WORK/bin/gpubox"

step() { printf '\n=== %s ===\n' "$1"; }
fail() { printf 'install check FAILED: %s\n' "$1" >&2; exit 1; }

step "uv tool install $REPO"
uv tool install "$REPO" 2>&1 | tail -2

step "the command runs"
[ -x "$G" ] || fail "no gpubox at $G"
"$G" --version

step "every file a command reads is installed"
PKG="$(ls -d "$WORK"/tools/gpubox-cli/lib/python*/site-packages/gpubox)"  # uv names the tool dir after the distribution
for f in instances.json engines.lock.json cfn/bootstrap.yaml ui/static infra/lib infra/package.json \
         templates serve_runtime contracts/examples engines/freeze; do
    [ -e "$PKG/$f" ] || fail "the wheel has no $f"
    printf '  ok   %s\n' "$f"
done

step "doctor tells a new user what to do"
# No region and no credentials yet: doctor must fail the region check with a fix, and never crash. It exits 10 for a
# failed check, which is the answer we want here, so neither call may end the script (set -e, and pipefail).
{ AWS_REGION= "$G" doctor 2>&1 || true; } | tail -12
AWS_REGION= "$G" doctor --json > doctor.json 2>&1 || true
python3 - <<'PY' || exit 1
import json, sys
d = json.load(open("doctor.json"))
checks = {c["name"]: c for c in d["checks"]}
region = checks.get("region", {})
if region.get("status") != "fail" or not region.get("fix"):
    sys.exit(f"doctor's region check should fail with a fix, got {region}")
print(f"  ok   region fails with a fix; {len(checks)} checks ran")
PY

step "init writes an app (one Hub read)"
"$G" init "$MODEL" --dir app --json > init.json
python3 - <<'PY' || exit 1
import json, sys
d = json.load(open("init.json"))
for k in ("deployment", "app_dir", "task", "engine", "routes"):
    if not d.get(k):
        sys.exit(f"init's document has no {k}: {d}")
print(f"  ok   {d['deployment']}: task {d['task']} on {d['engine']}, routes {d['routes']}")
PY

step "plan without credentials says what to do"
"$G" plan --dir app > plan.txt 2>&1 || true
grep -q "no-credentials" plan.txt || fail "plan should refuse with no-credentials: $(tail -3 plan.txt)"
grep -q "fix:" plan.txt || fail "plan's refusal has no fix line"
printf '  ok   %s\n' "$(grep -o 'preflight/[a-z-]*' plan.txt | head -1)"

step "the UI refuses without a terminal, and says who runs it"
"$G" ui > ui.txt 2>&1 || true
grep -q "no-tty" ui.txt || fail "gpubox ui should refuse without a TTY: $(tail -2 ui.txt)"
printf '  ok   %s\n' "$(grep -o 'preflight/no-tty.*' ui.txt | head -1 | cut -c1-70)"

printf '\ninstall check passed: gpubox installs from a clone and runs.\n'
printf 'Nothing of it is left outside %s; remove it with: rm -rf %s\n' "$WORK" "$WORK"
