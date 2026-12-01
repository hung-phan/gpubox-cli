"""The gpubox-deploy skill pack's contracts: the layout `npx skills add` installs from, the frontmatter it reads, and
what the pack's text must resolve to (a command or flag the CLI has, an error code or key `src/gpubox/` has, a link,
a consent row, an option the agent may use). The pack's wording is not pinned here: a document is rewritten often, so
a test that pins a phrase would turn every improvement into a failure.

gpubox installs nothing: the person runs `npx skills add <path-to-clone> --skill gpubox-deploy`. The installer
(vercel-labs/skills) finds `skills/<name>/SKILL.md`, matches `--skill` against the frontmatter's `name`, and copies
the whole directory into each agent's skills folder, so the directory stays small and self-contained: SKILL.md, a core
of at most CORE_MAX bytes, plus `references/*.md` read on demand. Nothing here reads a file larger than MAX_FILE:
sizes come from lstat first.
"""

import json
import os
import re
from pathlib import Path

import pytest
import typer
import yaml

from gpubox import __version__
from gpubox.cli import app
from tests.unit.test_no_model_specific_code import hits

REPO = Path(__file__).resolve().parents[2]
SKILLS = REPO / "skills"
SKILL = SKILLS / "gpubox-deploy" / "SKILL.md"
REFERENCES = SKILL.parent / "references"
# M3a: the core every trigger loads (skill-pack review finding 2: about 12 KB, the rest in references read on demand).
# Move text to a reference before raising either cap.
# 2026-11-17, 12 -> 13 KiB: trials 24 and 25 each found the core missing one clause an agent needed where it stood (a
# cheaper type is a warning, not a `cost:` line; the time line is an estimate; a Bedrock model in the person's own
# account is in scope). Their detail went to references first (engines.md's sizing section, keep-warm.md's wake line,
# deploy-details.md's estimate section); what is left is the procedure, and the human has called this cap no blocker.
# 2026-11-19, 13 -> 14 KiB: the cold-start trials. Two agents, each reading only this pack and holding no AWS
# credentials, reached a gpubox.toml and then stopped for good -- one at `plan` (init had recorded no region and said
# nothing), one on a CPU after the person asked for a GPU. What they needed was in the core's own steps: ask for a
# region at init, what runs before an account exists, which half of a two-part fix is the agent's, and that a blank
# app has no model to size. The detail went to references (setup.md's account path, keep-warm.md's measured tail,
# write-the-app.md's GPU line, calling.md's service caller); the steps are what grew.
CORE_MAX = 14 * 1024
# keep-warm (human, 2026-10-24: "remember to document those option to skill so client will be aware of them"): the
# new references/keep-warm.md took the pack past 120 KiB
# M4b's merge (2026-10-25): EKS's reference (lifecycle, GPU, LLM, S3, logs, ui, doctor) beside keep-warm's took it past
# 128 KiB; references are read on demand, the core is the cap that bounds every load
# 2026-11-03: the first-user trials' call and teardown steps; references are read on demand, CORE_MAX bounds every load
# 2026-11-04 (human: "support custom model ... multi-model, and pipeline and the skill"): trust_remote_code,
# init --custom and the several-models guide; references are read on demand, CORE_MAX bounds every load
# 2026-11-09 (human: "make this configurable, so user can decide"): GPU partitions (MIG) in several-models; references
# are read on demand, CORE_MAX bounds every load
# 2026-11-09 (human: "we can test with hyperpod"): [eks] partition and cluster create --mig in eks; references are
# read on demand, CORE_MAX bounds every load
# 2026-11-15: gpubox ui's page runs a video or image job (calling.md); references are read on demand, CORE_MAX bounds
# every load
# 2026-11-17, 165 -> 168 KiB: trials 24 and 25 put their detail in references instead of the core (model sizing,
# the wake default, the plan's estimates, and Bedrock's admin step). A reference is read on demand, so the pack bounds
# what is installed, not what every trigger loads; CORE_MAX is the cap that bounds that.
# 2026-11-18, 168 -> 172 KiB: the nested-request shape a diffusion model can want, measured when the generic fields
# were all refused in turn. The human ruled the pack size is not a concern (2026-11-17), and CORE_MAX still bounds
# what a trigger loads, so the room goes to a measured refusal rather than into trimming prose that earns its place.
# 2026-11-19, 172 -> 177 KiB: the cold-start trials' references -- setup.md's "no AWS account set up yet" path,
# calling.md's section for a service that calls the endpoint (the thing the second trial's user actually asked for
# and the pack never answered), keep-warm.md's measured tail, write-the-app.md's GPU and pickle lines. References
# are read on demand; CORE_MAX is the cap that bounds every load.
# 2026-11-22, 177 -> 178 KiB: deploy-details.md says that `recommend` reads neither the quotas nor the stack's
# AllowedInstanceTypes, because it makes no AWS call. Measured that day: every type the ranking put first was one the
# account's stack refuses, and an agent that sets instance_type from a row stops the deploy.
PACK_MAX = 178 * 1024
README = REPO / "README.md"
MAX_FILE = 64 * 1024  # "nothing large": the installer copies the whole directory into every project it serves
DESCRIPTION_MAX = 1024  # the Agent Skills spec's cap on `description`
CLI = typer.main.get_command(app)


def skill_files() -> list[Path]:
    return sorted(p for p in SKILLS.rglob("*") if p.is_file() and not p.is_symlink())


def pack_files() -> list[Path]:
    """What an agent can read of the skill: SKILL.md, then each references/*.md. M3a: the pins read the whole pack, so
    text can move to a reference; the rules every trigger loads are still read from SKILL.md alone."""
    return [SKILL, *sorted(REFERENCES.glob("*.md"))]


def pack() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in pack_files())


def frontmatter(text: str) -> dict:
    """The YAML between the first two `---` lines, as the installer reads it (a YAML block, parsed as YAML)."""
    lines = text.splitlines()
    assert lines[0] == "---", "SKILL.md starts with its frontmatter"
    end = lines.index("---", 1)
    meta = yaml.safe_load("\n".join(lines[1:end]))
    assert isinstance(meta, dict), meta
    return meta


def code(text: str) -> list[str]:
    """The text's code: each line of a fenced block (a shell comment is prose, so it goes) and each inline code span,
    a span that wraps across lines included."""
    out, prose = [], []
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            out.append(line.split(" #")[0])
        else:
            prose.append(line)
    return out + re.findall(r"`([^`]+)`", "\n".join(prose))


def options(cmd) -> set[str]:
    return {o for p in cmd.params for o in (*p.opts, *p.secondary_opts)} | {"--help"}


def unknown(words: list[str]) -> str | None:
    """What in `gpubox <words>` the CLI doesn't have (a command, a subcommand or a flag), or None. A placeholder such
    as `<dir>` and every argument are left alone (a placeholder where a command goes names none), and each flag is
    checked against the command it follows. (Typer ships its own click, so a group is whatever has `commands`.)"""
    cmd = CLI
    path = ["gpubox"]
    for w in words:
        if w.startswith("<"):
            if getattr(cmd, "commands", None) is not None:
                return None
            continue
        if w.startswith("-"):
            flag = w.split("=")[0]
            if flag not in options(cmd) | options(CLI):
                return f"{' '.join(path)} has no {flag}"
        elif (sub := getattr(cmd, "commands", None)) is not None:
            if w not in sub:
                return f"{' '.join(path)} has no command {w!r}"
            cmd = sub[w]
            path.append(w)
    return None


def invocations(text: str) -> list[list[str]]:
    """Each `gpubox ...` in the text's code, as the words after `gpubox`. A bare `gpubox` (the stack or the role)
    names no command."""
    out = []
    for snippet in code(text):
        words = snippet.split()
        out += [words[i + 1 :] for i, w in enumerate(words) if w == "gpubox" and words[i + 1 :]]
    return out


# ---- the layout and the frontmatter --------------------------------------------------------------------------------


def test_the_frontmatter_parses_and_its_name_is_the_directorys():
    meta = frontmatter(SKILL.read_text(encoding="utf-8"))
    assert set(meta) == {"name", "description"}
    assert isinstance(meta["name"], str) and meta["name"] == SKILL.parent.name == "gpubox-deploy"
    assert isinstance(meta["description"], str) and 0 < len(meta["description"]) <= DESCRIPTION_MAX


def layout(root: Path) -> dict[str, list[str]]:
    """Under `root`, by lstat (no link followed, no file read): each SKILL.md at any depth (the installer searches three
    levels deep, so one under `references/` is a second skill: T4 review M3), each symlink, each file over MAX_FILE,
    and each file that is neither a SKILL.md nor a `references/*.md` (a script, data)."""
    out: dict[str, list[str]] = {"skill_md": [], "links": [], "large": [], "other": []}
    for top, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(top) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                out["links"].append(rel)
                continue
            if name not in files:
                continue
            if path.lstat().st_size > MAX_FILE:
                out["large"].append(rel)
            parts = rel.split("/")
            if name == "SKILL.md":
                out["skill_md"].append(rel)
            elif not (len(parts) == 3 and parts[1] == "references" and name.endswith(".md")):
                out["other"].append(rel)
    return {k: sorted(v) for k, v in out.items()}


def test_skills_holds_one_skill_md_no_symlink_and_nothing_large():
    assert layout(SKILLS) == {"skill_md": ["gpubox-deploy/SKILL.md"], "links": [], "large": [], "other": []}


def test_the_core_and_the_pack_stay_in_budget():
    sizes = [p.lstat().st_size for p in pack_files()]  # SKILL.md first
    assert sizes[0] <= CORE_MAX, sizes[0]
    assert sum(sizes) <= PACK_MAX, sum(sizes)


def test_the_consent_table_lists_every_command_gpubox_approve_takes():
    """One list of the gated commands in the core: the rows of its Consent table are the --command values
    gpubox approve takes."""
    approve = getattr(CLI, "commands")["approve"]  # noqa: B009
    (choices,) = [list(getattr(p.type, "choices")) for p in approve.params if "--command" in p.opts]  # noqa: B009
    consent = SKILL.read_text(encoding="utf-8").split("\n## Consent\n", 1)[1].split("\n## ", 1)[0]
    rows = [r.split("|")[1] for r in consent.splitlines() if r.startswith("| `")]
    assert sorted(c for cell in rows for c in re.findall(r"`([a-z]+)`", cell)) == sorted(choices)


def test_the_layout_check_finds_a_link_a_large_file_and_a_script(tmp_path):
    skill = tmp_path / "gpubox-deploy"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: gpubox-deploy\ndescription: x\n---\n", encoding="utf-8")
    (skill / "references" / "big.md").write_bytes(b"x" * (MAX_FILE + 1))  # cap + 1, never read
    (skill / "references" / "ok.md").write_bytes(b"x" * MAX_FILE)
    (skill / "run.sh").write_text("true\n", encoding="utf-8")
    (skill / "out").symlink_to(tmp_path)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "SKILL.md").write_text("---\nname: other\ndescription: x\n---\n", encoding="utf-8")
    (skill / "references" / "SKILL.md").write_text("---\nname: hidden\ndescription: x\n---\n", encoding="utf-8")
    assert layout(tmp_path) == {
        "skill_md": ["gpubox-deploy/SKILL.md", "gpubox-deploy/references/SKILL.md", "other/SKILL.md"],
        "links": ["gpubox-deploy/out"],
        "large": ["gpubox-deploy/references/big.md"],
        "other": ["gpubox-deploy/run.sh"],
    }


def reference_problems(skill_dir: Path, repo: Path = REPO) -> list[str]:
    """What is wrong with the skill's `references/*.md` (T4 review I3): each must be linked from its SKILL.md
    (`](references/<name>.md)`), name no model or model library (test_no_model_specific_code's guard), and be no
    symlink and no file over MAX_FILE (sizes from lstat, before any read). Every gpubox command a reference names is
    checked like SKILL.md's (test_every_gpubox_command_named_exists_in_the_cli)."""
    folder = skill_dir / "references"
    if not folder.is_dir():
        return []
    linked = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    out = []
    for ref in sorted(folder.iterdir()):
        rel = f"references/{ref.name}"
        if ref.is_symlink():
            out.append(f"{rel}: a symlink")
        elif ref.lstat().st_size > MAX_FILE:
            out.append(f"{rel}: over {MAX_FILE} bytes")
        else:
            if f"]({rel})" not in linked:
                out.append(f"{rel}: SKILL.md doesn't link it")
            out += hits([ref], repo=repo)
    return out


def test_each_reference_is_linked_names_no_model_and_is_small():
    assert reference_problems(SKILL.parent) == []


def test_a_reference_that_names_no_command_passes_and_each_rule_catches_its_case(tmp_path):
    skill = tmp_path / "skills" / "gpubox-deploy"
    (skill / "references").mkdir(parents=True)
    links = "".join(f"- [{n}](references/{n}.md)\n" for n in ("speech", "named", "big", "out"))
    (skill / "SKILL.md").write_text(f"---\nname: gpubox-deploy\ndescription: x\n---\n{links}", encoding="utf-8")
    # Like task-endpoints' references: the task's routes and the runtime's paths, and no `gpubox <command>`.
    (skill / "references" / "speech.md").write_text(
        "# Speech in\n\nPOST `/v1/audio/transcriptions` takes the audio; the runtime is `gpubox_serve/asr.py`.\n",
        encoding="utf-8",
    )
    assert invocations((skill / "references" / "speech.md").read_text(encoding="utf-8")) == []
    assert reference_problems(skill, repo=tmp_path) == []
    (skill / "references" / "unlinked.md").write_text("# Not linked\n", encoding="utf-8")
    (skill / "references" / "named.md").write_text("# Serving whisper-large\n", encoding="utf-8")
    (skill / "references" / "big.md").write_bytes(b"x" * (MAX_FILE + 1))  # cap + 1, never read
    (skill / "references" / "out.md").symlink_to(tmp_path / "skills")
    assert reference_problems(skill, repo=tmp_path) == [
        "references/big.md: over 65536 bytes",
        "skills/gpubox-deploy/references/named.md:1: whisper",
        "references/out.md: a symlink",
        "references/unlinked.md: SKILL.md doesn't link it",
    ]


# ---- what the pack names must resolve to ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", [*skill_files(), README], ids=lambda p: p.relative_to(REPO).as_posix())
def test_every_gpubox_command_named_exists_in_the_cli(path):
    """Every `gpubox ...` that SKILL.md, each reference (M3a moves commands into them) and the README name exists in
    the CLI, each flag on the command it follows. SKILL.md and the README name at least one."""
    named = invocations(path.read_text(encoding="utf-8"))
    assert named or path.parent == REFERENCES, f"{path.name} names no gpubox command"
    assert [(" ".join(w), why) for w in named if (why := unknown(w))] == []


# Each label here is one the skill tells the agent to read from `gpubox plan`'s own lines (cli/lifecycle._plan_lines,
# pinned per target in baseline/*.json as `plan_text`), so naming a line only the approval card prints fails. A step
# that sent the agent to the card's `cost:` line had it relay no cheaper type at all, because `gpubox plan`, which is
# all the agent ever reads, prints `run cost:` instead.
PLAN_TEXT_LABELS = ("engine", "weights", "layout", "routes", "time", "run cost", "timeout", "access", "eval gate")


def test_every_plan_line_the_skill_sends_the_agent_to_is_printed_by_plan():
    """Every `<label>:` line the pack sends the agent to read is a line `gpubox plan` prints, and some fixture pins
    each candidate label, so the check can see it."""
    baseline = REPO / "tests" / "unit" / "baseline"
    pinned = [p for p in baseline.glob("*.json") if "plan_text" in json.loads(p.read_text(encoding="utf-8"))]
    assert pinned, "no baseline pins plan_text; plan_doc should record gpubox plan's own lines"
    printed = {
        label
        for p in pinned
        for line in json.loads(p.read_text(encoding="utf-8"))["plan_text"]
        for label in [line.strip().split(":")[0]]
        if ":" in line
    }
    prose = "".join(f.read_text(encoding="utf-8") for f in skill_files())
    named = {lab for lab in PLAN_TEXT_LABELS if f"`{lab}:`" in prose}
    assert sorted(named - printed) == [], "the skill sends the agent to a line gpubox plan doesn't print"
    # Every candidate is pinned by some fixture, the three conditional ones included: own weights
    # (sagemaker_own_weights), a gated repo (sagemaker_gated) and deploy --from-run (sagemaker_from_run). Without
    # this the check above would pass for a label no fixture exercises, which is how it would quietly weaken.
    assert sorted(set(PLAN_TEXT_LABELS) - printed) == [], "no fixture pins this line, so the check can't see it"


def test_every_code_and_key_the_pack_names_is_in_the_code():
    """M3a: every backticked kebab-case code (an error or a warning) and snake_case key the pack names is text that
    gpubox's code has, so a renamed code fails here, not in an agent's hands."""
    # shortcut: one-word keys (`ok`, `ts`) aren't checked, since any source text has them; check them against the
    # schemas in events.py if one ever drifts
    src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((REPO / "src" / "gpubox").rglob("*.py")))
    named = {s for s in code(pack()) if re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)+", s)}
    assert sorted(s for s in named if s not in src) == []


def test_every_link_in_the_pack_resolves():
    """A section that moves keeps its links: each relative .md link in SKILL.md or a reference names a pack file."""
    broken = [
        (p.name, target)
        for p in pack_files()
        for target in re.findall(r"\]\(([^)#:\s]+\.md)\)", p.read_text(encoding="utf-8"))
        if not (p.parent / target).is_file()
    ]
    assert broken == []


@pytest.mark.parametrize(
    "words,ok",
    [
        (["approve"], True),
        (["doctor", "--json"], True),
        (["--version"], True),
        (["bootstrap", "print"], True),
        (["events", "--dir", "<dir>", "--since", "<ts>", "--follow", "--json"], True),
        (["agent", "--", "claude"], False),
        (["skills", "install"], False),
        (["bootstrap", "apply"], False),
        (["approve", "--yes"], False),
        (["deploy", "--mfa-code", "1"], False),
        (["events", "--dir", "<dir>", "--wait"], False),  # a flag after a placeholder is still checked
        (["<command>", "--json"], True),  # a placeholder where a command goes names none
    ],
)
def test_the_command_check_knows_the_cli(words, ok):
    assert (unknown(words) is None) is ok, unknown(words)


def test_no_help_text_loses_a_bracket_to_rich_markup(gpubox_home):
    """`gpubox invoke --help` printed "instead of 's": Typer renders help as Rich markup, which ate `[invoke]` as a tag
    (skill-pack review, finding 10). Every command's and option's help keeps its text; a literal [ is written \\[."""
    from rich.text import Text
    from typer.testing import CliRunner

    def eaten(cmd, path: str) -> list[tuple[str, str]]:
        helps = [cmd.help or "", *(getattr(p, "help", None) or "" for p in cmd.params)]
        out = [(path, h) for h in helps if Text.from_markup(h).plain != h.replace("\\[", "[")]
        for name, sub in (getattr(cmd, "commands", None) or {}).items():
            out += eaten(sub, f"{path} {name}")
        return out

    assert eaten(CLI, "gpubox") == []
    r = CliRunner().invoke(app, ["invoke", "--help"], env={"HOME": str(gpubox_home), "COLUMNS": "200", "NO_COLOR": "1"})
    assert r.exit_code == 0 and "instead of [invoke]'s" in r.output, r.output


def test_the_skill_names_no_gpubox_version():
    """No gpubox version in the skill (the release starts at 0.1.0). An install older than the skill shows itself by
    refusing a command, option or key the skill names."""
    text = SKILL.read_text(encoding="utf-8")
    assert __version__ not in text and not re.search(r"gpubox \d+\.\d+", text)


def test_the_skill_names_every_scale_preset():
    """Every `[scale]` preset `config.PRESETS` offers is named in the pack: a preset the pack never names is one the
    agent cannot reach."""
    from gpubox import config

    text = " ".join(pack().split())
    for preset in config.PRESETS:
        assert f'"{preset}"' in text or f"`{preset}`" in text, preset


def test_the_diffusion_page_names_every_sglang_engine_arg():
    """Every `[engine_args]` key gpubox takes for SGLang is named on the page the agent reads for a job."""
    from gpubox.contracts.engine_args import SGLANG

    page = (REFERENCES / "diffusion.md").read_text(encoding="utf-8")
    assert [k for k in SGLANG if f"`{k}`" not in page] == []


def test_model_files_patterns_cross_slashes_and_match_with_case():
    """`weights.select`'s `patterns` (gpubox.toml `model_files`) match the whole path from the repo root: `*` crosses
    `/`, and a match is by case."""
    from gpubox.ship import weights

    files = [("unet/config.json", 1), ("UNET/config.json", 1), ("a.fp16.safetensors", 1)]
    assert weights.select(files, patterns=["*.json"]) == [("UNET/config.json", 1), ("unet/config.json", 1)]
    assert weights.select(files, patterns=["unet/*.json"]) == [("unet/config.json", 1)]


# What the skill pack deliberately never teaches the agent. gpubox keeps these for the person, and the pack says so:
# "Only the person approves", and never `gpubox approve`, `gpubox ui`, `gpubox config set` or `unset`. Documenting an
# option here would teach an agent to use it.
PERSON_ONLY = {
    "gpubox approve --refuse-damaged",  # approving at all is the person's
    "gpubox ui --port",  # the dashboard is the person's window, and the port is theirs to pick
    "gpubox ui --host",  # it puts the page on the network: the person's opt-in, never an agent's
    "gpubox ui --allow-host",
}
NOT_IN_PACK = PERSON_ONLY | {"gpubox help"}  # Typer's own help command


def surface(cmd, path: str) -> list[tuple[str, tuple[str, ...]]]:
    """Every visible command and option of the CLI, as (path, that option's names) pairs (pure)."""
    out: list[tuple[str, tuple[str, ...]]] = []
    for p in cmd.params:
        names = tuple(o for o in (p.opts or ()) if o.startswith("--"))
        if names and not getattr(p, "hidden", False):
            out.append((path, tuple(p.opts or ())))
    for name, sub in sorted((getattr(cmd, "commands", None) or {}).items()):
        if not getattr(sub, "hidden", False):
            out.append((f"{path} {name}", ()))
            out += surface(sub, f"{path} {name}")
    return out


def test_the_skill_names_every_command_and_option_the_agent_may_use():
    """The working rule, as a test: every user-facing option goes into skills/gpubox-deploy. An agent reads the pack
    and nothing else, so an option the pack never names is one the agent cannot use. The exceptions are explicit:
    PERSON_ONLY is what gpubox keeps for the person, and a hidden option (a retired one such as `cluster create
    --gpu`, kept for its refusal) is not user-facing. `--help` and the completion options are Typer's own."""
    text, own = pack(), {"--help", "--install-completion", "--show-completion"}
    missing = []
    for path, names in surface(typer.main.get_command(app), "gpubox"):
        if set(names) & own:
            continue
        what = f"{path} {names[-1]}" if names else path
        if what in NOT_IN_PACK:
            continue
        # a short alias counts: the pack writes `gpubox down -d <id>`, not `--deployment`
        if names and any(n in text for n in names):
            continue
        if not names and (path in text or path.replace("gpubox ", "gpubox request ") in text):
            continue  # a plan-filing command is taught in its `request` form
        missing.append(what)
    assert missing == [], missing
