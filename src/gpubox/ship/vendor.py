"""Vendored deps (deployment spec 4.2-4.6): requirements resolved against the pinned Ray image's measured freeze, on
this machine, with the pinned uv, wheels only and hash-locked. Only what the image lacks is shipped. The CLI's only
subprocess (uv), with a scrubbed environment and no project config (UV_NO_CONFIG): a cloned project can't point it
at another index or run a build. The one index uv is given comes from the person's own environment, and the lock and
the card name it (index_source)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from gpubox import fsops, safe_read
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ids import content_hash
from gpubox.ship import deps, uvbin
from gpubox.ship.weights import out_of_room, ship_error

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover  3.10 only
    import tomli as tomllib

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from gpubox.config import CodeConfig
    from gpubox.engines.images import Engine

LOCK_FILE = "gpubox.lock"
LOCK_V = 1
LOCK_CAP = 8 << 20  # gpubox.lock's read cap: 500 pins of 40 wheel hashes each pass safe_read's 1 MiB SMALL_CAP
MAX_LINES = 500  # requirement lines in one input: a project can't make plan resolve 10,000 packages
UV_TIMEOUT_S = 900
PASS_ENV = (
    "PATH",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)  # the person's own network setup, never the project's; the index goes through index_url
PYPI = "https://pypi.org"  # uv's default index, as index_source names it
NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
# What PEP 508 allows but a requirements file reads as more than one requirement: a control character (a newline in a
# pyproject string becomes its own uv line), a backslash (a continuation), $ (uv expands ${VAR}), or an option
# (`-r`, `--index-url=...`) after a requirement. Requirement() refuses most of these too; this names them first.
UNSAFE = re.compile(r"[\x00-\x1f\x7f\\$]|(?:^|\s)-|--")
COMMENT = re.compile(r"(?:^|\s)#")  # a requirements.txt comment, as pip and uv read one
BECAUSE = re.compile(r"(?:Because|because|and) ([A-Za-z0-9][A-Za-z0-9._-]*)(?:==|[ <>!~]|\[)")
UNSUPPORTED_FIX = "list packages by name and version only (gpubox resolves and hash-locks them itself)"
# The one shape of a lock block: what uv 0.12.13 writes for `pip compile --generate-hashes --no-annotate --no-header`
# (name==version, then one --hash=sha256 line or more), and all install() may hand to `uv pip install -r`. split_lock
# refuses anything else from uv; reuse() resolves again on anything else in a committed gpubox.lock (Review Focus 1).
LOCK_BLOCK = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[A-Za-z0-9,._-]*\])?==(?P<version>[A-Za-z0-9][A-Za-z0-9.+!_-]*)"
    r"(?: \\\n +--hash=sha256:[0-9a-f]{64})+"
)
LOCAL_LABEL = re.compile(r"(?<=[0-9])\+[A-Za-z0-9.]+$")  # a version's +local part, at the line end
PROVIDED = re.compile(r"[a-z0-9][a-z0-9-]*==[A-Za-z0-9][A-Za-z0-9.+!_-]*")  # split_lock's `provided` entries


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class Input:
    rel: str  # the path under the app dir, as plan shows it
    data: bytes
    kind: str  # requirements.txt | pyproject.toml

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class Freeze:
    key: str  # the engine key (ray-cpu, ray-cuda)
    digest: str  # the image digest the freeze was measured on
    text: str
    python: str
    platform: str
    thirdparty: tuple[str, ...] = ()  # name==version of what Ray's thirdparty_files hold (spike B): it runs first

    @property
    def constraints(self) -> str:
        """What uv resolves against (-c): the freeze, with Ray's thirdparty versions in place of the freeze's own for
        those names, because thirdparty_files precede site-packages and the deps channel on sys.path (spike B)."""
        third = {norm(t.split("==", 1)[0]) for t in self.thirdparty}
        kept = [ln for ln in self.text.splitlines() if not ("==" in ln and norm(ln.split("==", 1)[0].strip()) in third)]
        # a local label (torch==2.11.0+cu130) is on no index, so nothing that needs torch resolved (skill check
        # 2026-11-08); without it PEP 440's == takes the index's 2.11.0 as the image's build, which stays provided
        return "\n".join(LOCAL_LABEL.sub("", ln) for ln in [*kept, *self.thirdparty]) + "\n"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.constraints.encode()).hexdigest()

    @property
    def pins(self) -> dict[str, str]:
        """Each package the image provides, at the version that runs there (thirdparty included)."""
        out = {}
        for line in self.constraints.splitlines():
            if "==" in line and not line.startswith("#"):
                n, v = line.strip().split("==", 1)
                out[norm(n)] = v
        return out


@dataclass(frozen=True)
class Pin:
    name: str
    version: str
    block: str  # uv's hashed requirement block for it


@dataclass(frozen=True)
class Lock:
    input_rel: str
    input_sha256: str
    freeze_key: str
    freeze_digest: str
    freeze_sha256: str
    python: str
    platform: str
    vendored: tuple[Pin, ...]
    provided: tuple[str, ...]
    source: str = PYPI  # the index the wheels came from (index_source: scheme, host, port)

    def entry(self) -> dict:
        return {
            "freeze_digest": self.freeze_digest,
            "freeze_sha256": self.freeze_sha256,
            "python": self.python,
            "platform": self.platform,
            "index": self.source,
            "vendored": [
                {"name": p.name, "version": p.version, "block": p.block}
                for p in sorted(self.vendored, key=lambda p: p.name)
            ],
            "provided": sorted(self.provided),
        }

    @property
    def sha256(self) -> str:
        return content_hash({"input_sha256": self.input_sha256, **self.entry()})


def find_requirements(where: Path, code: CodeConfig) -> Input | None:
    """`[code] requirements`, else requirements.txt beside gpubox.toml, else <dir>/requirements.txt (spec 2.2), read
    no-follow under the small cap (safe_read). None when there is none: nothing to vendor."""
    root, rel = safe_read.split(where)
    names = [code.requirements] if code.requirements else ["requirements.txt", f"{code.dir}/requirements.txt"]
    for name in names:
        data = safe_read.read_file(root, rel / PurePosixPath(name), shown=name)
        if data is not None:
            return Input(
                rel=name, data=data, kind="pyproject.toml" if name.endswith("pyproject.toml") else "requirements.txt"
            )
        if code.requirements:
            raise GpuboxError(
                "preflight", "missing", f"{shown(name)} (code.requirements) isn't there", "create it, or remove the key"
            )
    return None


def requirement_lines(inp: Input) -> list[str]:
    """The PEP 508 requirements of `inp`, comments dropped, each parsed (packaging's Requirement) and returned as its
    canonical text: requirements.in gets these, never the raw text, so nothing but a name, extras, a version and a
    marker reaches uv. Anything else (options before or after a requirement, includes, URLs, paths, VCS, hash pins,
    a second line hidden in one pyproject string, a continuation, ${VAR}) is refused by line or entry number: gpubox
    resolves and hash-locks itself, and never builds or fetches from a place the project names (Review Focus 1)."""
    if b"\x00" in inp.data:
        raise GpuboxError(
            "preflight", "deps-bad-input", f"{shown(inp.rel)} holds a NUL byte", "save it as plain UTF-8 text"
        )
    try:
        text = inp.data.decode("utf-8")
    except UnicodeDecodeError:
        raise GpuboxError(
            "preflight", "deps-bad-input", f"{shown(inp.rel)} is not UTF-8 text", "save it as UTF-8"
        ) from None
    toml = inp.kind == "pyproject.toml"
    if toml:
        try:
            raw = tomllib.loads(text).get("project", {}).get("dependencies", [])
        except tomllib.TOMLDecodeError:
            raise GpuboxError("preflight", "deps-bad-input", f"{shown(inp.rel)} is not valid TOML", "fix it") from None
        numbered = list(enumerate(raw if isinstance(raw, list) else [None], 1))
    else:
        numbered = list(enumerate(text.splitlines(), 1))
    out = []
    for n, line in numbered:
        if not isinstance(line, str):
            raise GpuboxError(
                "preflight", "deps-bad-input", f"{shown(inp.rel)}'s [project] dependencies must be strings", "fix it"
            )
        req = line.strip() if toml else COMMENT.split(line, maxsplit=1)[0].strip()  # TOML strings hold no comments
        if not req:
            continue
        where = f"[project] dependencies entry {n}" if toml else f"line {n}"
        try:
            parsed = None if UNSAFE.search(req) else Requirement(req)
        except InvalidRequirement:
            parsed = None
        if parsed is None or parsed.url:
            raise GpuboxError(
                "preflight",
                "deps-unsupported-line",
                f"{shown(inp.rel)} {where}: {shown(req[:120])} isn't a package name and version",
                UNSUPPORTED_FIX,
            )
        out.append(str(parsed))
        if len(out) > MAX_LINES:
            raise GpuboxError(
                "preflight",
                "deps-too-many",
                f"{shown(inp.rel)} lists more than {MAX_LINES} packages",
                "list only what your code imports that the image lacks",
            )
    return out


def engine_freeze(engine: Engine) -> Freeze:
    if not engine.freeze:
        raise GpuboxError(
            "preflight", "deps-no-freeze", f"engine {engine.key} has no recorded freeze", "vendoring is for Ray apps"
        )
    text = resources.files("gpubox").joinpath(engine.freeze).read_text(encoding="utf-8")
    digest = engine.uri.rsplit("@", 1)[-1]
    return Freeze(engine.key, digest, text, engine.python, engine.platform, tuple(engine.thirdparty))


def index_url(environ: Mapping[str, str]) -> str | None:
    """The one package index uv is given: the person's UV_DEFAULT_INDEX, else their UV_INDEX_URL (uv's older name for
    it), else None (uv's default, PyPI). Only this one reaches uv (_env), so what index_source records is what uv
    used. The project can't set it: UV_NO_CONFIG drops uv.toml and [tool.uv]."""
    return environ.get("UV_DEFAULT_INDEX") or environ.get("UV_INDEX_URL") or None


def index_source(environ: Mapping[str, str]) -> str:
    """index_url's scheme, host and port: what gpubox.lock records, plan's deps block holds and the card shows when it
    isn't PyPI. Never its user, password, token or path (an index URL often carries credentials)."""
    raw = index_url(environ)
    if raw is None:
        return PYPI
    u = urlsplit(raw)
    try:
        port = f":{u.port}" if u.port else ""
    except ValueError:  # a port that isn't a number: shown without it
        port = ""
    source = f"{u.scheme or '?'}://{u.hostname or '?'}{port}"
    return PYPI if source in {PYPI, "https://pypi.org:443"} else source


def _env() -> dict[str, str]:
    from gpubox import state

    cache = state.root() / "cache" / "uv"
    index = index_url(os.environ)
    return (
        {k: os.environ[k] for k in PASS_ENV if k in os.environ}
        | ({"UV_DEFAULT_INDEX": index} if index else {})
        | {
            "UV_CACHE_DIR": str(cache),
            "UV_NO_CONFIG": "1",
            "UV_PYTHON_DOWNLOADS": "never",
            "NO_COLOR": "1",
            "HOME": str(state.root()),
        }
    )


def run_uv(
    args: Sequence[str], *, cwd: Path, timeout: float = UV_TIMEOUT_S, uv: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """The pinned uv (or `uv`: tests pass a file that isn't a program), with a fixed argument list, no shell and the
    scrubbed environment. A run past `timeout` is killed (subprocess.run) and refused; a binary that can't be run is
    deps-uv-missing, like one that isn't installed: both are classified, never an internal error."""
    uv = uv or uvbin.binary()
    missing = GpuboxError(
        "preflight",
        "deps-uv-missing",
        "the uv that gpubox depends on isn't installed or can't run",
        f"{uvbin.UV_FIX}; gpubox doctor checks it",
    )
    if uv is None:
        raise missing
    try:
        return subprocess.run(
            [str(uv), *args], cwd=cwd, env=_env(), capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        raise GpuboxError(
            "preflight",
            "deps-resolve",
            f"uv ran past its {timeout:g} s time limit and was stopped",
            "check the network and the package index, then plan again",
        ) from None
    except OSError as e:
        raise missing from e


def classify(stderr: str, freeze: Freeze) -> GpuboxError:
    """uv's resolution failure as gpubox's refusal (pure). uv names an OS error as `(os error N)`; a full disk or
    quota is weights.ship_error's local-disk, as a weights stage's is, never a requirements problem."""
    tail = shown(stderr.strip()[-1500:])
    if out_of_room(RuntimeError(stderr)):
        return ship_error(RuntimeError(tail), "resolve the requirements")
    names = [norm(n) for n in BECAUSE.findall(stderr)]
    pinned = next((n for n in names if n in freeze.pins), None)
    if pinned and ("unsatisfiable" in stderr or "conflict" in stderr.lower()):
        return GpuboxError(
            "preflight",
            "deps-conflict",
            f"a pin conflicts with the image's own {pinned}=={freeze.pins[pinned]}: {tail}",
            f"use the image's version (drop the pin, or pin {pinned}=={freeze.pins[pinned]}), or bring an image",
        )
    if "wheel" in stderr.lower() or "building source distributions is disabled" in stderr.lower():
        name = names[0] if names else "a package"
        return GpuboxError(
            "preflight",
            "deps-no-wheel",
            f"{name} has no wheel for {freeze.platform} (Python {freeze.python}): {tail}",
            "pin a version that ships wheels for Linux x86_64, or bring an image",
        )
    if "Failed to fetch" in stderr or "error sending request" in stderr or "dns" in stderr.lower():
        return GpuboxError(
            "preflight",
            "deps-index",
            f"uv couldn't reach the package index: {tail}",
            "check the network, then plan again",
        )
    return GpuboxError(
        "preflight",
        "deps-resolve",
        f"uv couldn't resolve the requirements: {tail}",
        "fix the requirements, then plan again",
    )


def split_lock(lock_text: str, freeze: Freeze) -> tuple[tuple[Pin, ...], tuple[str, ...]]:
    """uv's hashed output split into what to ship and what the image (or Ray's thirdparty_files) provides (pure; the
    spike's tests/spike/ds/ds.py split_lock). Every block must be LOCK_BLOCK's shape, the one reuse() trusts later.
    freeze.pins holds the thirdparty versions too, and uv resolved against them as constraints, so a thirdparty
    package is always `provided` at the version Ray's copy has (the one that runs), never shipped."""
    if not lock_text.strip():  # every line's marker failed on the image's platform: uv locked nothing
        return (), ()
    keep, image = [], []
    for block in re.split(r"\n(?=\S)", lock_text.strip()):
        m = LOCK_BLOCK.fullmatch(block.strip())
        if not m:
            raise GpuboxError(
                "preflight",
                "deps-resolve",
                f"uv wrote a lock line gpubox can't check: {shown(block[:200])}",
                "report it: gpubox reads only name==version with sha256 hashes",
            )
        name, version = norm(m["name"]), m["version"]
        if freeze.pins.get(name) == version:
            image.append(f"{name}=={version}")
        else:
            keep.append(Pin(name, version, block.strip()))
    return tuple(keep), tuple(sorted(image))


def resolve(inp: Input, freeze: Freeze, *, work: Path, index: Sequence[str] = ()) -> Lock:
    """`uv pip compile` against the freeze (Ray's thirdparty versions in place) as constraints, for the image's Python
    and platform, wheels only, hashes generated (spec 4.2 step 3). `--only-binary :all:` alone forbids every source
    build (uv 0.12.13 refuses it beside `--no-build`). requirements.in holds requirement_lines' canonical text only. `index`: extra uv flags (tests pass a local offline index); the index the environment gives uv is
    recorded as the Lock's source. `--python` names this interpreter, so uv never searches PATH for one."""
    lines = requirement_lines(inp)
    work.mkdir(parents=True, exist_ok=True)
    (work / "requirements.in").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (work / "freeze.txt").write_text(freeze.constraints, encoding="utf-8")
    p = run_uv(
        [
            "pip",
            "compile",
            "requirements.in",
            "-c",
            "freeze.txt",
            "--python",
            sys.executable,
            "--python-version",
            freeze.python,
            "--python-platform",
            freeze.platform,
            "--generate-hashes",
            "--no-header",
            "--no-annotate",
            "--only-binary",
            ":all:",
            *index,
            "-o",
            "lock.txt",
        ],
        cwd=work,
    )
    if p.returncode:
        raise classify(p.stderr, freeze)
    vendored, provided = split_lock((work / "lock.txt").read_text(encoding="utf-8"), freeze)
    return Lock(
        inp.rel,
        inp.sha256,
        freeze.key,
        freeze.digest,
        freeze.sha256,
        freeze.python,
        freeze.platform,
        vendored,
        provided,
        index_source(os.environ),
    )


def lock_doc(where: Path) -> dict | None:
    """gpubox.lock as a v1 doc, or None: missing, over LOCK_CAP, not JSON (a merge conflict's markers), or another
    `v`. A broken lock is rebuilt (write_lock replaces it), never trusted. A link there, or anything but a file, is
    refused (bundle-symlink), never followed: Review Focus 4."""
    root, rel = safe_read.split(where)
    try:
        data = safe_read.read_file(root, rel / LOCK_FILE, shown=LOCK_FILE, cap=LOCK_CAP)
    except GpuboxError as e:
        if e.code != "file-too-large":
            raise
        return None
    if data is None:
        return None
    try:
        doc = json.loads(data)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) and doc.get("v") == LOCK_V else None


def write_lock(where: Path, lock: Lock, deps_sha256: str) -> None:
    """gpubox.lock beside gpubox.toml (spec 4.5): one entry per engine freeze, for the input it was resolved from.
    Written locally at plan, like `uv lock`; the user commits it. Whether to create or replace is whether a file is
    there (create_new_file's O_EXCL|O_NOFOLLOW answers file-exists), never whether it parsed: a lock lock_doc
    rejected is replaced, and a link there is refused by both calls, never written through."""
    old = lock_doc(where) or {}
    same = old.get("input_sha256") == lock.input_sha256 and isinstance(old.get("engines"), dict)  # else: rebuilt
    engines = old["engines"] if same else {}
    doc = {
        "v": LOCK_V,
        "input": lock.input_rel,
        "input_sha256": lock.input_sha256,
        "engines": {**engines, lock.freeze_key: {**lock.entry(), "deps_sha256": deps_sha256}},
    }
    data = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
    if len(data) > LOCK_CAP:  # what gpubox writes, it must read back (lock_doc's cap)
        raise GpuboxError(
            "preflight",
            "deps-too-many",
            f"{LOCK_FILE} for these requirements would be {len(data)} bytes, over gpubox's {LOCK_CAP}-byte cap",
            "list only what your code imports that the image lacks",
        )
    try:
        fsops.create_new_file(where, LOCK_FILE, data)
    except GpuboxError as e:
        if e.code != "file-exists":
            raise
        fsops.replace_file(where, LOCK_FILE, data)


def _pin(p: object, freeze: Freeze) -> Pin | None:
    """One committed lock entry, trusted only in the exact shape split_lock writes: its block is LOCK_BLOCK with the
    entry's own name and version, and the package is neither one the image pins nor one Ray's thirdparty_files
    shadow (resolve never ships those; freeze.pins holds both), and its version is a PEP 440 version. Anything else
    (an option, a URL, an include, no hash, wrong types) is None."""
    if not isinstance(p, dict) or not all(isinstance(p.get(k), str) for k in ("name", "version", "block")):
        return None
    m = LOCK_BLOCK.fullmatch(p["block"])
    if m is None or norm(m["name"]) != p["name"] or m["version"] != p["version"] or p["name"] in freeze.pins:
        return None
    try:
        Version(p["version"])
    except InvalidVersion:
        return None
    return Pin(p["name"], p["version"], p["block"])


def reuse(where: Path, inp: Input, freeze: Freeze, *, source: str | None = None) -> Lock | None:
    """The locked resolution for this input and freeze, when gpubox.lock has it (spec 4.5: reused when the inputs
    match); None means resolve again. A committed gpubox.lock is project input (a clone carries it, and its two
    hashes are easy to recompute), so each entry must pass _pin, the same rule as requirement_lines (Review Focus 1:
    nothing reaches uv from a place the project names), and it must have been resolved for this freeze's Python and
    platform and from the index uv is given now (`source`, default index_source of the environment). Its
    deps_sha256 is never read: the artifact cache is keyed by this Lock's own sha256 (deps.cached)."""
    source = source or index_source(os.environ)
    doc = lock_doc(where)
    engines = (doc or {}).get("engines")
    e = engines.get(freeze.key) if isinstance(engines, dict) else None
    if not doc or doc.get("input_sha256") != inp.sha256 or not isinstance(e, dict):
        return None
    if (e.get("python"), e.get("platform"), e.get("index")) != (freeze.python, freeze.platform, source):
        return None
    raw, provided = e.get("vendored"), e.get("provided")
    if e.get("freeze_sha256") != freeze.sha256 or not isinstance(raw, list) or not isinstance(provided, list):
        return None
    if not all(isinstance(x, str) and PROVIDED.fullmatch(x) for x in provided):
        return None
    pins = [_pin(p, freeze) for p in raw]
    vendored = tuple(p for p in pins if p is not None)
    if len(vendored) != len(pins) or len({p.name for p in vendored}) != len(vendored):
        return None
    return Lock(
        inp.rel,
        inp.sha256,
        freeze.key,
        freeze.digest,
        freeze.sha256,
        freeze.python,
        freeze.platform,
        vendored,
        tuple(provided),
        source,
    )


def kept_record(record: str, present: Callable[[str], bool]) -> str:
    """A dist-info RECORD without the hashed lines whose file `present` says the tree lacks (pure): what install
    removed, the bin/ scripts whose shebangs name this machine's Python, so the artifact's bytes don't depend on the
    interpreter's path. Unhashed lines (the RECORD's own, bytecode) stay, and every kept line keeps uv's bytes."""
    out = []
    for line in record.splitlines(keepends=True):
        fields = next(csv.reader([line]), [])
        hashed = len(fields) > 1 and bool(fields[1])
        if not hashed or present(fields[0]):
            out.append(line)
    return "".join(out)


def _in_tree(tree: Path, rel: str) -> bool:
    """Whether RECORD's path `rel` names a regular file inside `tree` (never one above it, never through a link)."""
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts:
        return False
    try:
        return stat.S_ISREG(os.lstat(tree / path).st_mode)
    except FileNotFoundError:
        return False


def _trim_records(tree: Path) -> None:
    """Every top-level *.dist-info/RECORD rewritten by kept_record, when a line goes."""
    for record in sorted(tree.glob("*.dist-info/RECORD")):
        text = record.read_text(encoding="utf-8")
        kept = kept_record(text, lambda rel: _in_tree(tree, rel))
        if kept != text:
            record.write_text(kept, encoding="utf-8", newline="")


def install(lock: Lock, tree: Path, *, work: Path, index: Sequence[str] = ()) -> None:
    """`uv pip install --target` of the vendored pins only, by hash, wheels only (`--only-binary :all:`, never with
    `--no-build`, which uv 0.12.13 refuses beside it), no deps (the lock holds them all), then bin/ dropped (its
    shebangs name this machine's Python: spike A) with the RECORD lines naming it (_trim_records), and any .pth
    refused (spike B). A full disk (uv's `(os error 28)`, or an OSError from the local writes here) is ship_error's
    local-disk, never deps-install."""
    try:
        (work / "vendored.txt").write_text("\n".join(p.block for p in lock.vendored) + "\n", encoding="utf-8")
        p = run_uv(
            [
                "pip",
                "install",
                "--target",
                str(tree),
                "--python",
                sys.executable,
                "--python-platform",
                lock.platform,
                "--python-version",
                lock.python,
                "--no-deps",
                "--only-binary",
                ":all:",
                "--require-hashes",
                "--link-mode",
                "copy",
                "--no-installer-metadata",
                "--no-compile-bytecode",
                *index,
                "-r",
                "vendored.txt",
            ],
            cwd=work,
        )
        if p.returncode:
            tail = shown(p.stderr.strip()[-1500:])
            if out_of_room(RuntimeError(p.stderr)):
                raise ship_error(RuntimeError(tail), "install the vendored deps")
            raise GpuboxError(
                "preflight",
                "deps-install",
                f"uv couldn't install the locked wheels: {tail}",
                "plan again; if it repeats, delete gpubox.lock and plan again",
            )
        shutil.rmtree(tree / "bin", ignore_errors=True)
        _trim_records(tree)  # and RECORD's lines for bin/: the artifact's bytes are the lock's, whatever ran uv
        pth = sorted(q.relative_to(tree).as_posix() for q in tree.glob("*.pth"))
    except OSError as e:
        raise ship_error(e, "install the vendored deps") from e
    if pth:
        owner = next((pin.name for pin in lock.vendored if norm(pth[0].split(".", 1)[0]) == pin.name), pth[0])
        raise GpuboxError(
            "preflight",
            "deps-pth",
            f"{owner} needs a .pth file ({shown(pth[0])}), which Python reads only in "
            "site directories, not on PYTHONPATH",
            "drop it, or bring an image with it installed",
        )


# A tree of this many files takes minutes to extract at every copy start (spec 4.4's opinion; no spike measured a tree
# near it: the T1 and spike E record real trees, far smaller)
MAX_TREE_FILES = 200_000


def check_tree(tree: Path, *, max_files: int = MAX_TREE_FILES) -> list[tuple[str, int, int]]:
    """The installed tree's files (deps.files: sorted, links and special files refused), refused deps-too-large past
    `max_files` before a byte is packed. A local read failure is ship_error's, as pack's own walk was."""
    try:
        found = deps.files(tree)
    except OSError as e:
        raise ship_error(e, "pack the vendored deps") from e
    if len(found) > max_files:
        raise GpuboxError(
            "preflight",
            "deps-too-large",
            f"the vendored deps hold {len(found)} files, more than {max_files}",
            "list fewer packages, or bring an image: every copy start extracts every file of the deps",
        )
    return found


@dataclass(frozen=True)
class Vendored:
    input: Input
    lock: Lock
    packed: deps.Packed
    warnings: tuple[dict, ...] = ()


def vendor(where: Path, code: CodeConfig, engine: Engine, *, index: Sequence[str] = ()) -> Vendored | None:
    """Plan's vendoring step: None when the app has no requirements file. The lock is reused when its inputs match
    and every entry has the shape gpubox writes (reuse); the artifact is rebuilt only when this machine's cache has
    none for that very Lock (deps.cached, keyed by Lock.sha256: an input edit, a new resolution or a hand-edited
    gpubox.lock never reaches an older artifact). Scratch goes under ~/.gpubox/staging (weights.staging_run), always
    removed."""
    from gpubox.ship.weights import staging_run

    inp = find_requirements(where, code)
    if inp is None or not requirement_lines(inp):
        return None
    freeze = engine_freeze(engine)
    with staging_run() as work:
        lock = reuse(where, inp, freeze) or resolve(inp, freeze, work=work / "resolve", index=index)
        if not lock.vendored:  # the image provides everything: no artifact, channel or request (the lock records it)
            write_lock(where, lock, "")
            return None
        packed = deps.cached(lock.sha256)
        if packed is None:
            tree = work / "tree"
            install(lock, tree, work=work, index=index)
            found = check_tree(tree)  # the file cap, from the one walk pack reuses
            packed = deps.keep(deps.pack(tree, work / "deps.tar.gz", files=found), lock.sha256)
    write_lock(where, lock, packed.sha256)
    warned = (
        ()
        if packed.size <= deps.WARN_BYTES
        else (
            {
                "code": "deps-large",
                "message": f"the vendored deps are "
                f"{packed.size // 10**6} MB compressed: every copy start downloads and extracts them",
            },
        )
    )
    return Vendored(inp, lock, packed, warned)
