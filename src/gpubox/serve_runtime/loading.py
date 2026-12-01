"""Load once, in the replica's constructor (task-endpoints study 6.2, "Honest loading"): Serve doesn't mark a replica
running until its constructor returns, so early requests wait in Serve's queue instead of failing. A load that raises
is tried again with a backoff only when a retry can fix it (RETRYABLE: a GPU still initialising, a neighbour's memory);
any other failure (the app's code, a missing file or config, PermanentLoadError from the stubs' checked_load) is final
at once. A final failure is recorded and the replica still comes up: every route answers 500 load-failed with the
cause. load()'s own `raise NotImplementedError` (the skeleton's EDIT marker) isn't a failure: the load ends at once
(`unwritten`) and every route answers 501 not-implemented with what to edit (study 5). A retryable one also fails
check_health after restart_after_s, so Serve replaces the replica, at most max_restarts times per container (counted
in a file under state_dir, which outlives the replica); past that the cause stays the answer, never a crash loop.
check_health also reports a model call's failure that leaves the process unusable: a lost CUDA context
(FATAL_PREFIXES), never a text a caller could put in an exception's message."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

# How torch words a failed CUDA call (RuntimeError, torch.AcceleratorError included), at the start of its message:
# "CUDA error: an illegal memory access was encountered", "CUDA error: device-side assert triggered", "CUDA error:
# CUBLAS_STATUS_EXECUTION_FAILED ...". Anywhere else in a message it may be a caller's text the message quotes.
FATAL_PREFIXES = ("CUDA error",)
ATTEMPTS = 3
BACKOFF_S = (10.0, 30.0)
RESTART_AFTER_S = 300.0  # long enough for the smoke and gpubox logs to show the cause first
MAX_RESTARTS = 2
RESTARTS_FILE = "gpubox-load-restarts"
CAUSE_MAX = 2000


class PermanentLoadError(Exception):
    """A load failure no retry or restart can fix: the stubs raise it for a missing or unsupported checkpoint."""


RETRYABLE = (RuntimeError, MemoryError)  # what a retry or a new replica can fix: a device still starting, memory
PERMANENT = (PermanentLoadError, NotImplementedError, RecursionError)  # final, even the RuntimeErrors among them


def retryable(e: BaseException) -> bool:
    """Whether a load failure is worth another try (RETRYABLE and not PERMANENT); the app's bugs (TypeError,
    KeyError, ...), a missing file or config (OSError) and an import that fails are final at once."""
    return isinstance(e, RETRYABLE) and not isinstance(e, PERMANENT)


def cuda_failure(e: BaseException) -> bool:
    """Whether torch says CUDA failed: its AcceleratorError (torch 2.8 and later raise CUDA failures as it), or, for
    an older torch or an extension, any error once this process has initialised CUDA. False where torch never loaded
    or never touched CUDA (a CPU replica), so no text can fail a CPU replica's health."""
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    accelerator = getattr(torch, "AcceleratorError", None)
    if isinstance(accelerator, type) and isinstance(e, accelerator):
        return True
    try:
        return bool(torch.cuda.is_initialized())
    except Exception:  # a torch without a usable CUDA module: then CUDA can't have failed
        return False


CGROUP = Path("/sys/fs/cgroup")
PROC_CGROUP = Path("/proc/self/cgroup")
NO_LIMIT = 1 << 62  # cgroup v1 writes "no limit" as the page-rounded largest int64: any value this large is none


def _text(path: Path) -> str | None:
    """A cgroup file's text, or None when it can't be read as text: nothing here ever raises (re-review 2 m-a), since
    a raise in the replica's constructor would be Serve's crash loop."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):  # ValueError: UnicodeDecodeError, not UTF-8
        return None


def _bytes(text: str | None) -> int | None:
    """A limit in bytes, or None for no limit ("max", v1's largest value) or text that isn't a plain ASCII number."""
    value = int(text) if text and text.isascii() and text.isdigit() else None
    return value if value is not None and value < NO_LIMIT else None


def memory_limit(root: Path = CGROUP, proc: Path = PROC_CGROUP) -> dict:
    """The memory limit the copy's cgroup gives it, as the one stderr line the load writes (Task 16 re-review (6):
    whether SageMaker enforces an IC's reservation, which Task 19's Ray T2 reads from the IC's log), from the real
    files. Under cgroup v2: the smallest memory.max from this process's own cgroup (/proc/self/cgroup's "0::" path)
    up to the namespace root, since a child's "max" never lifts its parent's limit (re-review 2 m-b). Without any v2
    file: cgroup v1's memory/memory.limit_in_bytes. `bytes` is None for no limit visible ("max", v1's largest value,
    text it can't read): a limit above the namespace root is out of a container's sight, so None never means "not
    enforced". `file` is the path relative to `root` of the limit found, else of the first file read (n-a), and None
    when there is no file at all. Never raises (m-a)."""
    own = next((x[3:] for x in (_text(proc) or "").splitlines() if x.startswith("0::")), "")
    parts = [p for p in own.strip().split("/") if p and p not in {".", ".."}]
    walk = ["/".join([*parts[:i], "memory.max"]) for i in range(len(parts), -1, -1)]  # own cgroup first, root last
    seen = [(rel, text) for rel in walk if (text := _text(root / rel)) is not None]
    limits = [(n, rel) for rel, text in seen if (n := _bytes(text)) is not None]
    if limits:
        n, rel = min(limits)
        return {"gpubox": "memory-limit", "bytes": n, "file": rel}
    if seen:
        return {"gpubox": "memory-limit", "bytes": None, "file": seen[0][0]}
    v1 = "memory/memory.limit_in_bytes"
    text = _text(root / v1)
    return {"gpubox": "memory-limit", "bytes": _bytes(text), "file": v1 if text is not None else None}


def _direct(fn, *args):
    return fn(*args)


def raised_by(e: BaseException, fn) -> bool:
    """Whether `fn`'s own body raised `e` (the innermost frame of its traceback is fn's code), not something it
    called: the skeleton's EDIT marker is load()'s own `raise NotImplementedError`, where a library's (torch's
    "Cannot copy out of meta tensor") is a failure like any other."""
    tb = e.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return tb is not None and tb.tb_frame.f_code is getattr(fn, "__code__", None)


class Loaded:
    """The model `load(weights)` returned (`.model`), or why it didn't (`.error`, its type and message), after up to
    `attempts` tries `backoff_s` apart; `run(fn, *args)` is where it runs (the runtime's model thread)."""

    def __init__(
        self,
        load,
        weights: str,
        *,
        run=_direct,
        attempts: int = ATTEMPTS,
        backoff_s: tuple[float, ...] = BACKOFF_S,
        restart_after_s: float = RESTART_AFTER_S,
        max_restarts: int = MAX_RESTARTS,
        state_dir: str = "/tmp",  # noqa: S108  the container's own /tmp: it outlives a replica, not the container
    ):
        self.model = None
        self.error: str | None = None  # why the load failed, when it did: its type and message
        self.unwritten: str | None = None  # load() isn't written yet (its own NotImplementedError): what to edit
        self.fatal: str | None = None  # a model call's failure that left the process unusable
        self.retryable = False
        self._file, self._after = Path(state_dir) / RESTARTS_FILE, restart_after_s
        self._max, self._counted = max_restarts, 0
        t0, attempt = time.monotonic(), 0
        for attempt in range(1, attempts + 1):
            try:
                self.model, self.error = run(load, weights), None
                break
            except NotImplementedError as e:
                if not raised_by(e, load):  # a library's, inside load(): a failure, final at once (PERMANENT)
                    traceback.print_exc(file=sys.stderr)
                    self.error, self.retryable = f"{type(e).__name__}: {e}"[:CAUSE_MAX], False
                    break
                # the skeleton's EDIT marker: not a failure, just not written yet (no retry, no restart)
                self.unwritten = str(e)[:CAUSE_MAX] or "load() isn't written yet"
                break
            except Exception as e:  # any load failure is the app's answer, never a crash loop
                traceback.print_exc(file=sys.stderr)
                self.error = f"{type(e).__name__}: {e}"[:CAUSE_MAX]
                self.retryable = retryable(e)
                if not self.retryable or attempt == attempts:
                    break
                time.sleep(backoff_s[min(attempt, len(backoff_s)) - 1])
        self.attempts, self.load_s = attempt, round(time.monotonic() - t0, 1)
        self._failed_at = time.monotonic() if self.error else None
        state = "unwritten" if self.unwritten is not None else "loaded" if self.error is None else "load-failed"
        status = {"gpubox": state, "seconds": self.load_s}
        status["attempts"] = attempt
        if self.error is not None:  # a server-side cause: gpubox logs shows it in this one line
            status.update(retryable=self.retryable, cause=self.error)
        print(json.dumps(memory_limit()), file=sys.stderr, flush=True)  # what the copy may hold (re-review (6))
        print(json.dumps(status), file=sys.stderr, flush=True)

    def restarts(self) -> int:
        """The replica restarts a failed load has asked for in this container so far."""
        try:
            return int(self._file.read_text(encoding="utf-8") or 0)
        except (OSError, ValueError):
            return 0

    def note_failure(self, e: BaseException) -> None:
        """A model call's failure: a RuntimeError whose message starts with CUDA's own words (FATAL_PREFIXES), and
        that torch raised (cuda_failure), leaves the process unusable, so check_health fails and Serve replaces the
        replica. Nothing else counts: a message quoting a caller's "CUDA error" can't take a copy down, nor can a
        RuntimeError in those words on a replica that never used CUDA."""
        text = str(e)
        if not isinstance(e, RuntimeError) or isinstance(e, NotImplementedError) or not text.startswith(FATAL_PREFIXES):
            return
        if cuda_failure(e):
            self.fatal = f"{type(e).__name__}: {text}"[:500]

    def check_health(self) -> None:
        """Serve's health check: raises when Serve should replace this replica."""
        if self.fatal:
            raise RuntimeError(self.fatal)
        if not (self.retryable and self._failed_at is not None and time.monotonic() - self._failed_at >= self._after):
            return
        if not self._counted:
            n = self.restarts()
            if n >= self._max:
                self.retryable = False  # the cap: keep answering load-failed with the cause
                return
            self._file.write_text(str(n + 1), encoding="utf-8")
            self._counted = n + 1
        raise RuntimeError(f"the model failed to load ({self.error}); restart {self._counted} of {self._max}")
