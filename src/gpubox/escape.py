"""The one escaper for agent-controlled strings (P6 design N6, R-T9, 6 change 5): the consent page's JSON, the
`gpubox approve` card and every error that names a file. Out comes printable ASCII only."""

from __future__ import annotations

import bisect
import itertools
import re
import unicodedata

from gpubox.errors import GpuboxError

BIDI = frozenset(
    {
        chr(0x061C),
        chr(0x200E),
        chr(0x200F),
        *(chr(c) for c in range(0x202A, 0x202F)),
        *(chr(c) for c in range(0x2066, 0x206A)),
    }
)


def bad_char(ch: str) -> bool:
    """A control, format (zero-width), surrogate, private-use, unassigned or line/paragraph separator character, or
    a bidi control: none of them belongs in a file name or a name the human reads."""
    return ch in BIDI or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def shown(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif " " <= ch <= "~":
            out.append(ch)
        else:
            out.append(f"\\u{{{ord(ch):04X}}}")
    return "".join(out)


SPACE_SHOWN = "\\u{0020}"


def _spaced_parts(s: str) -> list[str]:
    """Each character of `s` as spaced() shows it."""
    out, prev = [], ""
    for i, ch in enumerate(s):
        edge = i in {0, len(s) - 1}
        out.append(SPACE_SHOWN if ch == " " and (prev == " " or edge) else shown(ch))
        prev = ch
    return out


def spaced(s: str) -> str:
    """shown(s), and each space that follows a space shown escaped too (Task 17 review I-1), and a space at either
    edge (re-review N-1): a value keeps its single inner spaces but never a run of them, nor a space that could meet
    one of the card's own (`accept `, ` on `) in a run of two. So wherever a terminal or the page wraps it, no row of
    it starts with a card label's two-space indent or carries a label's padding (`  cost:      `), at any width."""
    return "".join(_spaced_parts(s))


TAB_SHOWN = "\\u{0009}"


def no_runs(text: str) -> str:
    """A composed card row's text after its label (Task 17 re-review N-1), with each raw space that follows a raw space
    shown as \\u{0020}, and each raw tab as \\u{0009}: no run of spaces, wherever the values and gpubox's own words
    meet. Text already escaped stays as it is (an escape ends in `}`, never a space)."""
    out, prev = [], ""
    for ch in text:
        out.append(SPACE_SHOWN if ch == " " and prev == " " else TAB_SHOWN if ch == "\t" else ch)
        prev = ch
    return "".join(out)


def _cut(parts: list[str], limit: int, n: int) -> str:
    """The start and the end of `parts` (a value's characters as shown), each up to limit // 2 characters and never
    split inside an escape, and the value's length `n`."""
    half = limit // 2
    head = bisect.bisect_right(list(itertools.accumulate(map(len, parts))), half)
    tail = bisect.bisect_right(list(itertools.accumulate(map(len, reversed(parts)))), half)
    return f"{''.join(parts[:head])}...{''.join(parts[len(parts) - tail :])} ({n} characters)"


NAME_SHOWN = 255  # the most of any one value the card shows (a file name's 255 bytes): past it, start + end + length


def cut(s: str, limit: int) -> str:
    """spaced(s), and past `limit` shown characters its start, its end and its length (`_cut`)."""
    parts = _spaced_parts(s)
    out = "".join(parts)
    return out if len(out) <= limit else _cut(parts, limit, len(s))


_SHOWN_PART = re.compile(r"\\u\{[0-9A-F]+\}|.", re.DOTALL)  # one escape as shown() writes it, or one character


def cut_shown(s: str, limit: int, n: int) -> str:
    """Text already escaped (printable(), shown()) as cut() shows a value past `limit` characters: its start, its end
    and the length `n` of what it was, never split inside an escape and nothing escaped again (salvage T2 re-review
    1, Nit 1: cut() of escaped text escapes its backslashes twice). Within the limit, it is returned as it is."""
    return s if len(s) <= limit else _cut(_SHOWN_PART.findall(s), limit, n)


def capped(s: str, limit: int) -> str:
    """spaced(s), and when the value holds a space and what it shows runs past `limit` characters, its start, its end
    (what tells two projects' paths apart) and its length, each half up to limit // 2 (as card.lines._header keeps a long
    header short). A value with no space is shown whole up to NAME_SHOWN characters, so two long names that differ
    only at their ends never look the same, and is cut so past it (Task 17 re-review N-2: the card and the page's
    listing carry every file name). A cut never splits an escape."""
    parts = _spaced_parts(s)
    out = "".join(parts)
    if len(out) <= (limit if " " in s else NAME_SHOWN):
        return out
    return _cut(parts, limit if " " in s else NAME_SHOWN, len(s))


_NOT_PRINTABLE = re.compile(r"[^ -~]")


def _u(m: re.Match[str]) -> str:
    return f"\\u{{{ord(m.group()):04X}}}"


def printable(s: str) -> str:
    """What a terminal may be handed (merge re-review N3): `s` with every character outside printable ASCII written as
    shown() writes it (\\u{XXXX}), backslashes kept, so it is one line: a line break is escaped too (R3). Text shown()
    already escaped passes unchanged, so a sink can run it over anything without escaping a name twice. For sinks only
    (it isn't reversible): names, the consent card and ls use shown(). A substitution, not a per-character join: plain
    ASCII text costs no copy (merge re-review 2, nit a)."""
    return _NOT_PRINTABLE.sub(_u, s)


def printable_lines(s: str) -> str:
    """printable(), one line at a time: a text's own line breaks (any of them, CR included) stay line breaks. For a
    sink that shows a whole text (a reply, a traceback), never one that is a line of gpubox's own (R3)."""
    return "\n".join(printable(line) for line in s.splitlines())


def on_terminal(stream: object) -> bool:
    """Whether `stream` is a terminal; a stream with no isatty, or a closed one, isn't."""
    isatty = getattr(stream, "isatty", None)
    try:
        return bool(isatty is not None and isatty())
    except (ValueError, OSError):  # closed
        return False


def flagged(s: str) -> bool:
    return any(not (" " <= ch <= "~") for ch in s)


def bad_filename(name: str) -> bool:
    return any(bad_char(ch) for ch in name)


def ascii_name(s: str, what: str) -> str:
    """Deployment IDs, resource names and env var names are ASCII with no spaces, against look-alikes (R-T9)."""
    if not s or not all("!" <= ch <= "~" for ch in s):
        raise GpuboxError(
            "preflight",
            "non-ascii-name",
            f"the {what} '{shown(s)}' has characters outside printable ASCII, or a space",
            f"rename it with ASCII letters, digits and - only ({what}s must not look like another name)",
        )
    return s
