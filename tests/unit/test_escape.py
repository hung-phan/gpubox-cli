import io
import os

import pytest

from gpubox.errors import GpuboxError
from gpubox.escape import ascii_name, bad_filename, capped, cut_shown, flagged, on_terminal, printable, shown, spaced


def test_cut_shown_cuts_escaped_text_as_it_is():
    """Salvage T2 re-review 1, Nit 1: text already escaped (printable, shown) is cut as cut() cuts a value (its
    start, its end and a length), never split inside an escape and never escaped again; one within the limit stays
    as it is."""
    s = printable("a" * 10 + chr(0x202E) + "b" * 10 + "\\" + chr(0x202E) * 3)
    assert cut_shown(s, 100, 99) == s
    out = cut_shown(s, 16, 26)
    assert out == "aaaaaaaa...\\u{202E} (26 characters)", out
    assert cut_shown(printable("x" * 6 + chr(0x202E)), 10, 7) == "xxxxx... (7 characters)"  # no half an escape


SP = "\\u{0020}"


def test_spaced_shows_every_space_that_follows_a_space_escaped():
    """Task 17 review I-1: a value keeps a single space, but a run of them can't reach the terminal or the page, so no
    wrapped row of it starts with a card label's two-space indent or carries a label's padding, at any width."""
    assert spaced("a b") == "a b" and spaced("app/x.py") == "app/x.py"
    assert spaced("a  b") == f"a {SP}b" and spaced("a   b") == f"a {SP}{SP}b"
    assert spaced("  cost:      x") == f"{SP}{SP}cost: {SP}{SP}{SP}{SP}{SP}x"
    assert spaced("é \\") == "\\u{00E9} \\\\"  # the rest is shown's
    assert "  " not in spaced(" " * 50)


def test_a_value_never_starts_or_ends_with_a_raw_space():
    """Task 17 re-review N-1: next to a card's own space (`accept `, ` on `, `-> `), a value's edge space made a raw
    run of two, which a terminal can wrap to the start of a row. A value's first and last space show escaped."""
    assert spaced(" cost: x") == f"{SP}cost: x" and spaced("r ") == f"r{SP}" and spaced(" ") == SP
    assert spaced("a b") == "a b" and spaced(" a b ") == f"{SP}a b{SP}"


def test_no_runs_leaves_a_composed_row_no_raw_run_of_spaces_and_no_tab():
    """Task 17 re-review N-1: where a card row is composed (gpubox's words and the values), no raw run of two spaces,
    and no raw tab, is left after its label, whatever put them side by side. Escapes already there stay as they are."""
    from gpubox.escape import no_runs

    assert no_runs("accept  cost:") == f"accept {SP}cost:" and no_runs("a   b") == f"a {SP}{SP}b"
    assert no_runs("a\tb") == "a\\u{0009}b"
    assert no_runs(f"a {SP}b") == f"a {SP}b" and no_runs("a b") == "a b" and no_runs("\\\\  x") == f"\\\\ {SP}x"


def test_capped_keeps_a_long_value_s_start_and_end_at_whole_escapes():
    """I-1: a long value with a space shows its start, its end (what tells two projects' paths apart) and its length,
    never cut inside an escape; one with no space, or a short one, shows whole."""
    assert capped("a b", 64) == "a b" and capped("x" * 200, 64) == "x" * 200
    path = "/home/ada/" + "p" * 80 + " x/hero-a"
    assert capped(path, 64) == "/home/ada/" + "p" * 22 + "..." + "p" * 23 + " x/hero-a" + f" ({len(path)} characters)"
    assert capped("é" * 20 + " x", 64) == "\\u{00E9}" * 4 + "..." + "\\u{00E9}" * 3 + " x (22 characters)"
    assert capped(" " * 65, 64) == f"{SP * 4}...{SP * 4} (65 characters)"
    assert capped("a  b", 64) == f"a {SP}b"


def test_a_name_shows_whole_up_to_255_characters_then_its_start_end_and_length():
    """Task 17 re-review N-2: a name with no space showed whole however long, so 2000 file names of 4,000 characters
    made one listing item 24 MB. Past NAME_SHOWN (255) shown characters any value is cut as start + end + length."""
    from gpubox.escape import NAME_SHOWN

    assert NAME_SHOWN == 255
    assert capped("a" * 255, 64) == "a" * 255
    assert capped("a" * 256, 64) == "a" * 127 + "..." + "a" * 127 + " (256 characters)"
    assert capped("é" * 31, 64) == "\\u{00E9}" * 31  # 248 shown
    # 256 shown: cut between whole escapes
    assert capped("é" * 32, 64) == "\\u{00E9}" * 15 + "..." + "\\u{00E9}" * 15 + " (32 characters)"


def test_printable_ascii_passes_unchanged():
    assert shown("app/deployment.py") == "app/deployment.py"
    assert not flagged("gpubox-chat-a1b2c3")


@pytest.mark.parametrize(
    ("raw", "out"),
    [
        ("\x1b[2Jfake", "\\u{001B}[2Jfake"),  # an escape code that would clear the summary (N6)
        ("a" + chr(0x202E) + "exe.txt", "a\\u{202E}exe.txt"),  # right-to-left override
        ("zero" + chr(0x200B) + "width", "zero\\u{200B}width"),
        ("caf" + chr(0xE9), "caf\\u{00E9}"),  # other non-ASCII: escaped and flagged
        ("tab\there", "tab\\u{0009}here"),
        ("csi" + chr(0x9B) + "2J", "csi\\u{009B}2J"),  # C1 controls: one-byte CSI and OSC
        ("osc" + chr(0x9D) + "0;x", "osc\\u{009D}0;x"),
        ("del" + chr(0x7F), "del\\u{007F}"),
        (
            "\x1b]8;;https://evil.example\x07click\x1b]8;;\x07",  # a whole OSC 8 hyperlink
            "\\u{001B}]8;;https://evil.example\\u{0007}click\\u{001B}]8;;\\u{0007}",
        ),
        ("smile" + chr(0x1F600), "smile\\u{1F600}"),  # above U+FFFF: five hex digits
    ],
)
def test_everything_else_is_escaped_and_flagged(raw, out):
    assert shown(raw) == out and flagged(raw)
    assert all(" " <= ch <= "~" for ch in shown(raw))  # printable ASCII only: no control survives


def test_a_backslash_is_doubled_but_not_flagged():
    """A backslash is printable ASCII: doubled, so `\\u{...}` in a name can't pass for an escape, but not flagged
    (spec N6 flags controls and non-ASCII only; ruling C1)."""
    assert shown("back\\slash") == "back\\\\slash" and not flagged("back\\slash")
    assert shown("\\u{202E}") == "\\\\u{202E}"


def test_bad_file_names():
    assert bad_filename("a\x07b") and bad_filename("x" + chr(0x2066) + "y") and bad_filename("new\nline")
    assert bad_filename("zero" + chr(0x200B) + "width.py")  # a format character, not a bidi one
    assert bad_filename("csi" + chr(0x9B)) and bad_filename("osc" + chr(0x9D)) and bad_filename("del" + chr(0x7F))
    assert not bad_filename("caf" + chr(0xE9) + ".py")  # non-ASCII text is shown escaped, not refused (R-T9)


def test_names_must_be_ascii():
    assert ascii_name("gpubox-chat-a1b2c3", "resource name") == "gpubox-chat-a1b2c3"
    for bad in (
        "gpubox-" + chr(0x0441) + "hat-a1b2c3",
        "GPUBOX_" + chr(0xC9) + "NV",
        "with space",
        "",
    ):  # a Cyrillic es
        with pytest.raises(GpuboxError) as e:
            ascii_name(bad, "env var name")
        assert e.value.code == "non-ascii-name" and e.value.cause.isascii()
    with pytest.raises(GpuboxError) as e:
        ascii_name("caf" + chr(0xE9), "resource name")
    assert "the resource name 'caf\\u{00E9}' has" in e.value.cause  # shown's one backslash, not doubled by repr


def test_printable_is_one_line_and_leaves_ascii_text_as_it_is():
    """Merge re-review R3: every line break (newline, CR, NEL, U+2028) is escaped, so the text is one line; and plain
    printable ASCII comes back as the very same string, with no copy (merge re-review 2, nit a)."""
    text = "a\nb\rc\x85d\u2028e"
    assert printable(text) == "a\\u{000A}b\\u{000D}c\\u{0085}d\\u{2028}e" and len(printable(text).splitlines()) == 1
    plain = "gpubox: serving " * 4
    assert printable(plain) is plain


def test_on_terminal_is_true_for_a_pty_only(tmp_path):
    """A real pty is a terminal; a pipe, a file, a closed stream and an object with no isatty are not."""
    master, slave = os.openpty()
    with os.fdopen(slave, "w") as tty, (tmp_path / "f").open("w", encoding="utf-8") as f:
        assert on_terminal(tty) and not on_terminal(f) and not on_terminal(io.StringIO())
    os.close(master)
    assert not on_terminal(f) and not on_terminal(object())  # closed, and no isatty at all
