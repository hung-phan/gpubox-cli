"""Swap a directory for a symlink to another one and back, as fast as possible, until killed (test_confinement)."""

import sys
from pathlib import Path

target, other = Path(sys.argv[1]), sys.argv[2]
aside = target.with_name(target.name + ".real")
while True:
    target.rename(aside)
    target.symlink_to(other)
    target.unlink()
    aside.rename(target)
