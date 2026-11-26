"""The T1 Docker tier's leftover sweep (final review T-3), as the AWS tier's verify sweep: serve() removes its container
and network in finally blocks, but a killed run (SIGKILL, a timeout's kill) leaves gpubox-t1-* containers, holding
the model's files and a CPU quota, and their --internal networks. serve() labels each with the pid of the test process
that started it (engines_local.OWNER_LABEL), so the sweep removes only what a run that has ended left: at the
session's start, those whose owner is gone; at its end, this run's own. Another T1 session's live containers on the
same daemon are never touched (final re-review RR-2). Each removed one is named in a failure, as the reaper's
--verify does."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from tests.harness import engines_local

if TYPE_CHECKING:
    from pathlib import Path


def alive(pid: str) -> bool:
    """Whether the process `pid` still runs on this host (a value that isn't a pid counts as alive: not ours to
    remove)."""
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (ValueError, PermissionError):
        return True
    return True


def leftovers(config: Path, *, mine: bool) -> list[tuple[str, str]]:
    """(kind, name) of the labelled T1 containers and networks the daemon has, `container` or `network`: this
    process's own (`mine`), or those whose owner has ended."""
    prefix, fmt = engines_local.NAME_PREFIX, f'{{{{.Label "{engines_local.OWNER_LABEL}"}}}}'
    label = f"label={engines_local.OWNER_LABEL}"
    names = engines_local.docker(
        "ps",
        "-a",
        "--filter",
        f"name=^{prefix}",
        "--filter",
        label,
        "--format",
        "{{.Names}} " + fmt,
        config=config,
        timeout=120,
        check=False,
    )
    nets = engines_local.docker(
        "network",
        "ls",
        "--filter",
        f"name=^{prefix}net-",
        "--filter",
        label,
        "--format",
        "{{.Name}} " + fmt,
        config=config,
        timeout=120,
        check=False,
    )
    found = []
    for kind, text in (("container", names), ("network", nets)):
        for line in text.splitlines():
            name, _, pid = line.strip().partition(" ")
            if name and (pid == engines_local.owner() if mine else not alive(pid)):
                found.append((kind, name))
    return found


def swept(config: Path, *, mine: bool) -> list[str]:
    """Remove the leftovers (containers first: a network in use can't go), and name each one removed."""
    found = leftovers(config, mine=mine)
    for kind, name in sorted(found, key=lambda item: item[0] != "container"):
        args = ("rm", "-f", name) if kind == "container" else ("network", "rm", name)
        engines_local.remove(*args, config=config)
    return [f"{kind} {name}" for kind, name in found]


@pytest.fixture(scope="session", autouse=True)
def no_t1_leftovers(tmp_path_factory):
    """Fails, naming each, when a run left T1 containers or networks: an ended run's at the start (removed now, so
    the next run starts clean), this run's at the end."""
    config = tmp_path_factory.mktemp("t1-sweep-docker")  # a private DOCKER_CONFIG: ~/.docker is never read
    before = swept(config, mine=False)
    if before:
        pytest.fail("an earlier T1 run left these (now removed): " + ", ".join(before))
    yield
    after = swept(config, mine=True)
    assert after == [], "this T1 run left these (now removed): " + ", ".join(after)


@pytest.fixture(scope="module")
def docker_config(request, tmp_path_factory):
    """A docker config dir with the module's image pulled (the module's IMAGE)."""
    path = tmp_path_factory.mktemp("docker")
    engines_local.pull(request.module.IMAGE, path)
    return path
