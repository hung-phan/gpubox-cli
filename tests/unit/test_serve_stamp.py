"""The bundle digest (M4b ruling 30): render's tree_digest of Bundle.file_sha256 against the runtime's mounted_digest
over a kubelet ConfigMap volume built for real in a temp dir as the kubelet's AtomicWriter makes it
(pkg/volume/util/atomic_writer.go:125-131, Kubernetes v1.34.0): a timestamped data directory, `..data` linking to it,
and every visible name a link through `..data`; then the same directory swapped under a walk."""

import os
import shutil
import threading
from pathlib import Path

from gpubox.serve_runtime import stamp
from gpubox.ship import bundle as bundles

FILES = {
    "deployment.py": b"app = 1\n",
    "config.yaml": b"applications: []\n",
    "gpubox_serve/routes.py": b"ROUTES = ()\n",
    "gpubox_serve/__init__.py": b"",
}
OTHER = {**FILES, "deployment.py": b"app = 2\n"}


def plain(where: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        (where / rel).parent.mkdir(parents=True, exist_ok=True)
        (where / rel).write_bytes(data)
    return where


def mount(root: Path, files: dict[str, bytes], n: int = 0) -> Path:
    """The kubelet's volume at `root`: a data directory ..<ts>/, `..data` swapped onto it (a temp link renamed over
    it, as AtomicWriter does), the old data directory removed, and each top-level name linked through `..data`."""
    root.mkdir(exist_ok=True)
    data = plain(root / f"..2026_10_23_10_00_00.{n:09d}", files)
    old = (root / stamp.DATA).readlink() if os.path.lexists(root / stamp.DATA) else None
    Path(root / "..data_tmp").symlink_to(data.name)
    Path(root / "..data_tmp").replace(root / stamp.DATA)
    if old is not None:
        shutil.rmtree(root / old)
    for top in {rel.split("/")[0] for rel in files}:
        if not os.path.lexists(root / top):
            Path(root / top).symlink_to(f"{stamp.DATA}/{top}")
    return root


def digest_of(where: Path) -> str:
    """Render's side: tree_digest over the bundle gpubox builds of the same files."""
    app = plain(where / "app", FILES)
    return stamp.tree_digest(bundles.build(app).file_sha256)


def test_the_kubelet_volume_digests_as_the_bundle_does(tmp_path):
    root = mount(tmp_path / "mnt", FILES)
    assert (root / "gpubox_serve").is_symlink() and (root / stamp.DATA).readlink().name.startswith("..2026_10_23")
    assert stamp.mounted_digest(root) == digest_of(tmp_path)


def test_a_plain_tree_digests_the_same_and_a_byte_changes_it(tmp_path):
    want = digest_of(tmp_path)
    assert stamp.mounted_digest(plain(tmp_path / "plain", FILES)) == want
    assert stamp.mounted_digest(plain(tmp_path / "other", OTHER)) != want
    assert stamp.tree_digest([("a", "1"), ("b", "2")]) == stamp.tree_digest([("b", "2"), ("a", "1")])


def test_a_link_inside_the_data_directory_is_not_followed(tmp_path):
    root = mount(tmp_path / "mnt", FILES)
    before = stamp.mounted_digest(root)
    Path(root / (root / stamp.DATA).readlink() / "linked.py").symlink_to("deployment.py")
    Path(root / (root / stamp.DATA).readlink() / "etc").symlink_to("/etc")
    assert stamp.mounted_digest(root) == before


def test_an_unreadable_tree_is_still_syncing(tmp_path):
    assert stamp.mounted_digest(tmp_path / "nowhere") is None
    root = mount(tmp_path / "mnt", FILES)
    shutil.rmtree(root / (root / stamp.DATA).readlink())  # `..data` dangles: the kubelet mid-swap, 3 times over
    assert stamp.mounted_digest(root) is None


def test_a_swap_mid_walk_gives_one_bundle_or_none(tmp_path):
    root = mount(tmp_path / "mnt", FILES)
    digests = {stamp.mounted_digest(plain(tmp_path / "a", FILES)), stamp.mounted_digest(plain(tmp_path / "b", OTHER))}
    done = threading.Event()

    def swaps() -> None:
        for n in range(1, 51):
            mount(root, OTHER if n % 2 else FILES, n)
        done.set()

    writer = threading.Thread(target=swaps)
    writer.start()
    try:
        seen = [stamp.mounted_digest(root) for _ in range(200)]
    finally:
        writer.join(60)
    assert done.is_set() and set(seen) <= digests | {None}, set(seen) - digests
