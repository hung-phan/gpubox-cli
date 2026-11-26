"""Helm's post-renderer for a gpubox-made cluster: stdin's images pinned to their digests (spec.pin_images)."""

import sys

from gpubox.targets.cluster.spec import pin_images


def main() -> int:
    sys.stdout.write(pin_images(sys.stdin.read()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
