#!/bin/sh
# The driving video and the model's own reference image, from the model's repository at the commit the Dockerfile
# pins. They are not in this repository: they belong to the Wan-Animate-2 authors (Apache-2.0). Run this once before
# `docker build`, from this folder.
set -eu
base=https://raw.githubusercontent.com/Wan-Video/Wan-Animate-2/3ad2fef7d61d6200c9c653e0fe47be7616b323f3/examples/demo1
curl -fsSL -o template.mp4 "$base/template.mp4"   # a person performing: the movement every character copies
curl -fsSL -o kitten.png "$base/reference.png"    # the authors' own character, to check the setup against their demo
ls -l template.mp4 kitten.png mascot.png
