#!/usr/bin/env python3
"""Make a story's location plates by *transforming* existing plates on the image-edit endpoint.

There is no text-to-image endpoint here. Qwen-Image-Edit conditions on an input image, so it cannot invent a
location from text alone. A new story's plates therefore come from old ones. `story["plate_from"]` lists one source image per
shot, and each is told to replace its location wholesale with `story["storyboard"][i]`.

Pick a source whose *geometry* matches the target, not its subject: a corridor for a corridor, a macro for a
macro, a wide interior for a wide interior. The model keeps composition far more readily than content, which
is the whole reason this works.

    uv run --no-project --with imageio-ffmpeg python scripts/plates.py stories/<name>.json [--force]
"""
import base64, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = 20       # plates are sent to H3 and pinned fully_preserved, so they get more steps than panels
SIZE = "1280x720"

REPLACE = (
    "Completely replace the location in this image with a different place, keeping nothing of the original "
    "scene, its objects, its colours or its time of day. Keep only the camera's composition and sense of "
    "depth. The new place is: "
)


def main():
    story = json.loads(Path(sys.argv[1]).read_text())
    force = "--force" in sys.argv[2:]
    out = ROOT / story["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    sources = story.get("plate_from")
    if not sources:
        sys.exit("story has no plate_from: list one source image per shot")
    boards = story["storyboard"]
    if len(sources) != len(boards):
        sys.exit(f"plate_from has {len(sources)} entries for {len(boards)} storyboard prompts")

    for i, (src, board) in enumerate(zip(sources, boards), 1):
        jpg = out / f"hero{i:02d}.jpg"
        if jpg.exists() and not force:
            print(f"{jpg.name}: already there", flush=True)
            continue
        src = ROOT / src
        if not src.exists():
            print(f"{jpg.name}: no source {src}", file=sys.stderr)
            continue
        body = {"prompt": REPLACE + board,
                "images": [base64.b64encode(src.read_bytes()).decode()],
                "num_inference_steps": STEPS, "size": SIZE,
                "seed": story.get("seed", 0) + 100 + i}
        png = out / f"hero{i:02d}.png"
        req = out / f"hero{i:02d}.req.json"
        req.write_text(json.dumps(body))
        p = subprocess.run(["gpubox", "invoke", "--dir", story["image_app_dir"], "--file", str(req),
                            "--output", str(png), "--json"],
                           cwd=ROOT, capture_output=True, text=True)
        req.unlink()
        if p.returncode or not png.exists():
            print(f"{jpg.name}: failed: {(p.stdout or p.stderr).strip().splitlines()[-1]}", file=sys.stderr)
            continue
        import imageio_ffmpeg
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(png),
                        "-q:v", "2", str(jpg)], check=True)
        png.unlink()
        print(f"{jpg.name}: made from {src.name}", flush=True)


if __name__ == "__main__":
    main()
