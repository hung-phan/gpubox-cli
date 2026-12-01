#!/usr/bin/env python3
"""Burn the real gpubox commands over a finished cut, then add a title card.

Usage: uv run --no-project --with imageio-ffmpeg python scripts/promo_overlay.py \
           demo/gpubox-promo.mp4 demo/gpubox-promo-captioned.mp4 [--logo ../../docs/logo.jpg]

The model renders any text in a frame as gibberish, so the commands are typed on afterwards. Each caption
is placed by time: with N clips of `secs` seconds joined by `cut`-second crossfades, clip k starts at
k * (secs - cut). Keep CAPTIONS in step with the story's scenes.
"""

import subprocess
import sys
from pathlib import Path

FONT = "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf"
BOLD = "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf"
SECS, CUT, LEAD, HOLD = 6.0, 0.3, 0.4, 0.6  # clip length, crossfade, caption in after the cut, out before it
CARD = 3.2  # title card seconds

#: one (command, note) a scene, in scene order
CAPTIONS = [
    ("$ gpubox init MiniMaxAI/MiniMax-H3 --on eks", "a model ID and your cluster: that is the whole setup"),
    ("$ gpubox deploy", "it stages 144 GB of weights into your own S3"),
    ("$ gpubox approve", "you see the plan and the price before anything runs"),
    ("$ gpubox invoke --job", "one p4d.24xlarge, your VPC, no public address"),
    ("$ gpubox down", "it deletes what it made, and the billing stops"),
]
TITLE = ("deploy ML into your own cloud", "github.com/hung-phan/gpubox-cli")


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def esc(text: str) -> str:
    """drawtext's own escaping: a colon or a backslash in the text would end the option."""
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\u0027").replace("%", "\\%")


def captions(n: int) -> str:
    out = []
    for k, (cmd, note) in enumerate(CAPTIONS[:n]):
        start = k * (SECS - CUT) + LEAD
        end = start + SECS - LEAD - HOLD
        between = f"between(t,{start:.2f},{end:.2f})"
        out.append(
            f"drawtext=fontfile={FONT}:text='{esc(cmd)}':x=48:y=h-128:fontsize=34:fontcolor=white:"
            f"box=1:boxcolor=0x1b1b2bE6:boxborderw=14:enable='{between}'"
        )
        out.append(
            f"drawtext=fontfile={FONT}:text='{esc(note)}':x=48:y=h-72:fontsize=24:fontcolor=0xC9C2F2:"
            f"box=1:boxcolor=0x1b1b2bE6:boxborderw=10:enable='{between}'"
        )
    return ",".join(out)


def card(ff: str, logo: Path, out: Path, size: str, fps: int) -> None:
    w, h = (int(x) for x in size.split("x"))
    sub, link = TITLE
    run(
        [ff, "-v", "error", "-y", "-loop", "1", "-t", f"{CARD}", "-i", str(logo),
         "-f", "lavfi", "-t", f"{CARD}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
         "-filter_complex",
         f"[0:v]scale={int(w * 0.62)}:-1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2-{int(h * 0.06)}:white,"
         f"drawtext=fontfile={BOLD}:text='{esc(sub)}':x=(w-text_w)/2:y=h-{int(h * 0.20)}:fontsize={int(h * 0.055)}:fontcolor=0x2B2360,"
         f"drawtext=fontfile={FONT}:text='{esc(link)}':x=(w-text_w)/2:y=h-{int(h * 0.11)}:fontsize={int(h * 0.036)}:fontcolor=0x6B5BD6,"
         f"fps={fps},format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st={CARD - 0.6:.2f}:d=0.6[v]",
         "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)])


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def probe(ff: str, path: Path) -> tuple[str, int]:
    err = subprocess.run([ff, "-i", str(path)], capture_output=True, text=True).stderr
    import re

    size = re.search(r", (\d{3,4}x\d{3,4})", err)
    fps = re.search(r"([\d.]+) fps", err)
    return (size.group(1) if size else "1344x768"), round(float(fps.group(1)) if fps else 24)


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    logo = Path(sys.argv[sys.argv.index("--logo") + 1]) if "--logo" in sys.argv else Path("../../docs/logo.jpg")
    ff = ffmpeg()
    size, fps = probe(ff, src)
    tmp, tip = dst.with_name("_captioned.mp4"), dst.with_name("_card.mp4")
    run([ff, "-v", "error", "-y", "-i", str(src), "-vf", captions(len(CAPTIONS)), "-c:v", "libx264",
         "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", str(tmp)])
    card(ff, logo, tip, size, fps)
    # concat with the filter, not the demuxer: the card is encoded separately and only re-encoding joins
    # cleanly. Both pads are forced to one shape first: the scaled logo gives the card a SAR of its own
    # (1665:1666 measured), and concat refuses a pad whose size or SAR differs, as it does for a 44.1 kHz
    # mono film against a 48 kHz stereo card.
    fit = ("[0:v]setsar=1[v0];[1:v]setsar=1[v1];"
           "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[a0];"
           "[1:a]aformat=sample_rates=48000:channel_layouts=stereo[a1];"
           "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]")
    run([ff, "-v", "error", "-y", "-i", str(tmp), "-i", str(tip), "-filter_complex", fit,
         "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(dst)])
    tmp.unlink(), tip.unlink()
    print(f"done: {dst}")


if __name__ == "__main__":
    main()
