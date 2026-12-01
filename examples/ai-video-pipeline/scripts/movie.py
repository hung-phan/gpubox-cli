#!/usr/bin/env python3
"""Make a short film from a story JSON with MiniMax-H3 Ref2VA on gpubox, then edit it with ffmpeg.

Usage:  uv run --no-project --with imageio-ffmpeg python scripts/movie.py stories/goose.json [--storyboard]
        --storyboard: only write out_dir/storyboard.html (portraits + hero frames + scene text) for review.

Generation: one `gpubox invoke --job` per scene (15 s clip), each given the character portraits, the
scene's storyboard hero frame (out_dir/heroNN.jpg, if present) and, if room is left, the previous clip's last frame. Resumable: clips already on disk are kept.
Edit (OpenMontage-style): loudness-normalize each clip (-16 LUFS), join with short crossfades (video
xfade + audio acrossfade), one color grade, optional single music bed ducked under dialogue, final
loudness -14 LUFS / -1.5 dBTP.
"""
import base64, json, re, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_IMAGES = 4          # gpubox --job limit
MIN_PER_CLIP = 26       # measured on ml.p4d.24xlarge, image refs, 15 s 768p
GRADES = {
    "none": "null",
    "warm": "eq=contrast=1.05:saturation=1.08,colorbalance=rs=0.03:gs=0.01:bs=-0.03",
    "cool": "eq=contrast=1.05:saturation=1.02,colorbalance=rs=-0.03:bs=0.04",
    "vintage": "eq=contrast=1.08:saturation=0.85,colorbalance=rs=0.04:bs=-0.02,noise=alls=6:allf=t",
}


def ffmpeg_bin():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, **kw)


def duration(ff, path):
    err = subprocess.run([ff, "-i", str(path)], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


HERO = ("is the location plate for this scene: use its setting, layout and lighting; it has no people, "
        "so every person comes from the portraits.")
PREV = "is the last frame of the previous scene; this scene continues the same story with the same characters, look and lighting."


# Into-scene transitions (story["transitions"][k-1] is the one into scene k+1; default "dissolve"):
# match = the scene continues the same moment (short dissolve; the previous frame outranks the plate),
# dissolve = same day or place, black = a time or place jump (fade through black).
TRANSITIONS = {"match": ("fade", 0.3), "dissolve": ("fade", 0.8), "black": ("fadeblack", 1.2)}


def transition(story, k):
    """Transition into scene k+1 (k = 1 for the cut from scene 1 to scene 2)."""
    tr = story.get("transitions", [])
    return tr[k - 1] if k - 1 < len(tr) else "dissolve"


def cast(story, scene):
    """The characters a scene names with <Name> tags. A scene that names none has none: a location-only
    beat must not be handed every portrait. (This used to fall back to all characters, which quietly put
    every character's reference into shots they were never in.)"""
    return [c for c in story["characters"] if f"<{c['name']}>" in scene]


def references(story, out, i):
    """Images for scene i, in <Picture N> order: portraits of the scene's cast, then its location plate
    (out/heroNN.jpg) if there is one, then the previous clip's last frame if there is room (gpubox takes at
    most 4 images)."""
    # A character may give several photos ("images"): one subject defined from two angles holds a
    # likeness better than one. They are tagged char0/char1/... so build_prompt can group them.
    refs = []
    for n, c in enumerate(cast(story, story["scenes"][i])):
        for img in (c.get("images") or [c["image"]]):
            refs.append((ROOT / img, f"char{n}"))
    # story["plates"]: which heroNN.jpg each scene uses (1-based), so several scenes in the same
    # location share one plate and the room stays the same across the cut. Default: one plate per scene.
    plates = story.get("plates")
    hero = out / f"hero{(plates[i] if plates else i + 1):02d}.jpg"
    # The previous clip's last frame. Off by default (prev_frame): in one-shot clips it competes with the
    # location plate and can drag the previous composition into a new place.
    prev = (out / f"last{i:02d}.jpg", "prev") if i > 0 and story.get("prev_frame", False) else None
    if prev and transition(story, i) == "match":   # same moment: continuity first, then the plate if room
        refs.append(prev); prev = None
    if hero.exists() and len(refs) < MAX_IMAGES:
        refs.append((hero, "plate"))
    if prev and len(refs) < MAX_IMAGES:
        refs.append(prev)
    assert len(refs) <= MAX_IMAGES, f"scene {i + 1}: at most {MAX_IMAGES} images: name at most 3 characters in it"
    return refs


def build_prompt(story, scene, refs, audio=False, plate_no=None):
    """H3 full-reference (Ref2VA) prompt: the six sections the model's own guide specifies, in order —
    subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape,
    non_diegetic_music. See .claude/skills/make-movie/references/prompt-format.md.

    The location is declared as a <Subject> with named features (from story["locations"]) and pinned
    fully_preserved, which is what holds the room; a bare "<Picture N> is the location plate" gives the
    model nothing to keep. `integrated_multimodal_description` is the T2VA field name and is wrong here."""
    chars = cast(story, scene)
    subs, ret, n, pic = [], [], 0, 0
    for j, c in enumerate(chars):
        shots = [f"<Picture {pic + k + 1}>" for k in range(sum(1 for _, kd in refs if kd == f"char{j}"))]
        pic += len(shots)
        n += 1
        where = shots[0] if len(shots) == 1 else " and ".join(shots) + " (the same person from two angles)"
        subs.append(f"<Subject {n}> is {c['name']}, {c['desc']}, shown in {where}.")
        ret.append(f"<Subject {n}> (appears in [Shot 1]): fully_preserved - {c['name']}'s "
                   f"{c.get('keep', 'face, hair and outfit')} are retained exactly as in {where}.")
    for path, kind in refs:
        if kind.startswith("char"):
            continue
        n += 1; pic += 1
        if kind == "plate":
            feat = (story.get("locations") or {}).get(str(plate_no), "the location shown")
            subs.append(f"<Subject {n}> is the location in <Picture {pic}>, featuring {feat}.")
            ret.append(f"<Subject {n}> (appears in [Shot 1]): fully_preserved - {feat} are retained "
                       f"unchanged for every second of the shot.")
        else:
            subs.append(f"<Picture {pic}> is the last frame of the previous shot, used as a continuity anchor "
                        f"for the same characters, look and lighting.")
            ret.append(f"<Picture {pic}> (continuity anchor for [Shot 1]): partially_preserved - the look and "
                       f"lighting carry over; the composition is new.")
    if audio:
        subs.append("<Audio 1> is the previous shot's closing soundtrack.")
        ret.append("<Audio 1>: reference - its instrumentation and tempo continue without copying the signal.")
    for i, c in enumerate(chars, 1):
        scene = scene.replace(f"<{c['name']}>", f"<Subject {i}>")
    # The summary must describe THIS shot only. A film-wide logline here leaks into every clip: H3 read
    # "follows a small spirit" and put the creature into a shot that never named it.
    who = " and ".join(f"<Subject {i}>" for i in range(1, len(chars) + 1))
    where = f"<Subject {len(chars) + 1}>" if any(k == "plate" for _, k in refs) else "the location"
    summary = (f"A single continuous shot of {who} in {where}. Only the subjects defined above appear; "
               f"no other person, animal or creature is in the frame."
               if chars else
               f"A single continuous shot of {where} with no person, animal or creature in the frame.")
    music = ("non_diegetic_music: " + story["score"]
             if story.get("score") and not story.get("music_bed") else "non_diegetic_music: N/A")
    return ("subject_definitions:\n" + "\n".join(subs)
            + "\n\nsummary:\n[reference generation] " + summary
            + "\n\nretention_analysis:\n" + "\n".join(ret)
            + "\n\ndetailed_description:\n" + story["style"] + "\n" + scene
            + "\n\noverall_soundscape:\n" + story["soundscape"]
            + "\n\n" + music)


def preflight(story, todo):
    st = json.loads(run(["gpubox", "status", "--dir", story["app_dir"], "--json"], capture_output=True, cwd=ROOT).stdout)
    if st.get("state") != "serving":
        sys.exit(f"deployment {st.get('deployment')} is {st.get('state')}: run `gpubox start --dir {story['app_dir']}` "
                 "and approve it, then run this again")
    if st.get("warm_until") and todo:
        left = (datetime.fromisoformat(st["warm_until"].replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds() / 60
        need = todo * MIN_PER_CLIP
        if need > left:
            print(f"warning: {todo} clips need ~{need} min but the warm window ends in {left:.0f} min; "
                  "clips after that fail with zero-copies (rerun after `gpubox start` to resume)", file=sys.stderr)


def generate(story, ff, out):
    clips = [out / f"clip{i:02d}.mp4" for i in range(1, len(story["scenes"]) + 1)]
    todo = sum(not c.exists() for c in clips)
    if todo:
        preflight(story, todo)
    for i, (scene, clip) in enumerate(zip(story["scenes"], clips)):
        if not clip.exists():
            refs = references(story, out, i)
            images = [p for p, _ in refs]
            tail = out / f"tail{i:02d}.mp3"   # the previous clip's last 10 s of sound: the next clip continues its score
            if i > 0 and not story.get("music_bed") and story.get("audio_chain", True):
                run([ff, "-v", "error", "-y", "-sseof", "-10", "-i", str(clips[i - 1]), "-vn", "-c:a", "libmp3lame", "-b:a", "128k", str(tail)])
            # "seconds" is a number for the whole film, or a list of one duration per scene (4-15 each):
            # give a held beat its time and let a quick gag be short. Keep each scene's [Shot N, a-b s]
            # timings inside its own duration.
            secs = story.get("seconds", 15)
            dur = secs[i] if isinstance(secs, list) else secs
            extra = {"task": "ref2va",
                     "target": {"short_edge": story.get("short_edge", 768), "aspect_ratio": story.get("aspect", "16:9"),
                                "duration_seconds": dur},
                     "conditions": [{"type": "image", "uri": f"gpubox:image:{k}", "role": "reference"} for k in range(len(images))]}
            # audio_chain = false: no previous-clip audio reference. It passes the whole previous mix
            # (dialogue and effects, not just score), so H3 bleeds the last scene's speech into this one,
            # and it roughly doubles job time (12.9 vs 8.7 min measured).
            audio = i > 0 and not story.get("music_bed") and story.get("audio_chain", True)
            if audio:
                extra["conditions"].append({"type": "audio", "uri": "gpubox:audio:0", "role": "reference"})
            plate_no = (story.get("plates") or [])[i] if story.get("plates") else i + 1
            body = {"prompt": build_prompt(story, scene, refs, audio, plate_no), "seed": story.get("seed", 0) + i, "extra": extra}
            print(f"[{time.strftime('%H:%M:%S')}] clip {i + 1}/{len(clips)}", flush=True)
            cmd = ["gpubox", "invoke", "--dir", story["app_dir"], "--job", "--output", str(clip), "--data", json.dumps(body), "--json"]
            cmd += [x for im in images for x in ("--image", str(im))]  # order = <Picture N> order
            if audio:
                cmd += ["--audio", str(tail)]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip(), flush=True)
            if r.returncode:
                sys.exit(r.returncode)
        run([ff, "-v", "error", "-y", "-sseof", "-0.1", "-i", str(clip), "-update", "1", "-q:v", "3",
             str(out / f"last{i + 1:02d}.jpg")])
    return clips


def edit(story, ff, clips, out, final):
    grade = GRADES[story.get("grade", "warm")]
    norm = []
    for c in clips:  # same codec/fps/size for xfade, loudness -16 LUFS per clip
        n = out / f"norm_{c.name}"
        if not n.exists():
            run([ff, "-v", "error", "-y", "-i", str(c), "-vf", "fps=24,format=yuv420p", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000",
                 "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-c:a", "aac", "-b:a", "192k", str(n)])
        norm.append(n)
    durs = [duration(ff, n) for n in norm]
    inputs = sum((["-i", str(n)] for n in norm), [])
    f, v, a, length = [], "[0:v]", "[0:a]", durs[0]
    for k in range(1, len(norm)):
        kind, t = TRANSITIONS[transition(story, k)]
        off = length - t
        f.append(f"{v}[{k}:v]xfade=transition={kind}:duration={t}:offset={off:.3f}[v{k}]")
        f.append(f"{a}[{k}:a]acrossfade=d={t}:c1=qsin:c2=qsin[a{k}]")
        v, a, length = f"[v{k}]", f"[a{k}]", length + durs[k] - t
    f.append(f"{v}{grade}[vout]")
    total = length
    if story.get("music_bed"):  # one bed for the whole film, ducked under dialogue/SFX
        inputs += ["-stream_loop", "-1", "-i", str(ROOT / story["music_bed"])]
        m = len(norm)
        f.append(f"[{m}:a]atrim=0:{total:.3f},afade=t=out:st={total - 3:.3f}:d=3,volume={story.get('music_volume', 0.5)},aresample=48000[mus]")
        f.append(f"{a}asplit=2[dlg][key]")
        f.append("[mus][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[duck]")
        f.append("[dlg][duck]amix=inputs=2:duration=first:normalize=0[mix]")
        a = "[mix]"
    f.append(f"{a}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]")
    run([ff, "-v", "error", "-y", *inputs, "-filter_complex", ";".join(f), "-map", "[vout]", "-map", "[aout]",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(final)])
    return total


#: the panels are review thumbnails, so they are tuned for latency, not for pixels.
#: Measured on Qwen-Image-Edit-2511 (plate + 2 reference photos, 832x480): 10 steps 47.7 s, 16 steps 71.2 s,
#: against a ~70 s invoke timeout. Neither smaller inputs (71.2 s) nor a smaller output (68.2 s) helps:
#: QwenImageEditPlusPipeline folds every reference into the denoising sequence, so a third image raises the
#: cost of *each* step and only the step count buys the margin back.
PANEL_STEPS = 10
PANEL_SIZE = "832x480"
PANEL_REFS = 2  # plus the plate = the 3 images predict() accepts

#: Images 2..N are the same person, shown twice so the likeness carries; the plate is the shot.
PANEL_FRAME = (
    "<Picture 1> is the location. {refs} Place that one woman into the location of <Picture 1>, keeping "
    "her face, eyes, eyebrows, nose, mouth, hair and glasses exactly as the references show, and keeping "
    "the location, its architecture, props, weather and light exactly as <Picture 1> shows. She is the only "
    "person in the frame. "
)

#: Goes *after* the shot description, because the shot description is what the model weights most and the
#: likeness notes above it get under-weighted at 10 steps: half the first batch lost her glasses and one panel
#: rendered her as a child. Last word wins.
PANEL_TAIL = (
    " She is an adult woman in her late twenties, the same woman as the reference photographs, and she wears "
    "her round wire-rimmed glasses. One adult woman only, at the framing and distance described above."
)


def make_plates(story, ff, out):
    """Make the director's panels on the image-edit deployment story["image_app_dir"], one at a time.

    story["storyboard"] -> heroNN.jpg: the empty LOCATION PLATE passed to H3 as a reference. It must have
      no people: Ref2VA pins it fully_preserved, so a stranger in the plate walks into the film.
    story["previews"]   -> panelNN.jpg: the DIRECTOR'S PANEL, the character staged in that shot. Shown in the
      storyboard page for review, never sent to H3.

    A panel is now an *edit* of its plate with the character's own photographs as the likeness reference, so
    the board shows the real person. The cost is that plates themselves can no longer be generated: the
    endpoint conditions on an input image and cannot invent a location from text. A missing plate is
    reported, not requested.
    """
    refs = [ROOT / i for c in story["characters"] for i in (c.get("images") or [c["image"]])][:PANEL_REFS]
    missing = [i for i, p in enumerate(story.get("storyboard", []), 1)
               if p and not (out / f"hero{i:02d}.jpg").exists()]
    if missing:
        print(f"no plate for shot(s) {', '.join(map(str, missing))}: the image endpoint edits plates but "
              f"cannot generate one. Supply the frame, or re-point those shots at an existing plate.",
              file=sys.stderr)
    plates = story.get("plates")
    for i, prompt in enumerate(story.get("previews", []), 1):
        jpg = out / f"panel{i:02d}.jpg"
        if jpg.exists() or not prompt:
            continue
        plate = out / f"hero{(plates[i - 1] if plates else i):02d}.jpg"
        if not plate.exists() or not refs:
            continue
        frame = PANEL_FRAME.format(refs=(
            f"<Picture 2> and <Picture 3> are two photographs of the same woman, supplied only as a likeness "
            f"reference." if len(refs) > 1 else
            f"<Picture 2> is a photograph of the woman, supplied only as a likeness reference."))
        body = {"prompt": frame + prompt + PANEL_TAIL,
                "images": [base64.b64encode(p.read_bytes()).decode() for p in (plate, *refs)],
                "num_inference_steps": PANEL_STEPS, "size": PANEL_SIZE,
                "seed": story.get("seed", 0) + 300 + i}
        png = out / f"panel{i:02d}.png"
        req = out / f"panel{i:02d}.req.json"  # --data would put a megabyte of base64 on the command line
        req.write_text(json.dumps(body))
        p = subprocess.run(["gpubox", "invoke", "--dir", story["image_app_dir"], "--file", str(req),
                            "--output", str(png), "--json"],
                           cwd=ROOT, capture_output=True, text=True)
        req.unlink()
        if p.returncode or not png.exists():
            print(f"{jpg.name}: failed: {(p.stdout or p.stderr).strip().splitlines()[-1]}", file=sys.stderr)
            continue
        run([ff, "-v", "error", "-y", "-i", str(png), "-q:v", "2", str(jpg)])
        png.unlink()
        print(f"{jpg.name}: made", flush=True)


def storyboard(story, out):
    """Self-contained HTML page (images inlined) of the portraits and each scene's hero frame + script, to
    review before spending GPU time."""
    import base64, html

    def img(p):
        p = Path(p)
        if not p.exists():
            return '<div class="missing">no hero frame yet</div>'
        return f'<img src="data:image/jpeg;base64,{base64.b64encode(p.read_bytes()).decode()}">'

    cast = "".join(
        f'<figure>{"".join(img(ROOT / i) for i in (c.get("images") or [c["image"]]))}'
        f'<figcaption><b>{html.escape(c["name"])}</b>: {html.escape(c["desc"])}</figcaption></figure>'
        for c in story["characters"])
    plates, secs, trans = story.get("plates"), story.get("seconds"), story.get("transitions", [])
    names = [c["name"] for c in story["characters"]]
    rows, t0 = [], 0.0
    for i, s in enumerate(story["scenes"], 1):
        dur = (secs[i - 1] if isinstance(secs, list) else secs) or 15
        shot = re.match(r"\[Shot 1\]\s*([^.]+\.)", s)
        body = re.sub(r"^\[Shot 1\]\s*", "", s)
        body = re.sub(r"ONE SINGLE CONTINUOUS SHOT.*?never change\.\s*", "", body, flags=re.S)
        lines = re.findall(r"<d>\[[^\]]+\]\s*(.*?)</d>", s)          # planned dialogue
        who = [n for n in names if f"<{n}>" in s]
        snd = re.search(r"Sound:\s*(.+?)$", body.strip())
        action = re.sub(r"\s*Sound:.+$", "", body.strip())
        action = re.sub(r"<(/?)d>|\[English\]", "", action)
        for n in names:
            action = action.replace(f"<{n}>", n)
        dlg = "".join(f'<p class="dlg"><b>{html.escape(who[0] if who else "Voice")}:</b> '
                      f'&ldquo;{html.escape(l)}&rdquo;</p>' for l in lines)
        rows.append(
            f'<section><div class="hd"><span class="num">{i}</span>'
            f'<span class="meta">{t0:.0f}s&ndash;{t0 + dur:.0f}s &middot; {dur}s &middot; '
            f'{html.escape(", ".join(who) or "no cast")}'
            f'{" &middot; cut: " + html.escape(trans[i - 2]) if i > 1 and i - 2 < len(trans) else ""}</span></div>'
            f'<div class="panel">{img(out / f"panel{i:02d}.jpg")}</div>'
            f'<p class="shot">{html.escape(shot.group(1) if shot else "")}</p>'
            f'{dlg}<p class="act">{html.escape(action)}</p>'
            f'<p class="snd">Sound: {html.escape(snd.group(1) if snd else "—")}</p>'
            f'<details><summary>location plate sent to the model</summary>'
            f'{img(out / f"hero{(plates[i - 1] if plates else i):02d}.jpg")}</details></section>')
        t0 += dur
    scenes = "".join(rows)
    total = t0
    page = (f'<!doctype html><meta charset="utf-8"><title>{html.escape(story["title"])} storyboard</title><style>'
            'body{font:15px/1.5 system-ui;margin:0;padding:24px;background:#111;color:#eee;max-width:1500px}'
            'img{width:100%;border-radius:6px;display:block}'
            '.cast{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px}'
            '.board{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:20px}'
            'section,figure{margin:0;background:#1b1b1b;padding:14px;border-radius:10px}'
            '.hd{display:flex;align-items:center;gap:10px;margin-bottom:10px}'
            '.num{background:#e8b64c;color:#111;font-weight:700;border-radius:50%;width:28px;height:28px;'
            'display:grid;place-items:center;flex:0 0 28px}'
            '.meta{color:#999;font-size:12.5px}'
            '.shot{color:#e8b64c;font-weight:600;margin:10px 0 6px}'
            '.dlg{background:#232323;border-left:3px solid #e8b64c;padding:8px 12px;margin:8px 0;border-radius:0 6px 6px 0}'
            '.act{margin:6px 0;color:#ddd}.snd{color:#8a8a8a;font-size:13px;margin:6px 0 0}'
            'details{margin-top:10px}summary{cursor:pointer;color:#777;font-size:12.5px}'
            'h1{margin:0 0 4px}.sub{color:#888;margin:0 0 20px}'
            '.missing{padding:70px;text-align:center;color:#777;border:1px dashed #555;border-radius:6px}'
            f'</style><h1>{html.escape(story["title"])}</h1>'
            f'<p class="sub">{len(story["scenes"])} shots &middot; {total:.0f}s &middot; '
            f'{html.escape(story.get("logline",""))}</p>'
            f'<h2>Cast</h2><div class="cast">{cast}</div>'
            f'<h2>Shots</h2><div class="board">{scenes}</div>')
    path = out / "storyboard.html"
    path.write_text(page)
    return path


def main():
    story = json.loads(Path(sys.argv[1]).read_text())
    out = ROOT / story["out_dir"]; out.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_bin()
    if "--storyboard" in sys.argv[2:]:
        if story.get("image_app_dir"):
            make_plates(story, ff, out)
        print(f"storyboard: {storyboard(story, out)}")
        return
    clips = generate(story, ff, out)
    final = ROOT / story["final"]
    total = edit(story, ff, clips, out, final)
    print(f"done: {final} ({total:.1f} s)")


if __name__ == "__main__":
    main()
