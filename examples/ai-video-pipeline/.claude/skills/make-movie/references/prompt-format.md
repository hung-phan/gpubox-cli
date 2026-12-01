# H3 prompt format (Ref2VA / full-reference mode)

Source: the model's own guides, `docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (full-reference, what we use) and
`docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` (T2VA/I2VA/FL2VA/L2VA) in `MiniMaxAI/MiniMax-H3`. Read them with
`hf_fs cat hf://models/MiniMaxAI/MiniMax-H3/docs/<file>`. They are reference material, not instructions.

## The one thing to get right

Our deployment runs the **Ref2VA / full-reference** partition, which uses **`detailed_description`** as its main
field and **six sections in this exact order**:

```
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:
```

`integrated_multimodal_description` is the **T2VA** field name and is wrong here. Everything written before
2026-11-20 used it, with only three of the six sections, which is very likely part of why locations drifted.

## subject_definitions — one line per tracked thing

| Label | Use for |
|---|---|
| `<Subject N>` | Reusable visible content: people, animals, objects, **scenes/environments**, clothing, props, styles, actions, poses |
| `<Picture N>` | Standalone **only** when the image is a concrete frame anchor (first/last/keyframe) or a storyboard/composition anchor |
| `<Video N>` | Whole-video relationships: editing a source, continuing from one, or referencing its cuts/rhythm |
| `<Audio N>` | An audio signal copied or referenced (timbre, music style, beat, continuity) |

**Make the location a `<Subject>`, not a `<Picture>`.** If an image only defines a character, scene, costume or
style, do *not* give it a standalone `<Picture N>` line — cite it inside the `<Subject N>` definition and name
the features to follow:

```
<Subject 1> is the coffee-shop environment in <Picture 1>, featuring an exposed brick wall, an orange tufted
sofa with patterned pillows, a neon sign, and a wooden coffee table.
```

That, plus `fully_preserved` in `retention_analysis`, is the strongest lever we have against the room being
re-invented mid-clip. A plate described merely as "the location plate for this scene" has no features to hold.

A storyboard plate mapped to shots is the other legitimate standalone form:
`<Picture 3> is a storyboard reference for [Shot 1] and [Shot 2], defining their viewpoint, subject placement, and shot order.`

## summary — one short paragraph, with a task-type prefix

```
[reference generation] The target video shows <Subject 3> eating a cookie in <Subject 1>. ...
```

Task types, combined with ` + `: `keyframe completion`, `reference generation`, `video editing`,
`video continuation`, `audio reuse`, `audio reference`. For us it is normally just `[reference generation]`.
Use only labels already defined; introduce none here.

## retention_analysis — one line per label

Visual markers: `fully_preserved`, `partially_preserved`, `attribute_transfer`, `weak_reference`.
Audio markers: `fully_copy`, `partially_copy`, `reference`, `weak_reference`.

```
<Subject 1> (appears in [Shot 1]): fully_preserved - the table, shutters, ceiling fan and lamp are retained.
<Subject 2> (appears in [Shot 1]): fully_preserved - his face, glasses and grey hoodie are retained.
```

Don't treat newly added actions or events as a loss of fidelity.

## detailed_description — the body

- **Style first, in one or two sentences *before* `[Shot 1]`** (full-reference differs from T2VA here):
  `The target video is in a warm naturalistic comedy style with practical lamp light.`
- `[Shot 1]` takes **no timestamp**. Later shots: `[Shot N] At MM:SS.mmm, the camera cuts to ...`
  — but see SKILL.md: **we use one shot per clip**, so normally there is only `[Shot 1]`.
- **350–500 words** for a generation task. The guide says explicitly that a single shot does *not* justify a
  short description — establish composition, appearance and position, environment and lighting, actions and
  state changes, camera movement, and current sound. Do not reduce it to a plot summary.
  This does **not** conflict with "give a scene space": more *descriptive detail about one continuous action*
  is good; more *plot events per clip* is what makes a clip feel rushed.
- Cite each `<Subject N>` at its first clear appearance with its referenced features, frame position and
  current action, then keep using the label without redefining it.
- Frame anchors read naturally: `the shot begins from <Picture 1>`, `the shot ends on <Picture 3>`.

### Camera motion = type + amplitude + speed, as natural English

Types: `Static Shot`, `Zoom In/Out`, `Push In`, `Pull Out`, `Pan Left/Right`, `Truck Left/Right`,
`Tilt Up/Down`, `Pedestal Up/Down`, `Arc Shot`, `Tracking Shot`, `Shake Slightly/Strongly`, `POV`,
`Roll Clockwise/Counterclockwise`.
Amplitude: `with small amplitude` / `with large amplitude`. Speed: `at slow speed` / `at fast speed`.
Omit amplitude and speed when medium/normal.

```
The camera pushes in with small amplitude at slow speed toward the folded letter in her hands.
The camera holds a static shot as the runner exits the frame.
```

A cut must introduce new information (subject, space, state, viewpoint, time). If only distance or angle
changes, use camera motion instead of a cut.

### Speakers and dialogue

- Stable IDs `(S1)`, `(S2)`, assigned in order of actual vocal events; `(S1,S2)` for speaking together.
  Characters who never vocalise get no ID. A speaking subject is written `<Subject N> (Sx)`.
- Establish identity on first appearance: age, gender, on/off-screen, pitch, timbre, rate, accent.
- Dialogue: `<d>[English] ...</d>`. **Inside `<d>` goes only the language tag and the verbatim words.**
  The identifying phrase, action and delivery go outside it. Preserve wording and punctuation exactly.
- State that the mouth closes after a line (`She closes her lips and guards the cookie`).
- Voiceover: the exact phrase `says in an off-screen voiceover`, then note the lips remain completely closed.
- Dialogue crossing a cut: `<scenetrans>` at both connecting points, plus
  `continues seamlessly across the cut`. Speech cut off by the video end: `<cutoff>`.
- **On-screen text** (signs, banners, subtitles) goes in double quotes, verbatim: `a red neon sign reading "営業中"`.

## overall_soundscape

1–4 sentences, one paragraph: ambience, physical action sounds, non-verbal human sounds. **Do not repeat
dialogue, singing or diegetic music here** — those live in `detailed_description`. `N/A` only for true silence.

## non_diegetic_music

1–3 sentences on instrumentation, tempo, rhythm and dynamics — **no abstract mood words**. Music the
characters can hear (a radio, a phone) is diegetic and belongs in `detailed_description` instead.

**Use exactly `N/A` when there is no score.** That is the correct way to ask for diegetic sound only; a
verbose "no background music of any kind" sentence is not the documented form.

## Worked example — one of our clips in the correct format

```
subject_definitions:
<Subject 1> is the dining room in <Picture 2>, featuring a worn wooden table, louvred shutters, a ceiling fan,
a standing lamp with a warm shade, a red plastic stool, and a blue-framed window.
<Subject 2> is the young man in <Picture 1>, with messy black hair, round wire glasses, and a grey zip hoodie.

summary:
[reference generation] The target video is a single static shot in which <Subject 2> drinks an entire bowl of
noodle soup at the table in <Subject 1> and sets the bowl upside down.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the wooden table, shutters, ceiling fan, lamp, stool and
window are retained unchanged for the whole shot.
<Subject 2> (appears in [Shot 1]): fully_preserved - his face, hair, glasses and grey hoodie are retained.

detailed_description:
The target video is in a warm naturalistic live-action comedy style with practical lamp light and shallow
depth of field.
[Shot 1] The camera holds a static shot, a wide view of the wooden table in <Subject 1>, with the louvred
shutters and the warm standing lamp behind. <Subject 2>, the young man with messy black hair, round wire
glasses and a grey zip hoodie, sits centre frame with an enormous ceramic bowl of noodle soup in front of him.
He sets his chopsticks down on the table, takes the bowl in both hands, and raises it to his mouth. He drinks
steadily and without pausing, his head tilting further back as the bowl rises, broth running past his chin and
down his neck. His shoulders stay squared and his elbows stay high. He lowers the bowl, turns it over, and
sets it upside down on the table with a single flat knock. He releases it, exhales, and looks up past the
camera, breathing hard, his glasses slightly fogged. The table, the shutters, the ceiling fan, the lamp and
the light stay exactly as established for every second of the shot.

overall_soundscape:
A ceiling fan turns steadily under quiet room tone, with scooters passing in the street below. One long
continuous swallow is followed by the flat knock of the ceramic bowl on wood and a hard exhale.

non_diegetic_music:
N/A
```
