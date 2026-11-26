"""Speech to text and text to speech (study 3): the Hub library's pipelines, each on the head that pipeline would
load, checked first (checked_pipeline: a decoder's or CTC's for ASR, a waveform's or a spectrogram's for TTS).

ASR takes raw audio, base64 in JSON, or OpenAI's multipart `file` on /v1/audio/transcriptions (spike R1), decoded by
the runtime at its own rate for the pipeline to resample, at most the route's max_audio_seconds. Past 30 s it takes
the path the pipeline's own kind of model (its `type`) decodes long audio with (long_form): CTC chunks, the kind with
its own sequential long-form windows (LONG_FORM) uses them, and any other model refuses it: a decoder reading one
30 s window, and a transducer, whose chunks the pipeline doesn't trim. A decoder has one deadline for the whole call
(max_time_s, or the checkpoint's own shorter max_time, however many windows), counted from the call's arrival
(stubs.started_at): the running call stops at its next generate step after it, and each later long-form window still
runs one encoder pass (and one step), so a transcript the deadline cut misses its tail, and is marked (stubs.marked). Each window
takes at most the decoder's positions less room for the previous window's text and its start tokens (deadline). TTS
answers the route's reply type, WAV: an OpenAI client that omits response_format gets WAV, not OpenAI's mp3. A TTS
model that generates stops at max_time (generation_bound). What a route's request may say and this code doesn't do is
refused (400 unsupported-parameter), never ignored (Task 7 review M7): another voice, speed, instructions, an SSE
stream, a reply format other than WAV, a transcription format other than json or text, any form field but the file,
the model and the format. The route's max_input_length (2,000 characters) is what holds a text's length; the OpenAI
schema's own 4,096 is never reached."""

from __future__ import annotations

import io
import math
import time

from .errors import ContractError
from .ingress import Reply
from .stubs import audio_input, checked_pipeline, library, marked, max_time_of, params, started_at, time_bound

ASR = "automatic-speech-recognition"
TTS = "text-to-audio"  # the library's own name for text-to-speech (an alias it may drop: test_pipeline_tasks)
# OpenAI's two audio shapes (catalog.json), on their own routes or /predict as their alias
OPENAI_ASR, OPENAI_TTS = "openai.transcription", "openai.speech"
CHUNK_S = 30  # one window of a speech decoder; past it, long_form
# The ASR pipeline's own kinds of model (its `type`, the library's classification, never a model ID): the decoder
# kind with its own sequential long-form windows (its paper's section 3.8), and the decoders (seq2seq*), which generate
LONG_FORM, DECODER = "seq2seq_whisper", "seq2seq"
CHUNKED = ("ctc", "ctc_with_lm")  # the kinds whose chunks the pipeline trims of their overlap (its postprocess)
START_TOKENS = 4  # the longest start sequence of a long-form window: start, language, task, no-timestamps (M-a)
FORM_FIELDS = ("file", "model", "response_format")
TEXT_FORMATS = ("json", "text")
WAV = ("wav", "audio/wav")  # the TTS routes' reply type (catalog.json): the one format they answer
VOICE = "default"  # a model has the one voice it was trained with
OPENAI_SPEECH = frozenset({"input", "model", "voice", "response_format", "speed", "stream_format"})


def load(weights: str, settings: dict, gpus: int = 0):
    return checked_pipeline(ASR if settings["task"] == ASR else TTS, weights, gpus)


def long_form(kind: str, seconds: float) -> dict:
    """The pipeline's arguments for audio of `seconds`, by the pipeline's own kind of model (its `type`): up to one
    window (CHUNK_S), none; past it, CTC chunks (CHUNKED: the pipeline trims each chunk's overlap, its standard
    path); the LONG_FORM kind decodes in its own sequential windows (timestamps on, no chunks: the library calls
    chunking "very experimental" for decoders); any other model refuses longer audio, never merged approximately: a
    decoder reads one window, and a transducer's chunks aren't trimmed (each overlap would be transcribed twice)."""
    if seconds <= CHUNK_S:
        return {}
    if kind == LONG_FORM:
        return {"return_timestamps": True}
    if kind not in CHUNKED:
        raise ContractError(
            400,
            "input-too-long",
            f"the audio is {seconds:.1f} s; this model transcribes at most {CHUNK_S} s at a time: send shorter audio",
        )
    return {"chunk_length_s": CHUNK_S}


def deadline(model, settings: dict, started: float) -> dict:
    """A decoder's generate() bounds for one call: one deadline from `started`, shared by every window (generate's own
    max_time starts again in each), of max_time_s or the checkpoint's own shorter max_time (max_time_of); and where
    its config says how many positions its decoder has, at most those less the room a long-form window's prompt can
    take: the previous window's text (at most half the positions, less one, plus its start token) and the longest
    start sequence (START_TOKENS), so a checkpoint that conditions on the previous text (condition_on_prev_tokens) is
    never refused by the library: 220 of 448. The pipeline's default is 256, or the model's own max_length.
    `started` is time.time(), the clock the criteria reads."""
    lib, own_gen = library(), getattr(model, "generation_config", None)  # None: a model that never generates
    seconds = max_time_of(getattr(own_gen, "max_time", None), settings["max_time_s"])
    gen: dict = {"stopping_criteria": lib.StoppingCriteriaList([lib.MaxTimeCriteria(seconds, started)])}
    positions = getattr(model.config, "max_target_positions", None)
    if isinstance(positions, int) and positions > 2 * START_TOKENS:
        cap = positions - positions // 2 - START_TOKENS
        own = getattr(own_gen, "max_new_tokens", None)
        gen["max_new_tokens"] = min(own, cap) if isinstance(own, int) else cap
    return gen


def _form(call) -> str:
    """OpenAI's transcription form: the format it asks for, after refusing the fields this code doesn't serve."""
    extra = sorted(set(call.form) - set(FORM_FIELDS))
    if extra:
        raise ContractError(
            400,
            "unsupported-parameter",
            f"{call.route.path} takes the form fields {', '.join(FORM_FIELDS)}; not {', '.join(extra)}",
            param=extra[0],
        )
    part = call.form.get("response_format")
    fmt = part.data.decode("utf-8", errors="replace").strip() if part is not None else "json"
    if fmt not in TEXT_FORMATS:
        raise ContractError(
            400, "unsupported-parameter", f"response_format takes {', '.join(TEXT_FORMATS)}", param="response_format"
        )
    return fmt


def _max_time(model, settings: dict) -> float:
    return max_time_of(getattr(getattr(model, "generation_config", None), "max_time", None), settings["max_time_s"])


def _asr(pipe, call, settings: dict):
    kind = str(getattr(pipe, "type", ""))
    seconds = _max_time(pipe.model, settings)
    fmt = _form(call) if call.route.shape == OPENAI_ASR else "json"
    params(call, ())  # the HF route's JSON body: no parameter is honoured
    audio = audio_input(call, pipe.feature_extractor.sampling_rate)
    # the call's one deadline counts from its arrival (RT-3), decoding included; a decoder's only. After the request's
    # own checks (N-2): a bad form or bad audio is the 400 a retry would hit too, never a 504
    started = started_at(call, seconds) if kind.startswith(DECODER) else time.time()
    kw = long_form(kind, len(audio["raw"]) / audio["sampling_rate"])
    if kind.startswith(DECODER):  # a decoder: stop generating inside 60 s, all its windows together
        kw["generate_kwargs"] = deadline(pipe.model, settings, started)
    text = str(pipe(audio, **kw)["text"]).strip()
    reply = Reply(text.encode("utf-8"), "text/plain; charset=utf-8") if fmt == "text" else {"text": text}
    return marked(reply, call, started=started, seconds=seconds) if kind.startswith(DECODER) else reply


def _speech_options(call) -> str:
    """The text of a TTS request, after refusing what this code can't honour."""
    doc = call.doc
    if call.route.shape != OPENAI_TTS:
        params(call, ())  # generation_parameters: not honoured, so refused
        return doc["inputs"]
    extra = sorted(set(doc) - OPENAI_SPEECH)
    if extra:  # instructions: voice control the model doesn't take
        raise ContractError(
            400, "unsupported-parameter", f"{call.route.path} doesn't take {', '.join(extra)}", param=f"/{extra[0]}"
        )
    if doc.get("voice", VOICE) != VOICE:
        raise ContractError(400, "unsupported-parameter", f'this model has one voice: "{VOICE}"', param="/voice")
    if not math.isclose(float(doc.get("speed", 1.0)), 1.0):
        raise ContractError(400, "unsupported-parameter", "speed other than 1.0 isn't supported", param="/speed")
    if doc.get("stream_format", "audio") != "audio":
        raise ContractError(
            400,
            "unsupported-parameter",
            'stream_format takes "audio": the route answers the whole file, never an SSE stream',
            param="/stream_format",
        )
    if doc.get("response_format", WAV[0]) != WAV[0]:
        raise ContractError(
            400,
            "unsupported-parameter",
            f"response_format takes {WAV[0]}: the route answers {WAV[1]}",
            param="/response_format",
        )
    return doc["input"]


def generation_bound(model, settings: dict, started: float) -> dict:
    """The TTS pipeline's time bound: max_time from `started` (the call's arrival, stubs.started_at: RT-3) for a model
    that generates (an autoregressive codec model or a spectrogram decoder, which can run on: ml-review, audio); none
    for one that answers in one pass (a non-autoregressive waveform model). The checkpoint's own shorter max_time
    holds (max_time_of)."""
    if not model.can_generate():
        return {}
    return {"generate_kwargs": time_bound(started, _max_time(model, settings))}


def wav(audio, rate: int) -> bytes:
    """The TTS pipeline's audio as WAV: it answers stereo as (channels, samples), soundfile takes (frames, channels)."""
    import numpy as np
    import soundfile

    a = np.asarray(audio, dtype="float32").squeeze()
    buf = io.BytesIO()
    soundfile.write(buf, a.T if a.ndim == 2 and a.shape[0] < a.shape[1] else a, rate, format="WAV")
    return buf.getvalue()


def _tts(pipe, call, settings: dict):
    text = _speech_options(call)
    generates = pipe.model.can_generate()
    seconds = _max_time(pipe.model, settings)
    started = started_at(call, seconds) if generates else time.time()
    out = pipe(text, **generation_bound(pipe.model, settings, started))
    reply = Reply(wav(out["audio"], int(out["sampling_rate"])), WAV[1])
    return marked(reply, call, started=started, seconds=seconds) if generates else reply  # RT-4: a cut is marked


def predict(pipe, call, settings: dict):
    return _asr(pipe, call, settings) if settings["task"] == ASR else _tts(pipe, call, settings)
