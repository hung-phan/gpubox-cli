"""Raw media for Ray routes (task-endpoints study 6.2): image and audio from a raw body of the types the route takes,
from a multipart `file`, or from base64 in JSON `inputs`. Where a JSON body carries media, a URL of any scheme (data:
included) or the name of a file on the host is refused before the app sees it: the apps run with no egress by default, and fetching is
the SSRF path vLLM's MediaConnector CVEs came from, and HF's pipelines fetch an http(s) string and open one that names
a file.

Decoding holds its own limits before it allocates: an image's size comes from its header (MAX_PIXELS), and only the
formats the routes name are opened (IMAGE_FORMATS; never one whose decoder starts a program, as EPS does). Audio's
magic is checked before libsndfile opens it, then its format, rate and channels from its header (AUDIO_FORMATS,
MAX_RATE, MAX_CHANNELS), and it is read up to the route's max_audio_seconds and MAX_AUDIO_VALUES at most, before and
after resampling, so a small compressed body can't decode to gigabytes. Resampling is anti-aliased (scipy's
resample_poly). numpy, Pillow, soundfile and scipy are in both pinned Ray images (spike A), imported only by the routes
that decode."""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
from typing import TYPE_CHECKING

from .contract import media_type
from .errors import ContractError
from .validate import pointer

if TYPE_CHECKING:
    from .ingress import Call

MAX_PIXELS = 40_000_000
IMAGE_FORMATS = ("PNG", "JPEG", "MPO", "WEBP", "GIF", "BMP", "TIFF")  # catalog.json's image media types (MPO: a JPEG)
MAX_AUDIO_VALUES = 1 << 25  # every channel's samples, on every route: 128 MiB as float32 (120 s at 192 kHz mono)
MAX_RATE = 192_000  # Hz: the highest rate audio gear records at
MAX_CHANNELS = 8  # 7.1
AUDIO_FORMATS = ("WAV", "WAVEX", "RF64", "FLAC", "OGG", "MP3")  # catalog.json's audio media types, as libsndfile names
# The largest down factor of a resampling ratio (limit_denominator bounds only it). The up factor can reach the target
# rate itself (16,000 from 1 Hz), a filter of about 20 taps per unit: 320,001 at a 16 kHz target, bounded either way.
RATIO_MAX = 1000
# Any URI scheme (RFC 3986's letter, then letters, digits, + - .), data: included, matched after strip and casefold
# (url_scheme). Base64 never holds a ':', so this refuses no real media; a Windows path (C:\a.png) reads as scheme c:,
# also refused, which costs nothing: the apps run on Linux.
SCHEME = re.compile(r"[a-z][a-z0-9+.-]{0,31}:")
LEADING = re.compile(r"\s*")  # str.isspace's whitespace, as strip() takes it
PATH_MAX = 4096  # Linux's: a longer string names no file (and base64 media is far longer)
MEDIA_KEYS = ("inputs", "image", "images", "audio", "url", "image_url")
SEND_MEDIA = "send the media as base64, or as the raw body with its content type"
ROUTE_AUDIO = "WAV, FLAC, OGG or MP3"


def audio_magic(data: bytes) -> bool:
    """Whether the bytes start as one of the routes' audio formats (AUDIO_FORMATS) does, checked before libsndfile
    reads them, so its other parsers never see a caller's bytes: RIFF or RF64 WAVE, FLAC, Ogg, or MP3 with an ID3 tag
    or from its first frame's 11-bit sync."""
    head = data[:12]
    if head[:4] in {b"RIFF", b"RF64"}:
        return head[8:12] == b"WAVE"
    sync = len(head) > 1 and head[0] == 0xFF and head[1] >= 0xE0
    return head[:4] in {b"fLaC", b"OggS"} or head[:3] == b"ID3" or sync


def refuse_remote(doc, keys: tuple[str, ...] = MEDIA_KEYS, *, anywhere: bool = False) -> None:
    """Where a JSON body carries media (`keys`, at any depth: MEDIA_KEYS, and the runtime adds the fields the route's
    schema marks as media; a bare string or list is the media itself), ContractError 400 remote-url for a URL of any
    scheme, and for the name of a file on this host not_base64's answer; `param` is its JSON pointer. With `anywhere`
    (a route that takes media where no schema says which field: ruling N-N1), a URL in any string of the body is
    refused, as an own-code app may read media from a key no catalog names. Elsewhere a URL (a text input) is the
    model's to read, never fetched."""
    stack: list[tuple[object, str, tuple]] = [(doc, "", ())]
    while stack:
        node, key, path = stack.pop()
        if isinstance(node, dict):
            stack.extend((v, str(k), (*path, k)) for k, v in node.items())
        elif isinstance(node, list):
            stack.extend((v, key, (*path, i)) for i, v in enumerate(node))
        elif isinstance(node, str):
            media = key in keys or key == ""  # "": the body itself, or an item of a bare list
            scheme = url_scheme(node) if media or anywhere else None
            if scheme is not None:
                where = pointer(path)
                why = f"{where} holds a URL ({scheme}:), which this app never fetches: {SEND_MEDIA}"
                raise ContractError(400, "remote-url", why, param=where)
            if media and names_a_file(node):
                raise not_base64(pointer(path))


def url_scheme(text: str) -> str | None:
    """The URI scheme `text` starts with, after strip and casefold (so "HTTP\\u017f:", with a long s, is https:), or
    None. Only the head is folded: a media string runs to megabytes."""
    lead = LEADING.match(text)
    start = lead.end() if lead else 0
    found = SCHEME.match(text[start : start + 64].casefold())
    return found.group(0)[:-1] if found else None


def names_a_file(text: str) -> bool:
    """Whether a media string names a file that exists on this host, as a library would open it (HF's ASR pipeline
    reads any string that isn't http(s) as a path; load_image opens one that exists). Base64 media never does. Never
    raises on what a caller sends (ruling N-I1): os.path.exists answers False for every OSError and ValueError on every
    Python (a component past NAME_MAX, as a long base64 run is; a directory it can't search; a NUL byte), where before
    3.14 pathlib's exists() raises the first two. A name the stat can't answer is no file a library opens either."""
    name = text.strip()
    return 0 < len(name) <= PATH_MAX and os.path.exists(name)  # noqa: PTH110  pathlib's raises before 3.14


def not_base64(where: str) -> ContractError:
    """The one answer for media at `where` that isn't base64, the name of a file on this host included (ruling N-N2):
    the same text and param whether the file exists or not, so it tells no caller what the replica holds."""
    return ContractError(400, "bad-media", f"{where} isn't valid base64: {SEND_MEDIA}", param=where)


def _b64(text: str, where: str) -> bytes:
    """Base64, its whitespace (a wrapped encoding's line breaks) ignored."""
    try:
        return base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError) as e:
        raise not_base64(where) from e


def media_bytes(call: Call) -> tuple[bytes, str]:
    """The media's bytes and type ("" when base64 named none): a multipart `file`, the raw body of an image or audio
    type, or base64 in JSON `inputs` (or a bare JSON string)."""
    part = call.form.get("file")
    if part is not None:
        return part.data, part.content_type
    kind = media_type(call.content_type)
    if kind.startswith(("image/", "audio/")):
        return call.body, kind
    doc = call.doc
    value, where = (doc.get("inputs"), "/inputs") if isinstance(doc, dict) else (doc, "/")
    if isinstance(value, str):
        return _b64(value, where), ""
    raise ContractError(
        400, "bad-media", 'no media in the request: send it as the raw body, a multipart "file", or base64 in "inputs"'
    )


def image_of(call: Call):
    """The request's image as an RGB PIL image; ContractError 400 bad-media for one past MAX_PIXELS, of a format no
    route takes, or that doesn't decode."""
    from PIL import Image

    data, _ = media_bytes(call)
    try:
        img = Image.open(io.BytesIO(data), formats=IMAGE_FORMATS)
        width, height = img.size
        if width * height > MAX_PIXELS:
            raise ContractError(
                400, "bad-media", f"the image is {width}x{height} pixels; at most {MAX_PIXELS} pixels in all"
            )
        img.load()
        return img.convert("RGB")
    except ContractError:
        raise
    except Exception as e:  # any decoder's refusal of untrusted bytes is the media's, never the app's 500
        raise ContractError(400, "bad-media", f"the image can't be decoded ({type(e).__name__})") from e


def resample(samples, sr: int, target: int):
    """`samples` at `target` Hz with scipy's polyphase resampler, whose anti-alias filter drops what lies past the
    target's Nyquist instead of folding it into the band a model reads (linear interpolation kept a 10-15 kHz tone at
    -2 to -4 dB when 48 kHz went to 16 kHz). The ratio's down factor is bounded (RATIO_MAX) for an odd rate; the up
    factor is at most the target, so the filter is bounded too (RATIO_MAX's note). The same array when the rate
    already is."""
    if sr == target:
        return samples
    from fractions import Fraction

    from scipy.signal import resample_poly  # pyrefly: ignore[untyped-import]  scipy ships no stubs

    ratio = Fraction(target, sr).limit_denominator(RATIO_MAX)
    return resample_poly(samples, ratio.numerator, ratio.denominator).astype("float32", copy=False)


def audio_of(call: Call, target_sr: int | None = None):
    """The request's audio as mono float32 samples and their rate (resampled to `target_sr` when given). Before
    libsndfile reads a byte, 400 bad-media for bytes that don't start as a route's format does (audio_magic); from the
    header, before a sample is decoded, 400 bad-media for a format no route takes (AUDIO_FORMATS), a rate past
    MAX_RATE or more than MAX_CHANNELS channels. Then at most the route's max_audio_seconds, MAX_AUDIO_VALUES samples
    (every channel's) and, with a target rate, what resamples to MAX_AUDIO_VALUES are read, plus one frame to tell,
    and more is 413 audio-too-long naming the bound. 400 bad-media for audio that doesn't decode."""
    import soundfile

    data, _ = media_bytes(call)
    if not audio_magic(data):
        raise ContractError(400, "bad-media", f"the audio isn't {ROUTE_AUDIO}, the formats the routes take")
    limit = call.route.limits.get("max_audio_seconds")
    try:
        with soundfile.SoundFile(io.BytesIO(data)) as f:
            sr, frames, channels, fmt = f.samplerate, f.frames, f.channels, f.format
            if fmt not in AUDIO_FORMATS:
                raise ContractError(400, "bad-media", f"{fmt} audio isn't one the routes take: send {ROUTE_AUDIO}")
            if not (1 <= sr <= MAX_RATE and 1 <= channels <= MAX_CHANNELS):
                raise ContractError(
                    400, "bad-media", f"{sr} Hz, {channels} channels: at most {MAX_RATE} Hz and {MAX_CHANNELS} channels"
                )
            caps = {"values": MAX_AUDIO_VALUES // channels}  # the frames each bound allows; the first smallest binds
            if limit:
                caps = {"time": int(limit * sr), **caps}
            if target_sr:
                caps["resampled"] = MAX_AUDIO_VALUES * sr // target_sr
            bound = min(caps, key=caps.__getitem__)
            allowed = caps[bound]
            samples = f.read(frames=allowed + 1, dtype="float32", always_2d=False)
    except (RuntimeError, ValueError, TypeError, OSError) as e:  # libsndfile's refusal (a RuntimeError)
        raise ContractError(400, "bad-media", f"the audio can't be decoded ({type(e).__name__})") from e
    if len(samples) > allowed:
        most = {
            "time": f"at most {limit} s per request",
            "values": f"at most {MAX_AUDIO_VALUES} samples per request in all ({channels} channels at {sr} Hz)",
            "resampled": f"at most {MAX_AUDIO_VALUES} samples per request at {target_sr} Hz",
        }[bound]
        raise ContractError(413, "audio-too-long", f"{frames / sr:.0f} s of audio; {most}")
    if samples.ndim > 1:
        samples = samples.mean(axis=1, dtype="float32")
    if target_sr:
        return resample(samples, sr, target_sr), target_sr
    return samples, sr
