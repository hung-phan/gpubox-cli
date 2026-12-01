"""Raw media and multipart for Ray routes (study 6.2): decoded from real bytes, URLs refused, limits held."""

import base64
import io
import json
import struct
import zlib

import numpy as np
import pytest
import soundfile

from gpubox.contracts import catalog
from gpubox.serve_runtime.contract import RouteSpec
from gpubox.serve_runtime.errors import ContractError
from gpubox.serve_runtime.ingress import Call
from gpubox.serve_runtime.media import MAX_PIXELS, audio_of, image_of, media_bytes, refuse_remote, resample
from gpubox.serve_runtime.multipart import MAX_PARTS, parse

CAT = catalog.load()
PNG = CAT.example("image.png")
IMG = CAT.contract("image-classification", "ray", deployment="d").primary
ASR = CAT.contract("automatic-speech-recognition", "ray", deployment="d")


def wav(seconds: float, sr: int = 8000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    shape = (int(seconds * sr), channels) if channels > 1 else int(seconds * sr)
    soundfile.write(buf, np.zeros(shape, dtype="float32"), sr, format="WAV")
    return buf.getvalue()


def png_header(width: int, height: int) -> bytes:
    """A PNG that says it is this size (its IHDR, the part an image library reads before it decodes a pixel) and
    holds no pixel data: an empty IDAT, then IEND."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit greyscale
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


def form(*fields: tuple[str, bytes], boundary: str = "b") -> bytes:
    parts = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{n}"\r\n\r\n{v.decode()}\r\n' for n, v in fields
    )
    return (parts + f"--{boundary}--\r\n").encode()


def test_an_image_comes_raw_as_base64_or_as_a_data_url():
    assert image_of(Call(IMG, PNG, "image/png")).size == (32, 32)
    b64 = base64.b64encode(PNG).decode()
    assert image_of(Call(IMG, b"", "application/json", doc={"inputs": b64})).mode == "RGB"
    wrapped = "\n".join(b64[i : i + 76] for i in range(0, len(b64), 76))  # as `base64` wraps it
    assert image_of(Call(IMG, b"", "application/json", doc={"inputs": wrapped})).size == (32, 32)
    assert image_of(Call(IMG, b"", "application/json", doc=b64)).size == (32, 32)  # a bare JSON string
    for bad in (b"not a png", b""):
        with pytest.raises(ContractError) as e:
            image_of(Call(IMG, bad, "image/png"))
        assert e.value.code == "bad-media"
    with pytest.raises(ContractError) as e:  # NI1: a data: URL is a URL (the runtime refuses it before the handler)
        image_of(Call(IMG, b"", "application/json", doc={"inputs": f"data:image/png;base64,{b64}"}))
    assert e.value.code == "bad-media"


def test_an_image_past_the_pixel_cap_or_of_another_format_is_refused_before_it_is_decoded():
    """The size comes from the header (cap+1 pixels refused, the cap itself read on), and only the formats the
    routes name are opened: a format whose decoder runs a program (EPS) or that no route takes (ICO) never is."""
    side = int(MAX_PIXELS**0.5)
    with pytest.raises(ContractError) as e:
        image_of(Call(IMG, png_header(MAX_PIXELS + 1, 1), "image/png"))
    assert (e.value.status, e.value.code) == (400, "bad-media") and "pixels" in e.value.message
    with pytest.raises(ContractError) as e:  # within the cap: past the header, the missing pixels are its refusal
        image_of(Call(IMG, png_header(side, side), "image/png"))
    assert e.value.code == "bad-media" and "pixels" not in e.value.message

    from PIL import Image

    ico = io.BytesIO()
    Image.new("RGB", (16, 16)).save(ico, format="ICO")
    with pytest.raises(ContractError) as e:
        image_of(Call(IMG, ico.getvalue(), "image/x-image"))
    assert e.value.code == "bad-media"


def test_media_that_is_not_there_or_not_base64_is_bad_media():
    for doc in ({"inputs": 3}, {"inputs": "not base64 at all!"}, [1]):
        with pytest.raises(ContractError) as e:
            media_bytes(Call(IMG, b"", "application/json", doc=doc))
        assert (e.value.status, e.value.code) == (400, "bad-media")


@pytest.mark.parametrize(
    "url",
    [
        "https://x.example/a.png",
        "http://169.254.169.254/",
        "file:///etc/passwd",
        "s3://b/k",
        " HF://o/r",
        "file:a",
        "data:image/png;base64,AAAA",
        "DATA:,x",
        "C:\\media\\a.png",
    ],
)
def test_urls_are_refused(url):
    """NI1: any scheme (base64 never holds a ':'), data: included: a library given the string would fetch or open it."""
    with pytest.raises(ContractError) as e:
        refuse_remote({"inputs": url, "parameters": {"candidate_labels": ["a"]}})
    assert (e.value.status, e.value.code, e.value.param) == (400, "remote-url", "/inputs")


def test_urls_are_refused_wherever_media_sits_and_only_there():
    for doc, param in (
        ({"messages": [{"image_url": {"url": "https://x.example/a.png"}}]}, "/messages/0/image_url/url"),
        ({"images": ["AAAA", "gs://b/k"]}, "/images/1"),
        ("https://x.example/a.png", "/"),  # a bare JSON string or list is the media itself
        (["AAAA", "data:,x"], "/1"),
    ):
        with pytest.raises(ContractError) as e:
            refuse_remote(doc)
        assert e.value.param == param
    refuse_remote({"inputs": "AAAA", "parameters": {"hypothesis": "see https://x.example"}})
    refuse_remote(["plain", 3, None])
    # N-N1: where no schema says which field holds the media, a string anywhere that starts with a URL is refused
    anywhere = {"inputs": "AAAA", "parameters": {"note": "see https://x.example", "src": ["\tHTTP\u017f://x.example"]}}
    with pytest.raises(ContractError) as e:
        refuse_remote(anywhere, anywhere=True)
    assert (e.value.code, e.value.param) == ("remote-url", "/parameters/src/0") and "(https:)" in e.value.message


def test_only_a_string_naming_a_file_that_exists_is_a_file_name():
    """NM3: the check never raises on what a caller sends (a NUL byte, a name past PATH_MAX), and base64 is no file."""
    from gpubox.serve_runtime.media import PATH_MAX, names_a_file

    assert names_a_file("/etc/passwd") and names_a_file(" /dev/zero ")
    for text in ("a\x00b", "x" * (PATH_MAX + 1), "/no/such/file", base64.b64encode(PNG).decode(), "", "   "):
        assert not names_a_file(text), text[:20]
    with pytest.raises(ContractError) as e:
        refuse_remote({"inputs": ["AAAA", "/etc/passwd"]})
    assert (e.value.code, e.value.param) == ("bad-media", "/inputs/1")


def test_no_string_makes_the_file_check_raise_on_any_python(tmp_path):
    """Ruling N-I1: a '/'-free run over 255 characters (a small base64 image's, flat or silent media) is a name too
    long for the filesystem, and a path under a directory the app can't search is a PermissionError: stat raises
    both on every Python, and before 3.14 pathlib's exists() did too, a caller-visible 500. names_a_file answers as
    stat lets it, and never raises (make test-ray-python runs this under the Ray images' 3.13)."""
    from gpubox.serve_runtime.media import names_a_file

    assert names_a_file("A" * 300) is False
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "x").write_text("x")
    locked.chmod(0)
    try:
        try:
            (locked / "x").stat()
            searchable = True
        except OSError:  # PermissionError, unless the tests run as root
            searchable = False
        assert names_a_file(str(locked / "x")) is searchable
    finally:
        locked.chmod(0o700)


def test_audio_is_decoded_resampled_and_capped():
    samples, sr = audio_of(Call(ASR.primary, wav(1.0), "audio/wav"), target_sr=16000)
    assert sr == 16000 and len(samples) == 16000
    with pytest.raises(ContractError) as e:
        audio_of(Call(ASR.primary, wav(121.0), "audio/wav"))
    assert (e.value.status, e.value.code) == (413, "audio-too-long")
    assert len(audio_of(Call(ASR.primary, wav(120.0), "audio/wav"))[0]) == 120 * 8000  # the cap itself is taken
    assert len(resample(np.ones(100, dtype="float32"), 100, 50)) == 50
    same = np.ones(4, dtype="float32")
    assert resample(same, 8000, 8000) is same


def test_audio_is_mono_and_bounded_on_a_route_without_a_limit(monkeypatch):
    stereo, sr = audio_of(Call(ASR.primary, wav(0.5, channels=2), "audio/wav"))
    assert (stereo.ndim, len(stereo), sr) == (1, 4000, 8000)
    with pytest.raises(ContractError) as e:
        audio_of(Call(ASR.primary, b"RIFF not really", "audio/wav"))
    assert e.value.code == "bad-media"

    from gpubox.serve_runtime import media

    open_route = RouteSpec("/score", "raw", "raw", ("*",))  # no max_audio_seconds: the sample backstop holds
    monkeypatch.setattr(media, "MAX_AUDIO_VALUES", 8000)
    assert len(audio_of(Call(open_route, wav(1.0), "audio/wav"))[0]) == 8000
    with pytest.raises(ContractError) as e:
        audio_of(Call(open_route, wav(1.0, channels=2), "audio/wav"))
    assert (e.value.status, e.value.code) == (413, "audio-too-long")


def sound(frames: int, sr: int, channels: int = 1, fmt: str = "WAV") -> bytes:
    buf = io.BytesIO()
    soundfile.write(buf, np.zeros((frames, channels), dtype="float32"), sr, format=fmt)
    return buf.getvalue()


def test_audio_past_the_rate_or_channel_bound_is_refused_from_its_header():
    """Ruling I3: the sample rate and channel count come from the header, bounded before a sample is decoded (the
    review's case: a 1.4 KB FLAC at 655,350 Hz with 8 channels per 0.25 s would decode to gigabytes within 120 s), and
    each bound's cap+1 is refused, the bound itself taken. Every file here is a few kilobytes."""
    from gpubox.serve_runtime.media import MAX_CHANNELS, MAX_RATE

    for body in (sound(6553, 655_350, fmt="FLAC"), sound(1920, MAX_RATE + 1), sound(80, 8000, MAX_CHANNELS + 1)):
        with pytest.raises(ContractError) as e:
            audio_of(Call(ASR.primary, body, "audio/wav"))
        assert (e.value.status, e.value.code) == (400, "bad-media") and "at most" in e.value.message
    assert audio_of(Call(ASR.primary, sound(1920, MAX_RATE), "audio/wav"))[1] == MAX_RATE
    assert len(audio_of(Call(ASR.primary, sound(80, 8000, MAX_CHANNELS), "audio/wav"))[0]) == 80


def test_the_samples_read_are_capped_on_every_route(monkeypatch):
    """Ruling I3: within a route's max_audio_seconds the samples (every channel's) are still capped at
    MAX_AUDIO_VALUES: the cap taken, cap+1 refused. The cap is lowered here so the files stay small."""
    from gpubox.serve_runtime import media

    monkeypatch.setattr(media, "MAX_AUDIO_VALUES", 8 * 1000)
    assert len(audio_of(Call(ASR.primary, sound(1000, 8000, 8), "audio/wav"))[0]) == 1000
    with pytest.raises(ContractError) as e:
        audio_of(Call(ASR.primary, sound(1001, 8000, 8), "audio/wav"))
    assert (e.value.status, e.value.code) == (413, "audio-too-long") and "8000 samples" in e.value.message


def test_resampling_never_makes_more_than_the_cap(monkeypatch):
    """NM2: with a target rate, the frames read are capped so the resampled audio is within MAX_AUDIO_VALUES too (a
    1 Hz file on a route with no max_audio_seconds would otherwise grow 16,000 times): the cap taken, cap+1
    refused. The cap is lowered so the files stay small."""
    from gpubox.serve_runtime import media

    open_route = RouteSpec("/score", "raw", "raw", ("*",))
    monkeypatch.setattr(media, "MAX_AUDIO_VALUES", 4 * 16_000)
    samples, sr = audio_of(Call(open_route, sound(4, 1), "audio/wav"), target_sr=16_000)
    assert (len(samples), sr) == (4 * 16_000, 16_000)
    with pytest.raises(ContractError) as e:
        audio_of(Call(open_route, sound(5, 1), "audio/wav"), target_sr=16_000)
    assert (e.value.status, e.value.code) == (413, "audio-too-long") and "at 16000 Hz" in e.value.message
    assert len(audio_of(Call(open_route, sound(5, 1), "audio/wav"))[0]) == 5  # without a target, 5 values fit


def test_audio_of_a_format_no_route_takes_is_refused_before_libsndfile_reads_it():
    """M3 and NN6: the bytes' own magic is checked before libsndfile opens them (RIFF/WAVE, RF64, fLaC, OggS, ID3 or
    an MPEG frame), so its other parsers never read a caller's bytes; what it opens is checked again by name."""
    for fmt in ("AIFF", "CAF", "W64", "AU"):
        with pytest.raises(ContractError) as e:
            audio_of(Call(ASR.primary, sound(800, 8000, fmt=fmt), "audio/wav"))
        assert e.value.code == "bad-media" and "WAV, FLAC, OGG or MP3" in e.value.message, fmt
    with pytest.raises(ContractError) as e:  # RIFF, but not WAVE
        audio_of(Call(ASR.primary, b"RIFF\x24\x00\x00\x00AVI LIST", "audio/wav"))
    assert "WAV, FLAC, OGG or MP3" in e.value.message
    with pytest.raises(ContractError) as e:  # WAVE's magic, then no WAVE: libsndfile's own refusal
        audio_of(Call(ASR.primary, b"RIFF\x24\x00\x00\x00WAVEjunkjunkjunk", "audio/wav"))
    assert (e.value.code, e.value.message) == ("bad-media", "the audio can't be decoded (LibsndfileError)")
    for fmt in ("WAV", "WAVEX", "RF64", "FLAC", "OGG", "MP3"):
        assert audio_of(Call(ASR.primary, sound(800, 8000, fmt=fmt), "audio/wav"))[1] == 8000, fmt


def tone(freq: float, sr: int, seconds: float = 0.25):
    return np.sin(2 * np.pi * freq * np.arange(int(sr * seconds)) / sr).astype("float32")


def level_db(samples) -> float:
    """A signal's level against a full-scale sine's, over its middle (a filter's edges left out)."""
    middle = samples[len(samples) // 8 : -len(samples) // 8]
    return float(20 * np.log10(np.sqrt(np.mean(middle**2)) / np.sqrt(0.5) + 1e-12))


def test_resampling_keeps_the_band_and_drops_what_would_fold_into_it():
    """Ruling I7: a tone between the target's Nyquist (8 kHz at 16 kHz) and the source's is filtered out, not folded
    into the band a 16 kHz model reads (linear interpolation kept it at -2 to -4 dB); a tone in the band stays."""
    for sr in (48_000, 44_100):
        for freq in (10_000, 12_000, 15_000):
            src = tone(freq, sr)
            out = resample(src, sr, 16_000)
            assert out.dtype == np.float32 and len(out) == round(len(src) * 16_000 / sr)
            assert level_db(out) < -40, (sr, freq, level_db(out))
        assert level_db(resample(tone(1_000, sr), sr, 16_000)) > -1
    assert len(resample(tone(1_000, 8_000), 8_000, 16_000)) == 4_000  # up as well as down


def test_multipart_parts_by_name():
    boundary = "gpuboxBOUNDARY"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\ndep\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + wav(0.5)
        + f"\r\n--{boundary}--\r\n".encode()
    )
    parts = parse(body, f"multipart/form-data; boundary={boundary}")
    assert parts["model"].data == b"dep" and parts["file"].filename == "a.wav"
    assert parts["file"].data == wav(0.5)  # byte for byte
    transcription = ASR.route("/v1/audio/transcriptions")
    assert transcription is not None
    assert audio_of(Call(transcription, body, "multipart/form-data", form=parts))[1] == 8000
    with pytest.raises(ContractError) as e:
        parse(b"garbage", "multipart/form-data; boundary=x")
    assert e.value.code == "bad-multipart"
    too_many = (
        "".join(f'--b\r\nContent-Disposition: form-data; name="f{i}"\r\n\r\nx\r\n' for i in range(17)) + "--b--\r\n"
    )
    with pytest.raises(ContractError) as e:
        parse(too_many.encode(), "multipart/form-data; boundary=b")
    assert (e.value.status, e.value.code) == (413, "too-many-parts")
    with pytest.raises(ContractError) as e:  # RFC 2046's delimiters end lines with CRLF: bare LFs open no part
        parse(too_many.replace("\r\n", "\n").encode(), "multipart/form-data; boundary=b")
    assert e.value.code == "bad-multipart" and "CRLF" in e.value.message  # NN5: the refusal says so


def test_a_content_type_the_header_parser_cant_read_is_the_forms_fault():
    """NM1: a Content-Type parameter the standard library can't decode is a 400 bad-multipart, never a 500."""
    body = form(("a", b"v"))
    for ctype in ("multipart/form-data; boundary=b; a*=utf-16''%00", "multipart/form-data; boundary*=utf-16''%00"):
        with pytest.raises(ContractError) as e:
            parse(body, ctype)
        assert (e.value.status, e.value.code) == (400, "bad-multipart"), ctype


def nested(depth: int) -> bytes:
    """A form whose `file` part is a multipart/mixed holding another, `depth` levels down (a few bytes per level)."""
    inner = b"x"
    for level in range(depth, 0, -1):
        head = f"--l{level}\r\nContent-Type: multipart/mixed; boundary=l{level + 1}\r\n\r\n".encode()
        inner = head + inner + f"\r\n--l{level}--".encode()
    outer = b'--b\r\nContent-Disposition: form-data; name="file"\r\nContent-Type: multipart/mixed; boundary=l1\r\n\r\n'
    return outer + inner + b"\r\n--b--\r\n"


def test_a_form_parts_header_block_is_held_to_head_max_exactly():
    """Final review T-4: a part's header block of exactly HEAD_MAX bytes is read; one byte more is a 400."""
    from gpubox.serve_runtime.multipart import HEAD_MAX

    lead, tail = b'Content-Disposition: form-data; name="a"; x="', b'"'

    def body(n: int) -> bytes:
        return b"--b\r\n" + lead + b"y" * (n - len(lead) - len(tail)) + tail + b"\r\n\r\nv\r\n--b--\r\n"

    assert parse(body(HEAD_MAX), "multipart/form-data; boundary=b")["a"].data == b"v"
    with pytest.raises(ContractError) as e:
        parse(body(HEAD_MAX + 1), "multipart/form-data; boundary=b")
    assert e.value.code == "bad-multipart" and str(HEAD_MAX) in e.value.message


def test_a_form_part_that_holds_parts_is_refused_however_deep():
    """Ruling I6: each part's header block is read alone and its bytes kept as they are, never parsed again, so a
    part of type multipart/* or message/* (parts inside a part, uncounted by the top-level cap) is a 400, and nesting
    past the interpreter's recursion limit is still that 400, never a 500."""
    message = b'--b\r\nContent-Disposition: form-data; name="m"\r\nContent-Type: message/rfc822\r\n\r\nx\r\n--b--\r\n'
    for body in (nested(1), nested(1100), message):
        with pytest.raises(ContractError) as e:
            parse(body, "multipart/form-data; boundary=b")
        assert (e.value.status, e.value.code) == (400, "bad-multipart")
    head = b'--b\r\nContent-Disposition: form-data; name="a"; x="' + b"y" * 9000 + b'"\r\n\r\nv\r\n--b--\r\n'
    with pytest.raises(ContractError) as e:  # a header block past HEAD_MAX
        parse(head, "multipart/form-data; boundary=b")
    assert e.value.code == "bad-multipart"
    with pytest.raises(ContractError) as e:  # a boundary longer than RFC 2046's 70 characters
        parse(form(("a", b"v"), boundary="z" * 71), "multipart/form-data; boundary=" + "z" * 71)
    assert e.value.code == "bad-multipart"
    preamble = b"ignored\r\n" + form(("a", b"v"), boundary="b") + b"epilogue"
    assert parse(preamble, "multipart/form-data; boundary=b")["a"].data == b"v"  # RFC 2046's preamble and epilogue
    assert parse(b"--b\r\n\r\nx\r\n--b--\r\n", "multipart/form-data; boundary=b") == {}  # no headers, so no name
    for body in (
        b"--b--\r\n",  # closed before a part opened
        b'--b\r\nContent-Disposition: form-data; name="a"\r\n--b--\r\n',  # headers with no blank line after them
        b"--b\r\nContent-Disposition: form-data; name=\"a\"; filename*=utf-16''%00\r\n\r\nv\r\n--b--\r\n",  # unreadable
    ):
        with pytest.raises(ContractError) as e:
            parse(body, "multipart/form-data; boundary=b")
        assert (e.value.status, e.value.code) == (400, "bad-multipart"), body


def test_a_deeply_nested_form_is_a_400_through_the_runtime(tmp_path):
    from gpubox.serve_runtime.ingress import Runtime
    from tests.unit.test_serve_runtime import app_dir, client

    rt = Runtime.from_app(app_dir(tmp_path, "automatic-speech-recognition"), load=lambda _weights: None)
    try:
        r = client(rt).post(
            "/v1/audio/transcriptions",
            content=nested(1100),
            headers={"content-type": "multipart/form-data; boundary=b"},
        )
        assert (r.status_code, r.json()["error"]["code"]) == (400, "bad-multipart")
        rt.check_health()
    finally:
        rt.close()


def test_a_form_is_refused_unless_it_is_whole_and_within_the_part_cap():
    fields = [(f"f{i}", b"x") for i in range(MAX_PARTS)]
    assert len(parse(form(*fields), "multipart/form-data; boundary=b")) == MAX_PARTS  # the cap itself is taken
    for body, ctype in (
        (form(("a", b"v")), "multipart/form-data"),  # no boundary named
        (form(("a", b"v"))[: -len(b"--b--\r\n")], "multipart/form-data; boundary=b"),  # never closed
    ):
        with pytest.raises(ContractError) as e:
            parse(body, ctype)
        assert (e.value.status, e.value.code) == (400, "bad-multipart")
    unnamed = b"--b\r\nContent-Type: text/plain\r\n\r\nx\r\n" + form(("a", b"v"))
    assert list(parse(unnamed, 'multipart/form-data; boundary="b"')) == ["a"]  # a part with no name is no field


def test_json_bodies_with_media_routes_refuse_urls_in_the_runtime(tmp_path):
    from gpubox.serve_runtime.ingress import Runtime
    from tests.unit.test_serve_runtime import app_dir, client

    rt = Runtime.from_app(
        app_dir(tmp_path, "zero-shot-image-classification"),
        load=lambda _weights: None,
        predict=lambda _model, _call: [{"label": "a", "score": 1.0}],
    )
    try:
        r = client(rt).post(
            "/predict",
            content=json.dumps({"inputs": "https://x.example/cat.png", "parameters": {"candidate_labels": ["a"]}}),
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 400 and r.json()["error_type"] == "remote-url"
    finally:
        rt.close()  # N4: no model thread outlives its test
