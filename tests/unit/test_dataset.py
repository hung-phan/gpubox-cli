import pytest

from gpubox.errors import GpuboxError
from gpubox.ship import dataset


def write(root, files: dict[str, bytes]):
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def test_the_digest_is_the_content(tmp_path):
    a = write(tmp_path / "a", {"train.jsonl": b'{"x": 1}\n', "test.jsonl": b'{"x": 2}\n'})
    b = write(tmp_path / "b", {"test.jsonl": b'{"x": 2}\n', "train.jsonl": b'{"x": 1}\n'})
    (da, _), (db, _) = dataset.scan(a, "test.jsonl"), dataset.scan(b, "test.jsonl")
    assert da.digest == db.digest and da.prefix == f"datasets/{da.digest}/" and da.size == 18
    (a / "train.jsonl").write_bytes(b'{"x": 3}\n')
    assert dataset.scan(a, "test.jsonl")[0].digest != da.digest


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ({"train.jsonl": b"x\n"}, "train-test-missing"),
        ({}, "train-data-empty"),
        ({"test.jsonl": b"x\n", "gpubox-manifest.json": b"{}"}, "dataset-reserved-name"),
    ],
)
def test_bad_data_dirs_are_refused(tmp_path, files, code):
    root = write(tmp_path / "data", files) if files else (tmp_path / "data")
    root.mkdir(exist_ok=True)
    with pytest.raises(GpuboxError) as e:
        dataset.scan(root, "test.jsonl")
    assert e.value.code == code


def test_overlap_finds_repeated_rows_and_copied_files(tmp_path):
    root = write(
        tmp_path / "data",
        {
            "test.jsonl": b'{"t": "a"}\n{"t": "b"}\n',
            "train.jsonl": b'{"t": "c"}\n{"t": "b"}\n',
            "img/test.png": b"\x89PNG1",
            "img/train.png": b"\x89PNG1",
        },
    )
    _, files = dataset.scan(root, "test.jsonl")
    assert dataset.overlap(files, "test.jsonl") == ["train.jsonl:2"]
    _, files = dataset.scan(root, "img/test.png")
    assert dataset.overlap(files, "img/test.png") == ["img/train.png"]


def test_overlap_ignores_line_endings_and_a_shared_header(tmp_path):
    root = write(tmp_path / "data", {"test.csv": b"text,label\nhello,1\n", "train.csv": b"text,label\nbye,0\n"})
    _, files = dataset.scan(root, "test.csv")
    assert dataset.overlap(files, "test.csv") == []
    write(root, {"train.csv": b"text,label\r\nhello,1  \r\n\r\n"})
    _, files = dataset.scan(root, "test.csv")
    assert dataset.overlap(files, "test.csv") == ["train.csv:2"]
    write(root, {"test.jsonl": b'{"t": "a"}\n', "train.jsonl": b'{"t": "a"}\n{"t": "z"}\n'})  # a JSON row: no header
    _, files = dataset.scan(root, "test.jsonl")
    assert "train.jsonl:1" in dataset.overlap(files, "test.jsonl")


def test_a_quoted_one_column_csv_header_is_a_header(tmp_path):
    """Final review 6: a QUOTE_ALL header is valid JSON (a string), yet only a JSON object or array is a row."""
    root = write(tmp_path / "data", {"test.csv": b'"text"\n"hello world"\n', "train.csv": b'"text"\n"bye"\n'})
    _, files = dataset.scan(root, "test.csv")
    assert dataset.overlap(files, "test.csv") == []
    write(root, {"test.jsonl": b"[1, 2]\n", "train.jsonl": b"[1, 2]\n[3]\n"})  # a JSON array row: no header
    _, files = dataset.scan(root, "test.jsonl")
    assert dataset.overlap(files, "test.jsonl") == ["train.jsonl:1"]


def test_binary_files_are_compared_whole_never_by_line(tmp_path):
    schema = b"\nPAR1 schema{text,label}\n"  # parquet files of one schema share footer bytes between newlines
    root = write(tmp_path / "data", {"test.parquet": b"\xff\xfe1" + schema, "train.parquet": b"\xff\xfe2" + schema})
    _, files = dataset.scan(root, "test.parquet")
    assert dataset.overlap(files, "test.parquet") == [] and not dataset.is_text(files[0].data)


def test_an_upload_with_no_aws_credentials_is_a_ship_error(tmp_path):
    """The offline suite has no credentials, so the first PUT fails in botocore itself (the real-S3 paths are T2's)."""
    import boto3

    root = write(tmp_path / "data", {"test.jsonl": b"x\n"})
    ds, files = dataset.scan(root, "test.jsonl")
    with pytest.raises(GpuboxError) as e:
        dataset.upload(boto3.client("s3", region_name="us-east-1"), "gpubox-test", ds, files)
    assert (e.value.cls, e.value.code) == ("ship", "no-credentials")
    assert e.value.cause.startswith("upload the training data: ")


def test_a_missing_data_folder_is_an_empty_one(tmp_path):
    with pytest.raises(GpuboxError) as e:
        dataset.scan(tmp_path / "data", "test.jsonl")
    assert e.value.code == "train-data-empty"


def test_a_link_in_the_data_folder_is_refused_and_nothing_else_is_wrong(tmp_path):
    root = write(tmp_path / "data", {"test.jsonl": b"x\n"})
    (root / "link.jsonl").symlink_to(tmp_path)  # safe_read follows no link
    with pytest.raises(GpuboxError) as e:
        dataset.scan(root, "test.jsonl")
    assert e.value.code == "bundle-symlink"


def test_past_the_file_cap_the_advice_is_about_data(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "MAX_FILES", 2)
    root = write(tmp_path / "data", {"test.jsonl": b"x\n", "a": b"1", "b": b"2"})
    with pytest.raises(GpuboxError) as e:
        dataset.scan(root, "test.jsonl")
    assert e.value.code == "train-data-too-large" and "app/" not in e.value.fix and "shard" in e.value.fix


def test_overlap_stops_at_the_shown_limit(tmp_path):
    rows = b"".join(b"r%d\n" % i for i in range(dataset.SHOWN * 3))
    root = write(tmp_path / "data", {"test.txt": rows, "train.txt": rows + b"extra\n"})
    _, files = dataset.scan(root, "test.txt")
    assert len(dataset.overlap(files, "test.txt")) == dataset.SHOWN


def test_is_text_reads_slices_without_splitting_a_character_or_missing_a_bad_byte():
    mib = 1 << 20
    assert dataset.is_text(b"a" * (mib - 2) + "\U0001f600".encode() * 3)  # a 4-byte character crosses the slice edge
    assert dataset.is_text("\U0001f600".encode())
    assert not dataset.is_text(b"a" * mib + b"\xff" + b"b")  # an invalid byte right at the boundary
    assert not dataset.is_text(b"a" * (mib - 1) + "\U0001f600".encode()[:2])  # cut off inside a character: final=True
