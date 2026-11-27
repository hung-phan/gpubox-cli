"""Which engine pins in src/gpubox/engines.lock.json's `sagemaker` would change, and the bump that changes them (M2's DLC
bump script, docs/specs/2026-10-11-gpubox-design.md): for each entry, the digest its tag names now, the newest tag of the
same series, whether that digest is in every region of the lock's `regions`, and its AMI. $0 and read-only on AWS:
anonymous public-ECR reads where the entry has a public mirror (its `public_mirror`, or MIRRORS), otherwise
ecr:DescribeImages on the AWS registry in its uri, with the identity-pinned session (tests.spike.sm:
GPUBOX_AWS_RO_PROFILE from .env, through tests.harness.testenv's AWS config files). That profile can assume an admin role, so it
is not read-only by itself: this script only ever calls sts:GetCallerIdentity (the pin) and ecr:DescribeImages.

  uv run --group dev --group spike python scripts/bump_engines.py check [--json]
  uv run --group dev --group spike python scripts/bump_engines.py propose <entry>... [--write]

`check`: one line per entry: unchanged, tag rebuilt (the same tag, a new digest) or newer tag available (its tag, digest
and AMI); "missing in <region>" when a region's registry lacks the digest; "AMI check needed" when the proposed image's
CUDA major (its tag's `cu129`, else its config's CUDA_VERSION) has no row in AMIS, instead of a guessed AMI. Exits 1 when
any entry would change, is missing in a region or couldn't be read. --json prints the same as one JSON document.

`propose`: the new lock entry for each changed entry (Ray's freeze, python, platform and thirdparty from spike A's probe
of the public image, run locally under `docker run --network none`; the image is removed after if this run pulled it),
printed as unified diffs; for a NEW key not in the lock yet (ray-llm), its first entry at its series' newest tag, printed
to add by hand. It refuses an entry that is unresolved, missing in a region, without an AMI, or a TEI version
move. --write writes the lock and freezes to the working tree (never git), then prints the files that still name the old
pins, the T2s the change needs (tests.harness.t2_select), for vllm, vllm-cpu and sglang the probe_engines.py run, and for an
entry with a `cc` whose tag or version moves, a reminder to re-read the image's CUDA arch list. A bump lands only after
the T2 template tests (docs/verification.md) pass for its digest; an sglang bump also after the container tests of gpubox's
SGLang plugin hand-over (tests/integration/containers/test_t1_sglang.py) pass on the new image.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from botocore.exceptions import ClientError

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / "src/gpubox/engines.lock.json"
PUBLIC = "https://public.ecr.aws"
MEDIA = (
    "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json"
)
# Public mirrors the lock doesn't record (2026-10-21: the same digests as the AWS registry; huggingface-vllm, tei and
# tei-cpu have none there)
MIRRORS = {"ray": "deep-learning-containers/ray"}
# The framework label (probe_engines.label_version) that holds each mirrored repository's engine version
LABELS = {"ray": "ray", "vllm": "vllm-server", "vllm-arm64": "vllm-server", "sglang": "sglang"}
# Lock keys propose can pin for the first time (M4b ruling 35): the series' tag prefix in a mirrored repository, the
# label that holds the engine version, and the entry's fixed fields. Its registry is the lock's ray-cuda one (the same
# `ray` repository); the newest tag of the prefix's series is pinned.
NEW = {
    "ray-llm": {
        "repo": "ray",
        "series": "serve-llm-cuda-v1.0.0",
        "label": "framework_version",
        "entry": {
            "family": "ray-llm",
            "accelerator": "gpu",
            "ami": None,
            "python": "3.13",
            "public_mirror": "public.ecr.aws/deep-learning-containers/ray",
        },
    },
}
# The AMI for a CUDA major (spec 4: the AMI follows the CUDA major): SageMaker's ProductionVariant.InferenceAmiVersion
# (also botocore's model) and https://docs.aws.amazon.com/sagemaker/latest/dg/container-nvidia-compliance.html list
# gpu-3-1 at driver 550 / CUDA 12.4 and gpu-4-1 at 580 / CUDA 13.0
AMIS = {"12": "al2-ami-sagemaker-inference-gpu-3-1", "13": "al2023-ami-sagemaker-inference-gpu-4-1"}
# Records of what was true then, not pins: `--write` doesn't list them as still naming the old image
RECORDS = ("docs/spikes", "docs/plans", "docs/research", "docs/progress.md", "tests/spike")
NUM = re.compile(r"\d+(?:\.\d+)*")
LAST = "A bump lands after the T2 template tests (docs/verification.md) pass for its digest; nothing was written."


def series(tag: str) -> tuple[str, tuple[tuple[int, ...], ...]]:
    """`tag`'s shape and version (pure). The shape is the tag with each number run replaced by `#<parts>`
    (`2.0.1-tei1.9.4-cpu-py310-ubuntu24.04` -> `#3-tei#3-cpu-py#1-ubuntu#2`), so `-soci` and dated variants, and a `v1.5`
    beside `v1.5.0`, are other series. The version is the runs as ints, compared left to right."""
    shape = NUM.sub(lambda m: f"#{m.group().count('.') + 1}", tag)
    return shape, tuple(tuple(int(x) for x in m.group().split(".")) for m in NUM.finditer(tag))


def newest(tag: str, tags) -> str:
    """The highest tag of `tag`'s series among `tags`, or `tag` itself (pure)."""
    shape = series(tag)[0]
    return max([tag, *(t for t in tags if series(t)[0] == shape)], key=lambda t: series(t)[1])


def cuda_major(tag: str, env: dict) -> str | None:
    """An image's CUDA major (pure): its tag's `cu129` (12), else its config's CUDA_VERSION (`13.0.2`: 13)."""
    m = re.search(r"-cu(\d+)\d(?:-|$)", tag)
    return m.group(1) if m else env.get("CUDA_VERSION", "").split(".")[0] or None


def ami_for(pinned_ami: str | None, old_major: str | None, new_major: str | None) -> str | None:
    """The proposed image's AMI (pure): None for a CPU entry, the pinned AMI while the CUDA major holds (tei-cuda is
    cu129 on gpu-4-1 on purpose), else AMIS' row for the new major, None when there is none."""
    if pinned_ami is None:
        return None
    return pinned_ami if old_major is not None and old_major == new_major else AMIS.get(new_major or "")


def verdict(pinned: str, tag: str, now: str, top: str, top_digest: str, ami: str | None, cuda: tuple) -> dict:
    """What a bump would change for one entry (pure): `pinned` is the lock's digest, `now` the one `tag` names today,
    `top` the series' newest tag, `ami` the pinned AMI (None for a CPU entry) and `cuda` the (pinned, proposed) CUDA
    majors."""
    if top == tag and now == pinned:
        return {"verdict": "unchanged", "tag": tag, "digest": pinned}
    out = {"verdict": "newer tag available" if top != tag else "tag rebuilt", "tag": top, "digest": top_digest}
    if top != tag and now != pinned:
        out["rebuilt"] = now  # the pinned tag moved too: a bump may take either
    out["ami"] = ami_for(ami, *cuda)
    if ami and not out["ami"]:
        out["ami_check"] = f"AMI check needed (CUDA {cuda[0]} -> {cuda[1]})"
    return out


def missing(v: dict) -> list[str]:
    return [f"missing in {r} ({code})" for r, code in v.get("regions", {}).items() if code != "present"]


def version_from_tag(old_tag: str, old_version: str, new_tag: str) -> str:
    """The engine version in `new_tag` (pure): its number run at the index where `old_tag` holds `old_version` (TEI's
    2nd, HF vLLM's 1st)."""
    return NUM.findall(new_tag)[NUM.findall(old_tag).index(old_version)]


def thirdparty(names) -> list[str]:
    """`name==version` of each `*.dist-info` directory name, sorted (pure): names lowercased, `_` turned into `-`."""
    pairs = (d.removesuffix(".dist-info").rsplit("-", 1) for d in names)
    return sorted(f"{n.lower().replace('_', '-')}=={v}" for n, v in pairs)


def freeze_text(key: str, digest: str, freeze: list[str], day: str) -> str:
    """A Ray entry's freeze file (pure): two header lines, the first naming the image's digest, then the freeze sorted
    without regard to case, as the pinned files are."""
    head = (
        f"# pip freeze of the pinned {key} image {digest} (scripts/bump_engines.py propose, {day})\n"
        "# gpubox vendors against these as constraints: never ship a package the image already has\n"
    )
    return head + "".join(f"{line}\n" for line in sorted(freeze, key=str.lower))


def cc_reminder(name: str, e: dict, tag: str, version: str) -> str:
    """What `--write` prints for a GPU entry whose tag or engine version moves (pure): its `cc` (the compute
    capabilities the image runs) came from that image's CUDA arch list, which propose doesn't read, and a new tag may
    move the CUDA with the same engine version (CUDA 13 dropped Volta); "" otherwise (none, or a rebuilt tag)."""
    if "cc" not in e or (tag, version) == (e["tag"], e["version"]):
        return ""
    return (
        f"{name}: {e['tag']} -> {tag} ({e['family']} {e['version']} -> {version}): re-read the new image's CUDA "
        "arch list and set its cc in the lock to match (docs/research/2026-10-22-instance-types.md section 4)"
    )


def lock_edit(text: str, key: str, new: dict, as_of: str) -> str:
    """The lock `text` with entry `key` set to `new` and `as_of` set, its hand layout kept (pure): inside the entry's
    `"<key>": {...}` span, each changed field's `"<field>": <old json>` becomes the new value's."""
    old = json.loads(text)
    start = text.index(f'"{key}": {{', text.index('"sagemaker"'))
    end = text.index("}", start)  # an entry holds no nested object
    span = text[start:end]
    for field, value in new.items():
        if value != old["sagemaker"][key][field]:
            was = f'"{field}": {json.dumps(old["sagemaker"][key][field])}'
            if span.count(was) != 1:
                raise ValueError(f"lock_edit: {key}'s {was} isn't in its span once")
            span = span.replace(was, f'"{field}": {json.dumps(value)}')
    out = text[:start] + span + text[end:]
    out = out.replace(f'"as_of": {json.dumps(old["as_of"])}', f'"as_of": {json.dumps(as_of)}', 1)
    got = json.loads(out)
    rest = {**got, "as_of": old["as_of"], "sagemaker": {**got["sagemaker"], key: old["sagemaker"][key]}}
    if got["sagemaker"][key] != new or got["as_of"] != as_of or rest != old:
        raise ValueError(f"lock_edit: the edit of {key} changed more than its entry and as_of")
    return out


def _get(url: str, headers: dict) -> tuple[bytes, dict]:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:  # noqa: S310  fixed https URLs
        return r.read(), dict(r.headers)


def _code(ex: ClientError) -> str:
    return ex.response.get("Error", {}).get("Code", "ClientError")  # the code only: the message names the caller's ARN


def public_tags(repo: str) -> tuple[dict, list[str]]:
    """An anonymous pull token's headers for a public-ECR repository, and every tag in it (the Link header pages)."""
    token = json.loads(_get(f"{PUBLIC}/token/?scope=repository:{repo}:pull", {})[0])["token"]
    auth = {"Authorization": f"Bearer {token}", "Accept": MEDIA}
    tags, url = [], f"{PUBLIC}/v2/{repo}/tags/list?n=1000"
    while url:
        body, headers = _get(url, auth)
        tags += json.loads(body).get("tags") or []
        link = re.match(r"<([^>]+)>", headers.get("Link", ""))
        url = PUBLIC + link.group(1) if link else ""
    return auth, tags


def public_image(repo: str, auth: dict, ref: str) -> tuple[str, dict]:
    """The digest a tag or digest names in a public-ECR repository (its manifest's sha256), and its config's env."""
    raw = _get(f"{PUBLIC}/v2/{repo}/manifests/{ref}", auth)[0]
    config = json.loads(_get(f"{PUBLIC}/v2/{repo}/blobs/{json.loads(raw)['config']['digest']}", auth)[0])
    return "sha256:" + hashlib.sha256(raw).hexdigest(), dict(e.split("=", 1) for e in config["config"].get("Env") or [])


def check_entry(e: dict, session, regions: dict) -> dict:
    host, path = e["uri"].split("/", 1)  # <registry>.dkr.ecr.<region>.amazonaws.com/<repository>@<digest>
    repo, pinned = path.split("@")
    account = host.split(".")[0]
    mirror = e.get("public_mirror", "").removeprefix("public.ecr.aws/") or MIRRORS.get(repo)
    if mirror:
        auth, tags = public_tags(mirror)
        top = newest(e["tag"], tags)
        now, env_now = public_image(mirror, auth, e["tag"])
        top_digest, env_top = (now, env_now) if top == e["tag"] else public_image(mirror, auth, top)
        env_pinned = public_image(mirror, auth, pinned)[1] if e["ami"] else {}
    else:
        pages = session.client("ecr", region_name=host.split(".")[3]).get_paginator("describe_images")
        digests = {
            t: d["imageDigest"]
            for page in pages.paginate(registryId=account, repositoryName=repo)
            for d in page["imageDetails"]
            for t in d.get("imageTags") or []
        }
        top, now = newest(e["tag"], digests), digests[e["tag"]]
        top_digest, env_pinned, env_top = digests[top], {}, {}
    v = verdict(
        pinned, e["tag"], now, top, top_digest, e["ami"], (cuda_major(e["tag"], env_pinned), cuda_major(top, env_top))
    )
    v["regions"] = {}
    for region, accounts in regions.items():  # the same repository and digest from each region's registry
        try:
            found = session.client("ecr", region_name=region).describe_images(
                registryId=accounts.get(account, account), repositoryName=repo, imageIds=[{"imageDigest": v["digest"]}]
            )["imageDetails"]
            v["regions"][region] = "present" if found else "absent"
        except ClientError as ex:
            v["regions"][region] = _code(ex)
    return {**v, "source": f"public.ecr.aws/{mirror}" if mirror else "ecr"}


def checked(e: dict, session, regions: dict) -> dict:
    try:
        return check_entry(e, session, regions)
    except ClientError as ex:
        return {"verdict": "unresolved", "why": _code(ex)}
    except (OSError, LookupError) as ex:  # an HTTP error, a missing tag: the other entries are still checked
        return {"verdict": "unresolved", "why": f"{type(ex).__name__}: {ex}"}


def ray_probe(digest: str) -> dict:
    """Spike A's probe (tests/spike/ds/image_probe.py) in the public Ray image, as test_a_ray_images.probe runs it
    (`--network none`): pulled if absent, and removed after if this run pulled it."""
    from tests.spike.ds import ds
    from tests.spike.ds.test_a_ray_images import probe

    ref = f"{ds.PUBLIC_RAY}@{digest}"
    pulled = not ds.image_present(ref)
    try:
        if pulled:
            ds.docker("pull", ref, timeout=3600)
        return probe(ref)
    finally:
        if pulled:
            ds.docker("image", "rm", ref, check=False)


def diff(rel: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{rel}", f"b/{rel}"))


def first_entry(name: str, lock: dict) -> dict:
    """NEW key `name`'s lock entry at its series' newest tag on the public mirror (anonymous reads): the digest that
    tag names, in the lock's ray-cuda registry, and the version its label holds."""
    import probe_engines as pe

    spec = NEW[name]
    mirror = MIRRORS[spec["repo"]]
    auth, tags = public_tags(mirror)
    top = newest(spec["series"], tags)
    if top == spec["series"] and spec["series"] not in tags:
        raise LookupError(f"no {series(spec['series'])[0]} tag in public.ecr.aws/{mirror}")
    digest = public_image(mirror, auth, top)[0]
    base = lock["sagemaker"]["ray-cuda"]["uri"].split("/", 1)[0]
    version = pe.public_config(mirror, digest)["labels"][spec["label"]]
    return {"uri": f"{base}/{spec['repo']}@{digest}", "tag": top, "version": version, **spec["entry"]}


def propose_new(name: str, lock: dict, session) -> bool:
    """NEW key `name`: its first entry, refused unless every lock region's registry holds its digest; printed for the
    lock by hand (`--write` edits existing entries only). True when refused."""
    try:
        e = first_entry(name, lock)
    except (OSError, LookupError) as ex:
        print(f"{name}: refused: {type(ex).__name__}: {ex}")
        return True
    v = checked(e, session, {r: lock["regions"][r] for r in lock["checked"]})
    if why := v.get("why") or "; ".join(missing(v)):
        print(f"{name}: refused: {e['tag']} {e['uri'].split('@')[1]}: {why}")
        return True
    print(f"{name}: new entry {e['tag']}, in every region; add it to the lock's sagemaker:")
    print(json.dumps({name: e}, indent=1))
    return False


def propose(lock_text: str, names: list[str], write: bool, session) -> int:
    import probe_engines as pe  # scripts/ is sys.path[0] when this runs as a script

    lock, day = json.loads(lock_text), time.strftime("%Y-%m-%d", time.gmtime())
    text, freezes, bumped, refused, reminders = lock_text, {}, {}, 0, []
    for name in names:
        if name not in lock["sagemaker"]:  # a NEW key (main lets no other through)
            refused += propose_new(name, lock, session)
            continue
        e = lock["sagemaker"][name]
        v = checked(e, session, {r: lock["regions"][r] for r in lock["checked"]})
        if v["verdict"] == "unchanged":
            print(f"{name}: unchanged, skipped")
            continue
        why, version = v.get("why") or "; ".join(missing(v)) or v.get("ami_check"), None
        if not why:
            mirror, repo = v["source"].removeprefix("public.ecr.aws/"), e["uri"].split("/", 1)[1].split("@")[0]
            labels = pe.public_config(mirror, v["digest"])["labels"] if mirror != "ecr" else {}
            version = (
                labels[NEW[name]["label"]]
                if name in NEW
                else pe.label_version(labels, LABELS[repo])
                if mirror != "ecr"
                else version_from_tag(e["tag"], e["version"], v["tag"])
            )
            if e["family"] == "tei" and f"v{version}" != pe.TEI_TAG:
                why = f"TEI {e['version']} -> {version}: move TEI_TAG and TEI_COMMIT in scripts/probe_engines.py by hand first"
        if why:
            print(f"{name}: refused: {why}")
            refused += 1
            continue
        new = {
            **e,
            "uri": f"{e['uri'].split('@')[0]}@{v['digest']}",
            "tag": v["tag"],
            "version": version,
            "ami": v["ami"],
        }
        if e["family"] == "ray":
            p = ray_probe(v["digest"])
            if f"ray=={version}" not in p["freeze"]:
                raise SystemExit(f"{name}: the image's freeze has no ray=={version}, its label's version")
            new |= {
                "python": ".".join(p["python"].split(".")[:2]),
                "platform": f"x86_64-{p['manylinux_max'].removesuffix('_x86_64')}",
                "thirdparty": thirdparty(p["thirdparty"]),
            }
            freezes[e["freeze"]] = freeze_text(name, v["digest"], p["freeze"], day)
        print(
            f"{name}: {e['tag']} -> {v['tag']}; {e['family']} {e['version']} -> {version}; AMI {e['ami']} -> {v['ami']}"
        )
        text, bumped[name] = lock_edit(text, name, new, day), (e, v["tag"])  # `new` keeps the entry's cc
        reminders.append(cc_reminder(name, e, v["tag"], version))
    print(diff("src/gpubox/engines.lock.json", lock_text, text), end="")
    for rel, new_text in freezes.items():
        print(diff(f"src/gpubox/{rel}", (REPO / "src/gpubox" / rel).read_text(encoding="utf-8"), new_text), end="")
    if not (write and bumped):
        print(LAST)
        return 1 if refused else 0
    LOCK.write_text(text, encoding="utf-8")
    for rel, new_text in freezes.items():
        (REPO / "src/gpubox" / rel).write_text(new_text, encoding="utf-8")
    # each bumped entry's old digest, and its old tag where the tag moved
    old = [r for e, tag in bumped.values() for r in (e["uri"].split("@sha256:")[1], e["tag"]) if r != tag]
    grep = [
        "git",
        "grep",
        "-l",
        "-F",
        *(a for r in old for a in ("-e", r)),
        "--",
        ".",
        *(f":(exclude){r}" for r in RECORDS),
    ]
    stale = subprocess.run(grep, cwd=REPO, capture_output=True, text=True, check=False).stdout.split()
    print(
        "Written to the working tree (not git). Files that still name the old digest or tag:",
        *stale or ["none"],
        sep="\n  ",
    )
    from tests.harness import t2_select

    print("The T2s this change needs (tests.harness.t2_select --base HEAD):", flush=True)
    t2_select.main(["--base", "HEAD"])
    print(
        "CPU entries: run with `-m 'aws and not aws_gpu'`. A GPU entry also needs the aws_gpu tests on its image, and "
        "the human decides that run."
    )
    for key in sorted(bumped.keys() & {"vllm", "vllm-cpu", "sglang", "ray-llm"}):
        print(
            f"{key}: src/gpubox/engines/{key}.json comes from the pinned image: run "
            "`uv run --group dev --group spike --group models python scripts/probe_engines.py write`"
        )
    if "sglang" in bumped:
        print("sglang: run tests/integration/containers/test_t1_sglang.py (the plugin hand-over) on the new image")
    for line in filter(None, reminders):
        print(line)
    return 1 if refused else 0


def main(argv: list[str]) -> int:
    lock_text = LOCK.read_text(encoding="utf-8")
    lock = json.loads(lock_text)
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    names = [a for a in args if a != "--write"]
    if not (
        (cmd == "check" and args in ([], ["--json"]))
        or (cmd == "propose" and bool(names) and set(names) <= lock["sagemaker"].keys() | NEW.keys())
    ):
        print(__doc__, file=sys.stderr)  # before the session: no AWS call, no .env
        return 2
    sys.path.insert(0, str(REPO))  # tests.spike.sm and tests.harness.testenv (a worktree searches up for .env)
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # GPUBOX_AWS_* before tests.spike.sm reads them
    from tests.spike import sm

    session = sm.session(read_only=True)
    if cmd == "propose":
        return propose(lock_text, names, "--write" in args, session)
    out = {
        name: checked(e, session, {r: lock["regions"][r] for r in lock["checked"]})
        for name, e in lock["sagemaker"].items()
    }
    if args:
        print(json.dumps({"entries": out, "note": LAST}, indent=1))
    else:
        for name, v in out.items():
            extra = [f"the pinned tag was rebuilt too: {v['rebuilt']}"] if "rebuilt" in v else []
            extra += [f"AMI {v['ami']}"] if v.get("ami") else []
            extra += [v["ami_check"]] if "ami_check" in v else []
            print(
                "; ".join(
                    [
                        f"{name}: {v['verdict']}: {v.get('tag', v.get('why'))} {v.get('digest', '')}".rstrip(),
                        *extra,
                        *missing(v),
                    ]
                )
            )
        print(LAST)
    return 0 if all(v["verdict"] == "unchanged" and not missing(v) for v in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
