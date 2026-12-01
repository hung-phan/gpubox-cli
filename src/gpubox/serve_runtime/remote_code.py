"""auto_map code in another Hub repo (spec E2): a reference `org/repo--module.Class`, which would be fetched
from the Hub at load. With trust_remote_code = true, plan stages each such repo's .py files and the deployment names
their folders in GPUBOX_CODE_OF (repo -> folder); local_weights builds a writable folder where that code is local, so
the load stays offline (HF_HUB_OFFLINE)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

ENV = "GPUBOX_CODE_OF"
JSON_MAX = 8 << 20  # a top-level JSON past this (a tokenizer.json) holds no auto_map: it stays linked, unread


def refs(doc) -> list[str]:
    """Every class reference a parsed config's auto_map names: a value, or each string of a list (AutoTokenizer's
    slow and fast pair)."""
    m = doc.get("auto_map") if isinstance(doc, dict) else None
    if not isinstance(m, dict):
        return []
    return [r for v in m.values() for r in (v if isinstance(v, list) else [v]) if isinstance(r, str)]


def local_weights(weights: str) -> str:
    """`weights` as load() should read it. Unchanged unless GPUBOX_TRUST_REMOTE_CODE is 1, GPUBOX_CODE_OF names a
    staged code repo and a top-level JSON of `weights` has an auto_map entry naming another repo; then a new folder
    beside HF_MODULES_CACHE (the read-only model dir can't change): the code repos those entries name copied in
    first, every entry of `weights` linked, and those JSONs written with each `org/repo--module.Class` as
    `module.Class`. A name both give is refused (plan refuses it first), so nothing is written through a link."""
    code = json.loads(os.environ.get(ENV) or "{}")
    if not (code and weights and os.environ.get("GPUBOX_TRUST_REMOTE_CODE") == "1"):
        return weights
    src, docs = Path(weights), {}
    for p in sorted(src.glob("*.json")):
        if p.is_file() and p.stat().st_size <= JSON_MAX:
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if any("--" in r for r in refs(doc)):
                docs[p.name] = doc
    if not docs:
        return weights
    modules = os.environ.get("HF_MODULES_CACHE")  # set with the opt-in: its parent is writable
    out = Path(tempfile.mkdtemp(prefix="gpubox-code-", dir=Path(modules).parent if modules else None))
    for repo in sorted({r.split("--", 1)[0] for d in docs.values() for r in refs(d) if "--" in r}):
        root = Path(code[repo])
        for f in sorted(root.rglob("*.py")):
            rel = f.relative_to(root)
            if rel.parts[0].startswith("."):  # hf download's own .cache/ beside the files
                continue
            if os.path.lexists(out / rel):
                raise RuntimeError(f"{repo} and another code repo both have {rel}")
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out / rel)
    for child in sorted(src.iterdir()):
        if os.path.lexists(out / child.name):
            raise RuntimeError(f"the weights and a code repo both have {child.name}")
        if child.name not in docs:
            (out / child.name).symlink_to(child)
            continue
        doc = docs[child.name]
        doc["auto_map"] = {
            k: [r.split("--", 1)[-1] if isinstance(r, str) else r for r in v]
            if isinstance(v, list)
            else v.split("--", 1)[-1]
            if isinstance(v, str)
            else v
            for k, v in doc["auto_map"].items()
        }
        (out / child.name).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return str(out)
