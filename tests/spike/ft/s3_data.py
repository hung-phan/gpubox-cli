"""S3's synthetic GLiNER2 dataset and the host-side split (what `gpubox train plan` would do before any upload).

ML review (options doc section 9, and the S3 review in the spike report):
- Every row has a `doc_id` (its template): rows from one template are near-duplicates by construction, so they must
  stay on one side of the split. Exact duplicates (normalized text hash) are dropped first; near-duplicates
  (MinHash over word 3-shingles, estimated Jaccard >= 0.8) are linked, and the split groups are the connected
  components of "same doc_id" and "near-duplicate" links. Groups, not rows, are shuffled into train/val/test.
- Slot values are drawn at random, so mention strings rarely repeat across splits; the overlap is reported.
- Negatives map every new type to [] (trained as "no mention"). Base types (person, company, location) appear in text
  and are labelled only in the test rows' `base_entities`: they're the base-types regression slice, never trained.
- Provenance is `synthetic`: S3 checks plumbing, not skill (finding 3).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import string
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

NEW_TYPES = ["ticket_id", "sku", "tracking_number"]
BASE_TYPES = ["person", "company", "location"]
DESCRIPTIONS = {
    "ticket_id": "a support ticket or incident identifier such as INC-482913",
    "sku": "a product stock keeping unit code such as SKU-4821-BLK",
    "tracking_number": "a parcel shipment tracking number from a carrier",
}
SEED = 20261012

# One template per doc_id. {t} ticket_id, {s} sku, {k} tracking_number; {p} person, {c} company, {l} location.
TEMPLATES = [
    "Customer {p} opened {t} about a damaged {s} delivered to {l}.",
    "Please escalate {t}; the replacement for {s} shipped under {k}.",
    "{p} from {c} says {k} has not moved since it left {l}.",
    "Refund approved for {s} on ticket {t}.",
    "Our warehouse in {l} restocked {s} this morning.",
    "Tracking {k} shows the parcel was delivered to the front desk at {c}.",
    "Can you merge {t} into the older case? Same customer, same item {s}.",
    "The {s} listed on the invoice from {c} does not match the box label.",
    "Ticket {t} was reopened after {p} replied with photos.",
    "Carrier scan for {k} failed twice at the {l} hub.",
    "I ordered {s} but received a different color; my reference is {t}.",
    "Swap {s} for the larger size and send it with a new label, not {k}.",
    "{c} reported that {k} was returned to sender.",
    "Closing {t}: the customer confirmed {s} works now.",
    "{p} needs an update on {t} before the end of the day.",
    "Inventory audit in {l} found 14 units of {s} unaccounted for.",
    "The label printer reused {k} by mistake, so two boxes share it.",
    "Move {t} to the billing queue; it concerns a duplicate charge for {s}.",
    "Delivery exception on {k}: the address in {l} could not be found.",
    "{p} at {c} asked whether {s} is back in stock.",
    "Priority bump on {t}, the order with {s} is for a hospital in {l}.",
    "Two parcels left {l} today: {k} and one without a scan yet.",
    "Please confirm the serial on the returned {s} before closing {t}.",
    "{c} wants a bulk quote for {s}.",
    "Status of {k}? {p} says the courier never showed up.",
    "Duplicate of {t}. See the thread with {p}.",
    "The {s} recall notice went out to every store in {l}.",
    "Proof of delivery for {k} is attached to {t}.",
    "We discontinued {s}; suggest the newer model to {p}.",
    "{p} called about {t} and asked for a callback after 3 pm.",
    "Customs held {k} for an extra day in {l}.",
    "Supplier {c} short-shipped {s} again this month.",
    "Reassign {t} to {p} while the owner is on leave.",
    "Pick list error: {s} was pulled instead of the requested item.",
    "The return label {k} expired before {p} dropped off the box.",
    "Weekly summary: {t} resolved, {s} restocked, nothing pending in {l}.",
    "Assembly instructions for {s} are missing a page, per {t}.",
    "{c} confirmed pickup; the waybill number is {k}.",
    "Customer in {l} wants to cancel {t} and keep the {s}.",
    "Lost in transit: {k}. Opened a claim with {c}.",
    "Price mismatch for {s} between the website and the store in {l}.",
    "{p} attached the invoice to {t} for the accounting team.",
    "Driver note on {k}: left at the side door.",
    "Bundle offer: buy {s} and get free shipping to {l}.",
    "Escalation from {p}: {t} has been open for nine days.",
    "Barcode on {s} scans as an older product code.",
    "Split shipment: the second box travels under {k}.",
    "The audit trail for {t} shows {p} edited it last.",
    # negatives: no new-type mention (the new types are trained as empty)
    "{p} joined {c} as head of logistics in {l}.",
    "The quarterly review with {c} moved to Thursday.",
    "{p} will present the new returns policy to the team in {l}.",
    "Our office in {l} closes early on Friday.",
    "{c} opened a second distribution center near {l}.",
    "Thanks {p}, the onboarding call went well.",
    "Staff training on the new scanners starts next week.",
    "{p} and the {c} team agreed on a pilot in {l}.",
    "Remember to file expenses by the 5th.",
    "The holiday schedule for the {l} warehouse is posted.",
]
FIRST = ["Ada", "Grace", "Linus", "Maya", "Omar", "Priya", "Jonas", "Lena", "Kofi", "Sofia", "Hiro", "Elena", "Mateo"]
LAST = ["Lovelace", "Hopper", "Okafor", "Ivanova", "Haddad", "Nakamura", "Silva", "Brandt", "Mensah", "Novak"]
COMPANIES = [
    "Acme Logistics",
    "Northwind Traders",
    "Globex",
    "Initech",
    "Umbrella Retail",
    "Stark Supply",
    "Wayne Freight",
]
CITIES = ["Lisbon", "Nairobi", "Osaka", "Toronto", "Leipzig", "Austin", "Mumbai", "Lyon", "Bogota", "Perth"]
COLORS = ["BLK", "WHT", "RED", "BLU", "GRN", "L", "XL", "M"]


def _ticket(r: random.Random) -> str:
    return f"{r.choice(['INC', 'TCK', 'REQ', 'CASE', 'SR'])}-{r.randint(10000, 9999999)}"


def _sku(r: random.Random) -> str:
    letters = "".join(r.choice(string.ascii_uppercase) for _ in range(r.choice([2, 3])))
    base = f"{r.choice(['SKU-', ''])}{letters}-{r.randint(100, 99999)}"
    return base + (f"-{r.choice(COLORS)}" if r.random() < 0.6 else "")


def _tracking(r: random.Random) -> str:
    kind = r.random()
    if kind < 0.4:
        return "1Z" + "".join(r.choice(string.ascii_uppercase + string.digits) for _ in range(16))
    if kind < 0.7:
        return "".join(r.choice(string.digits) for _ in range(12))
    return "9400" + "".join(r.choice(string.digits) for _ in range(18))


SLOTS = {
    "t": ("ticket_id", _ticket),
    "s": ("sku", _sku),
    "k": ("tracking_number", _tracking),
    "p": ("person", lambda r: f"{r.choice(FIRST)} {r.choice(LAST)}"),
    "c": ("company", lambda r: r.choice(COMPANIES)),
    "l": ("location", lambda r: r.choice(CITIES)),
}


def render(template: str, r: random.Random) -> tuple[str, list[dict]]:
    """Fill a template; return the text and every mention with exact character offsets."""
    text, spans, pos = "", [], 0
    for m in re.finditer(r"\{(\w)\}", template):
        text += template[pos : m.start()]
        label, gen = SLOTS[m.group(1)]
        value = gen(r)
        spans.append({"label": label, "text": value, "start": len(text), "end": len(text) + len(value)})
        text += value
        pos = m.end()
    return text + template[pos:], spans


def generate(rows_per_template: int = 14, seed: int = SEED) -> list[dict]:
    r = random.Random(seed)
    rows = []
    for doc_id, template in enumerate(TEMPLATES):
        for i in range(rows_per_template):
            text, spans = render(template, r)
            new = [s for s in spans if s["label"] in NEW_TYPES]
            rows.append(
                {
                    "id": f"d{doc_id:03d}-{i:02d}",
                    "doc_id": f"d{doc_id:03d}",
                    "text": text,
                    "entities": {t: [s["text"] for s in new if s["label"] == t] for t in NEW_TYPES},
                    "spans": new,
                    "base_spans": [s for s in spans if s["label"] in BASE_TYPES],
                    "provenance": "synthetic",
                }
            )
    return rows


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _minhash(text: str, perms: int = 64) -> list[int]:
    words = _norm(text).split()
    shingles = {" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))}
    sig = []
    for p in range(perms):
        salt = p.to_bytes(2, "big")
        sig.append(
            min(int.from_bytes(hashlib.blake2b(salt + s.encode(), digest_size=8).digest(), "big") for s in shingles)
        )
    return sig


def dedup_and_group(rows: list[dict], jaccard: float = 0.8) -> tuple[list[dict], dict]:
    """Drop exact duplicates, then link near-duplicates; return the rows with a `group` and a report."""
    seen, kept, exact = set(), [], 0
    for row in rows:
        h = hashlib.sha256(_norm(row["text"]).encode()).hexdigest()
        if h in seen:
            exact += 1
            continue
        seen.add(h)
        kept.append(row)
    parent = {row["doc_id"]: row["doc_id"] for row in kept}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sigs = [_minhash(row["text"]) for row in kept]
    near, cross = 0, 0
    buckets: dict[tuple, list[int]] = {}
    for i, sig in enumerate(sigs):  # LSH: 16 bands of 4 rows
        for b in range(16):
            buckets.setdefault((b, *sig[b * 4 : b * 4 + 4]), []).append(i)
    pairs = {(i, j) for idx in buckets.values() for i in idx for j in idx if i < j}
    for i, j in pairs:
        est = sum(a == b for a, b in zip(sigs[i], sigs[j], strict=True)) / len(sigs[i])
        if est >= jaccard:
            near += 1
            a, b = kept[i]["doc_id"], kept[j]["doc_id"]
            if find(a) != find(b):
                cross += 1
                parent[find(a)] = find(b)
    for row in kept:
        row["group"] = find(row["doc_id"])
    groups = {row["group"] for row in kept}
    return kept, {
        "rows_in": len(rows),
        "exact_duplicates_dropped": exact,
        "near_duplicate_pairs": near,
        "cross_doc_merges": cross,
        "groups": len(groups),
        "jaccard": jaccard,
    }


def split(rows: list[dict], seed: int = SEED, fractions: tuple[float, float] = (0.7, 0.15)) -> dict[str, list[dict]]:
    """Group shuffle split: whole groups go to train, val or test, aiming for the row fractions."""
    groups = sorted({row["group"] for row in rows})
    random.Random(seed).shuffle(groups)
    sizes = {g: sum(row["group"] == g for row in rows) for g in groups}
    total, out, acc = len(rows), {"train": [], "val": [], "test": []}, 0
    where = {}
    for g in groups:
        frac = acc / total
        where[g] = "train" if frac < fractions[0] else "val" if frac < fractions[0] + fractions[1] else "test"
        acc += sizes[g]
    for row in rows:
        out[where[row["group"]]].append(row)
    return out


def overlap(splits: dict[str, list[dict]]) -> dict:
    """What train shares with val and test: texts, doc_ids, groups and new-type mention strings (all must be 0 but
    mention strings, which are reported)."""

    def field(name: str, key) -> set:
        return {key(row) for row in splits[name]}

    def mentions(name: str) -> set:
        return {s["text"] for row in splits[name] for s in row["spans"]}

    rep = {}
    for other in ("val", "test"):
        rep[other] = {
            "texts": len(field("train", lambda r: _norm(r["text"])) & field(other, lambda r: _norm(r["text"]))),
            "doc_ids": len(field("train", lambda r: r["doc_id"]) & field(other, lambda r: r["doc_id"])),
            "groups": len(field("train", lambda r: r["group"]) & field(other, lambda r: r["group"])),
            "mention_strings": len(mentions("train") & mentions(other)),
            "mention_strings_total": len(mentions(other)),
        }
    return rep


def stats(rows: list[dict]) -> dict:
    per_type = {t: sum(len(row["entities"][t]) for row in rows) for t in NEW_TYPES}
    return {
        "rows": len(rows),
        "docs": len({row["doc_id"] for row in rows}),
        "negatives": sum(not any(row["entities"].values()) for row in rows),
        "mentions": per_type,
        "base_mentions": {t: sum(s["label"] == t for row in rows for s in row["base_spans"]) for t in BASE_TYPES},
    }


def build(dest: Path, rows_per_template: int = 14, seed: int = SEED) -> dict:
    """Generate, dedup, group, split and write train/val/test jsonl + labels.json + manifest.json (written last).
    Returns the manifest (file sha256s, split stats, overlap, seed)."""
    rows, dedup = dedup_and_group(generate(rows_per_template, seed))
    splits = split(rows, seed)
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, part in splits.items():
        body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in part)
        (dest / f"{name}.jsonl").write_text(body, encoding="utf-8")
        files[f"{name}.jsonl"] = hashlib.sha256(body.encode()).hexdigest()
    labels = {"new_types": NEW_TYPES, "base_types": BASE_TYPES, "descriptions": DESCRIPTIONS}
    body = json.dumps(labels, sort_keys=True)
    (dest / "labels.json").write_text(body, encoding="utf-8")
    files["labels.json"] = hashlib.sha256(body.encode()).hexdigest()
    manifest = {
        "seed": seed,
        "provenance": "synthetic",
        "files": files,
        "dedup": dedup,
        "splits": {name: stats(part) for name, part in splits.items()},
        "overlap": overlap(splits),
    }
    manifest["dataset_sha256"] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
