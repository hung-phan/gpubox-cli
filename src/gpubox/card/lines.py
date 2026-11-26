"""The card's text lines (P6 design 5.5): the notes, the resource rows and the engine section, as gpubox plan prints
them and the card both consent surfaces show (card.view.ConsentView). Every field a project, the Hub or an agent
controls is escaped here (_s)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox import targets
from gpubox.card.cost import _s, span_of
from gpubox.escape import cut
from gpubox.plan import smoke_summary

if TYPE_CHECKING:
    from gpubox.card.rows import CardRows


def bench_line(doc: dict) -> str | None:
    """A benchmark plan's note (card_notes, first): what it runs on, its caps and the most it can cost, from the
    plan's hashed `benchmark` block (bench.plan_benchmark), and what it creates (EKS: its client pod). None for any other
    plan. Every value is escaped (_s)."""
    from gpubox import bench

    b = doc.get("benchmark")
    if doc.get("command") != "benchmark" or not isinstance(b, dict):
        return None
    lo, hi = b["copies"]
    each = (
        f", each a streamed chat completion of {bench.MAX_TOKENS} output tokens from a salted ~512-token prompt"
        if b.get("llm_route")
        else ""
    )
    size = max(2, bench.client_processes(b["steps"]))  # bench.client_pod's request
    made = (
        f"it runs the load from one short-lived pod in the namespace ({size} CPU, {size} GiB, on the cluster's CPU "
        "nodes, billed while it runs) and deletes it at the end; it changes no other Kubernetes object or AWS resource"
        if doc.get("target") == "eks"
        else "it creates, changes and deletes no AWS resource"
    )
    return (
        f"benchmark: {_s(b['engine'])} on {_s(b['instance_type'])} as deployed ({_s(lo)}..{_s(hi)} copies), only "
        f"while it serves; up to {_s(b['warmup'])} warm-up calls, then {', '.join(_s(c) for c in b['steps'])} calls "
        f"in flight{each}, {_s(format(b['step_s'], 'g'))} s or {_s(b['max_calls'])} calls each{bench.wide_calls(b)}, at most "
        f"{_s(b['max_s'])} s of load; {made} and never wakes a copy; it can cost " + _s(bench.cost_clause(b))
    )


def run_of(doc: dict, a: dict) -> tuple[float, float] | None:
    """A first deploy's likely total if left to scale to zero (trial 2, 2026-11-03), and the minutes it bills after
    the deploy is done (trial 21: the idle tail line's number): one instance at the plan's $/h for the deploy's
    minutes (deploy_min, else the cold start), then the hold or idle tail to 0 instances. None without a rate, a
    measured tail or scale to zero."""
    price, tail, hold = doc.get("price_per_hour"), doc.get("idle_tail"), doc.get("hold_s")
    usd = price.get("usd") if isinstance(price, dict) else None
    if not (a.get("scale_to_zero") and isinstance(usd, (int, float)) and isinstance(tail, dict)):
        return None
    copies, instances = tail.get("to_zero_copies_s"), tail.get("to_zero_instances_s")
    if not (isinstance(copies, (int, float)) and isinstance(instances, (int, float))):
        return None
    held = hold if isinstance(hold, int) and not isinstance(hold, bool) else 0  # apply.idle_from_at's max
    after = max(held, copies) + instances - copies
    return round(usd * (a.get("deploy_min", a["cold_start_min"]) * 60 + after) / 3600, 2), after / 60


def quiet_of(doc: dict, rows: CardRows) -> str:
    """How long a copy goes without calls before it scales in: idle_after at any k (render.idle_periods), else the
    target's own window (SageMaker's: the 15 min of target tracking's and the k > 1 idle alarm's)."""
    return span_of(doc, "idle_after_s") or f"{rows.idle_minutes} min"


# Trial 2026-11-03: a first deploy's rows read like a bug ("update scheduled-action" for something not made yet, and
# "update scalable-target" twice). The hold and its releases are the scalable target's updates at set points of the
# apply (render.HOLD, RELEASE, RELEASE_AT); PutScheduledAction is an upsert, so it reads "update" when it makes the
# action too; a down lists both log groups SageMaker can make, and the receipt counts only the ones it found.
ROW_NOTES = {
    "hold": "the hold: keeps a copy up while the apply runs",
    "release": "ends the hold",
    "release-at": "ends the hold after the idle tail; made if missing",
    "rollback": "sent only if the smoke test fails",
}


def row_note(r: dict) -> str:
    """A plan resource row's note, in parentheses after its name, or "" (the plan's `resources` entries)."""
    note = ROW_NOTES.get(str(r.get("step")))
    if note is None and r.get("kind") == "scheduled-action" and r.get("action") == "update":
        note = "the warm window's end: set on each deploy and start, made if missing"
    if note is None and r.get("kind") == "log-group" and r.get("action") == "delete":
        note = "if SageMaker made it"
    if note is None and r.get("kind") == "log-group" and r.get("retention_days"):  # [logs] retention_days
        note = f"CloudWatch keeps its logs {_s(r['retention_days'])} days"
    if note is None and r.get("kind") == "jobs" and r.get("action") == "delete":  # audit 2026-11-17
        note = "any job result left here: a job that ended normally already removed its own"
    if note is None and r.get("kind") == "weights" and r.get("action") == "delete":  # trial 3: a redeploy re-stages
        note = (
            "the staged weights: kept if another deployment (a training run too) holds a lease on them; "
            "the next deploy stages them again, which takes time"
        )
    return f" ({note})" if note else ""


def warning_line(w: dict) -> str:
    """One plan or status warning as a person reads it (plan, gpubox approve and the consent page print it so):
    `warning <code>: <message>`, escaped."""
    return f"warning {_s(w['code'])}: {_s(w['message'])}"


HEADER_SHOWN = 64  # the most of a smoke header the card and gpubox plan show (main-sec review M2)


def _header(value) -> str:
    """A smoke header as the card shows it: escaped, and past HEADER_SHOWN characters its start, its end and its
    length, as every long value (escape.cut; Task 17 re-review N-9). A header can hold 1024 printable characters,
    spaces included, and a run of them could lay out lines that read as the card's own when the terminal wraps
    (main-sec review M2): none is left raw now (escape.spaced), so its end can show too. One of HEADER_SHOWN
    characters or fewer shows whole, every escape in it."""
    v = str(value)
    return _s(v) if len(v) <= HEADER_SHOWN else cut(v, HEADER_SHOWN)


def smoke_line(doc: dict) -> str | None:
    """The smoke request the apply sends, as its summary (plan.smoke_summary): never the body. None without one, and
    for a stop, which carries the deployed one forward for the next start but sends nothing (N4). Its headers come
    from what the project writes (playground.json's route), so each is escaped (merge review C1) and shown shortened
    past HEADER_SHOWN characters (main-sec review M2)."""
    if not doc.get("smoke") or doc.get("command") == "stop":
        return None
    s = smoke_summary(doc["smoke"])
    headers = [_header(s["content_type"]) if s.get("content_type") else "no content type"]
    if s.get("accept"):
        headers.append(f"accept {_header(s['accept'])}")
    if s.get("custom_attributes"):
        headers.append(f"custom attributes {_header(s['custom_attributes'])}")
    return f"smoke request: {', '.join(headers)}; body {_s(s['bytes'])} bytes, sha256 {_s(s['sha256'][:12])}"


NETWORK_WORDS = {"isolated": "isolated (no egress)", "open": "open (egress)"}  # the one place the words live


def deps_line(d: dict) -> str:
    """The card's deps line (spec 4.6): what ships and from where, every field escaped. A package index other than
    PyPI (the person's UV_DEFAULT_INDEX or UV_INDEX_URL, which a project's README can ask them to set) is named, so
    where every shipped wheel comes from is part of what they approve."""
    action = "reused" if d["action"] == "none" else "new"
    index = f", index {_s(d['index'])} (not PyPI)" if d.get("index") else ""
    head = ", ".join(_s(p) for p in d["provided"][:3]) + ("..." if d["provided_count"] > 3 else "")
    return (
        f"deps:     vendored, nothing installs at start: {len(d['shipped'])} wheels, {d['bytes'] / 10**6:.1f} MB "
        f"({action}){index}; from the image: {head}"
    )


def image_line(d: dict) -> str:
    """The card's image line (spec 3.4): the repository and the digest plan pinned, and what is known of the push; every
    field escaped (the tag is the user's, the rest ECR's)."""
    repo, _, digest = str(d["uri"]).split("/", 1)[-1].partition("@")
    tag = f"tag {_s(d['tag'])}" if d.get("tag") else "by digest"
    pushed = f", pushed {_s(str(d['pushed_at'])[:10])}" if d.get("pushed_at") else ""
    size = f", {d['bytes'] / 10**9:.1f} GB" if isinstance(d.get("bytes"), (int, float)) and d["bytes"] else ""
    return f"image:    {_s(repo)}@{_s(digest[:19])} ({tag}{pushed}{size}); patching it is yours"


def _copies(x: dict) -> str:
    return f"{_s(x['copies'])} cop{'y' if x['copies'] == 1 else 'ies'}"


def _gpus(n: int) -> str:
    return f"{_s(n)} GPU{'' if n == 1 else 's'}"


LINK_WORDS = {"nvlink": "NVLink", "pcie": "PCIe"}
SGLANG_PICKS = "SGLang picks CFG parallel and Ulysses"
# shortcut: the line states SGLang's default minimums, not the model's own, upgrade: vendor each registered config's
# keep_resident_min_available_gb
SGLANG_AUTO = (
    "SGLang's auto mode keeps the DiT on the GPUs only when each GPU has at least the model's own minimum free (by "
    "default 45 GiB for images, 120 GiB for video; gpubox doesn't read the model's own); each GPU here has {} GiB in "
    "all; else it streams the DiT from host memory each step (slower). Other components move in when needed. "
    '[engine_args] performance_mode = "speed" keeps everything on the GPUs (a large job may then run out of memory)'
)


def sglang_lines(lay: dict, copy_gpus: int, *, user_mode: bool) -> list[str]:
    """SGLang's layout and placement lines (target.engine_doc's layout; I9, N3): the copy, its replicas, why, whether
    the weights fit on the GPUs, and where SGLang's performance mode puts the components (`user_mode`: [engine_args]
    set it). Every field escaped."""
    n, r = lay["gpus"], lay["replicas"]
    link = f" ({LINK_WORDS.get(lay['link'], _s(lay['link']))})" if copy_gpus > 1 else ""
    split = "" if (r, n) == (1, copy_gpus) else f"{_s(r)} replica{'' if r == 1 else 's'} x {_gpus(n)}: "
    how = (
        "streams the DiT from host memory layer by layer"
        if lay.get("streams")
        else "keeps them in host memory and moves each component onto the GPUs as it runs"
    )
    fit = (
        "the weights fit on the GPUs"
        if lay["fits"]
        else f"the weights don't fit on the GPUs: SGLang {how} (sglang-offload)"
    )
    if lay["split"] is None and n > 1:
        fit += f" ({SGLANG_PICKS})" if lay["fits"] else f"; {SGLANG_PICKS}"
    mode = lay["mode"]
    if mode == "auto":
        where = SGLANG_AUTO.format(_s(lay["gpu_gib"]))
    elif mode == "memory":
        how = '[engine_args] performance_mode = "memory"' if user_mode else "goal cost"
        where = f"SGLang's memory mode streams components from host memory ({how}: slower, least GPU memory)"
    else:  # a user's speed or manual
        where = f'[engine_args] performance_mode = "{_s(mode)}" places the components'
    return [
        f"layout:   {_copies(lay)} x {_gpus(copy_gpus)}{link}: {split}{_s(lay['why'])}; {fit}",
        f"placement: {where}",
    ]


def jobs_line(jobs: dict) -> str:
    """The card's jobs line (target.engine_doc's jobs): how a call runs, the adapter's limits, and what ends a job."""
    big = "a long or high-resolution video" if jobs.get("output") == "video" else "a high-resolution image"
    return (
        f"jobs:     calls are jobs (gpubox invoke --job): submit answers at once, status and fetch read the result "
        f"in {_s(jobs['part_bytes'] // 2**20)} MiB parts; one instance at most; at most {_s(jobs['queue'])} jobs "
        f"waiting or running; gpubox sizes the weights, not a job's activations, so {big} can run out of GPU "
        "memory, which fails the job or restarts the copy; a job dies when its copy stops, restarts or scales "
        "in, or the warm window ends"
    )


def partition_lines(parts, itype) -> list[str]:
    """MIG (spec 2026-11-09): each IC's partition, its units and GB of the GPU's, and the layout per GPU with the
    partitions of each type an instance has (models.partition_doc); [] without one. Names escaped."""
    from gpubox import instances

    if not isinstance(parts, dict) or not isinstance(itype, str) or itype not in instances.load():
        return []
    profiles = (instances.partitions_of(itype) or ((0, 0), {}))[1]
    layout = [x for x in parts.get("layout") or [] if isinstance(x, str) and x in profiles]
    each = [(n, x) for n, x in parts.get("each") or [] if isinstance(x, str) and x in profiles]
    if not layout or not each:
        return []
    count, gb = instances.gpu_count(itype), max(map(instances.partition_gb, profiles))
    out = []
    for name, part in each:
        c, _, cu, _ = instances.partition_units(itype, part)
        gbs = f"{instances.partition_gb(part):g} of {gb:g} GB"
        who = f"{_s(name)}: " if name else ""
        out.append(f"partition: {who}{part} ({c} of {cu} compute, {gbs}) on each of {count} GPUs")
    has = ", ".join(f"{layout.count(x) * count} x {x}" for x in dict.fromkeys(layout))
    return [*out, f"partitions: per GPU [{', '.join(layout)}]; each instance has {has}"]


@dataclass(frozen=True)
class EngineCard:
    """A deploy plan's engine section (Task 10): its task, engine and layout, routes, sizing, notes and availability
    lines, as gpubox plan prints them and the card both consent surfaces show (ConsentView's engine section: gpubox
    approve and gpubox ui). Every field escaped: the task reason and the notes come from the Hub and the project.
    `rows`: the plan's target's facts the lines quote (its reply cap, its idle window)."""

    doc: dict
    rows: CardRows

    @classmethod
    def of(cls, doc: dict) -> EngineCard:
        return cls(doc, targets.card_rows(str(doc.get("target"))))

    @property
    def sel(self) -> dict | None:
        return self.doc.get("selection")

    @property
    def eng(self) -> dict | None:
        return self.doc.get("engine")

    def lines(self) -> list[str]:
        """Every line, in the card's order. A plan without a selection or an engine (stop, start, down) has none but
        its vendored deps' (a train plan's: first-user trial 6)."""
        if not (self.sel or self.eng):
            return [deps_line(self.doc["deps"])] if self.doc.get("deps") else []
        return [
            *self.task_line(),
            *self.layout_lines(),
            *self.pick_lines(),
            *self.routes_lines(),
            *self.sizing_lines(),
            *self.notes_lines(),
            *self.source_lines(),
            *self.availability_lines(),
        ]

    def source_lines(self) -> list[str]:
        """Where a folder's or an S3 prefix's weights come from (ship.sources), how big, their digest, and what staging
        bills; none for a Hub repo's."""
        src = self.doc.get("weights_source")
        if not src:
            return []
        where, n = str(src["where"]), int(src["bytes"])
        size = f"{n / 10**9:.1f} GB" if n >= 10**9 else f"{n / 10**6:.1f} MB"
        s3, region, keys = where.startswith("s3://"), str(src.get("region") or ""), src.get("keys") or []
        across = (
            f"the inter-region transfer of its {size} from {_s(region)} to {_s(str(self.doc.get('region', '')))} "
            "(a cross-region copy), "
            if region
            else ""
        )
        decrypt = (
            f"; the apply's session may decrypt with its KMS key{'s' if len(keys) > 1 else ''} "
            f"{', '.join(_s(str(k)) for k in keys)} only (KMS bills each decrypt request)"
            if keys
            else ""
        )
        how = (
            "staging copies it inside S3 into this account's gpubox bucket (nothing through this machine); S3 bills "
            f"the copy requests, {across or 'any transfer from another region, '}and"
            if s3
            else "staging uploads it from this machine to this account's gpubox bucket; S3 bills"
        )
        left = int(src.get("left_out") or 0)
        out = f", {left} file{'s' if left > 1 else ''} in it not staged" if left else ""
        what = f"{'' if s3 else 'local '}{_s(where)}, {size}{out}, digest {_s(str(self.doc.get('revision', ''))[:12])}"
        return [f"weights:  {what}: {how} its storage there until gpubox down removes it{decrypt}"]

    def task_line(self) -> list[str]:
        sel = self.sel
        return [f"task:     {_s(sel['task'])} ({_s(sel['task_reason'])})"] if sel else []

    def layout_lines(self) -> list[str]:
        """The engine, its GPUs and network, its layout (SGLang's placement too), its jobs and MIG partitions, then
        the image and the deps that ship."""
        doc, sel, eng = self.doc, self.sel, self.eng
        out = []
        if eng:
            network = NETWORK_WORDS["isolated" if eng["network"] == "isolated" else "open"]
            why = f"; {_s(sel['engine_reason'])}" if sel else ""
            g = eng.get("gpus") if isinstance(eng.get("gpus"), dict) else None  # a multi-GPU type (target.engine_doc)
            lay: dict | None = eng.get("layout")
            # part D: one copy of each model an instance (per_of), so no other copy counts
            if lay and doc.get("models"):
                lay = {**lay, "copies": 1, "close": []}
            many = bool(g) and g.get("reserved", 1) != 1
            from gpubox.instances import SHARDED

            sglang = eng["family"] == "sglang"  # its layout line says how SGLang spreads the work
            if eng["family"] in SHARDED:  # the engines that split one copy over its GPUs
                tp = f", tensor parallel {_s(g['reserved'])}" if many else ""
            else:  # a Ray app or an own image: gpubox only reserves them
                tp = "; your code must spread the work over them" if many and not sglang else ""
            tp += ", expert parallel" if lay and lay.get("ep") else ""
            gpus = f" ({_s(g.get('reserved'))} of the instance's {_s(g.get('instance'))} GPUs{tp})" if g else ""
            out.append(
                f"engine:   {_s(eng['family'])} {_s(eng['version'])} on {_s(eng['accelerator']).upper()}{gpus}, "
                f"network {network}{why}"
            )
            if lay and sglang:
                out += sglang_lines(
                    lay, g["reserved"] if g else 1, user_mode="performance_mode" in (eng.get("engine_args") or {})
                )
            elif lay:
                tag = (
                    "close" if lay.get("measured") else "other, not measured"
                )  # the unmeasured ones are where the copies end
                near = "".join(
                    f"; {tag}: {_copies(c)} x {_gpus(c['gpus'])} (set gpus = {_s(c['gpus'])})"
                    for c in lay.get("close", [])[:2]
                )
                out.append(f"layout:   {_copies(lay)} x {_gpus(lay['gpus'])}: {_s(lay['why'])}{near}")
            if eng.get("jobs"):
                out.append(jobs_line(eng["jobs"]))
            out += partition_lines(eng.get("partitions"), doc.get("instance_type"))
        if eng and eng.get("image"):
            out.append(image_line(eng["image"]))
        if doc.get("deps"):
            out.append(deps_line(doc["deps"]))
        return out

    def pick_lines(self) -> list[str]:
        """The recommender's pick, when plan's differs; else why the plan's type is its pick; else its no-pick note."""
        from gpubox.instances import NO_PICK

        doc = self.doc
        rec = doc.get("recommendation")
        if rec and rec.get("instance_type") != doc.get("instance_type"):  # the recommender's pick, when plan's differs
            start = (
                f"first reply ~{_s(rec['first_200_s'])} s after a cold start [{_s(rec['start_evidence'])}]"
                if rec.get("first_200_s") is not None
                else "no cold start"
            )
            return [
                (
                    f"recommended: {_s(rec['instance_type'])}: ${_s(rec['usd_per_hour'])}/h "
                    f"[{_s(rec['price_evidence'])}], {_s(rec['reason'])} [{_s(rec['fit_evidence'])}], quota "
                    f"{_s(rec['quota'])}, {start}; this plan deploys {_s(doc.get('instance_type'))}"
                )
            ]
        if rec:  # trial 2: the plan's type is the recommender's top row, which ranks by $/h on the task's accelerator
            return [
                (
                    f"pick:     the cheapest {_s(rec.get('accelerator', '')).upper()} type that fits; gpubox recommend "
                    "ranks the others (free, read-only)"
                )
            ]
        if str(doc.get("recommendation_note", "")).startswith(NO_PICK):  # not the vLLM or own-image note: --json has it
            return [f"recommended: none: {_s(doc['recommendation_note'])}"]
        return []

    def routes_lines(self) -> list[str]:
        contract, eng = self.doc.get("contract"), self.eng
        if not contract:
            return []
        direct = [_s(r["path"]) for r in contract["routes"] if not r.get("proxy_only")]
        proxied = [_s(r["path"]) for r in contract["routes"] if r.get("proxy_only")]
        line = f"routes:   {', '.join(direct)}"
        if contract["engine"] == "tei":
            line += " (TEI-native over InvokeEndpoint: one route, no route=)"
        elif eng and eng.get("family") == "image":  # first-user trial 7: /predict read as the image's own path
            line = "routes:   your image's /invocations: gpubox invoke sends the body as is"
        if proxied:
            line += f"; gpubox ui's /r/ also serves {', '.join(proxied)}, translated"
        return [line]

    def sizing_lines(self) -> list[str]:
        """vLLM's context and KV, and TEI's estimated caps against the target's reply cap."""
        eng, out = self.eng, []
        if eng and eng.get("max_model_len"):
            kv = (
                f"KV about {_s(eng['kv_tokens'])} tokens, {_s(eng['concurrency'])} full sequences at once"
                if eng.get("kv") == "estimated"
                else "KV unknown until the first start"
            )
            cap = (
                f"; replies without max_tokens stop at about {_s(eng['max_new_tokens'])} tokens (60 s without streaming)"
                if eng.get("max_new_tokens")
                else ""
            )
            out.append(f"vLLM:     max_model_len {_s(eng['max_model_len'])}, {kv}{cap}")
        if eng and eng.get("tei_batch"):
            reply_cap_s = self.rows.reply_cap_s
            # trial 2 (2026-11-03): what a first user needs; the 413/422 split and the queue's seconds stay in --json
            at = f" of up to {_s(eng['tei_input_tokens'])} tokens" if eng.get("tei_input_tokens") else ""
            slow = ""
            if eng.get("tei_input_s"):  # SEL-RR-1: one maximum-length input alone outlasts the queue
                # NEW-1: QUEUE_S..REPLY_CAP_S is close; decided on the rounded seconds plan prints, as the warning is
                said = eng["tei_input_s"]
                past = isinstance(said, (int, float)) and round(said) > reply_cap_s
                slow = (
                    f"; one input of {_s(eng.get('tei_input_tokens'))} tokens takes about {_s(said)} s, "
                    f"{'past' if past else 'close to'} the {reply_cap_s} s reply cap (inputs of up to about "
                    f"{_s(eng.get('tei_fit_tokens'))} tokens fit)"
                )
            out.append(
                f"TEI:      up to {_s(eng['tei_batch'])} inputs{at} a call and {_s(eng['tei_in_flight'])} calls at "
                f"once (estimated caps); past them a call is refused (413 or 422, or 429 when busy){slow}"
            )
        return out

    def notes_lines(self) -> list[str]:
        """Detailed observability (Task 20, when on), reachable routes, [engine_args], accepted quality risk, prompts
        and the selection's notes."""
        doc, sel, eng, out = self.doc, self.sel, self.eng, []
        # [metrics] detailed (render.METRICS_CONFIG); no estimate: varies by GPUs
        if metrics := (eng or {}).get("metrics"):
            out.append(
                "metrics:  endpoint metrics: detailed (CloudWatch bills each metric)"
                if metrics.get("detailed")
                else "metrics:  endpoint metrics: standard only ([metrics] detailed = false)"
            )
        if eng and eng.get("reachable"):
            out.append(
                "reach:    any principal with sagemaker:InvokeEndpoint also reaches these vLLM routes by route=: "
                f"{', '.join(_s(p) for p in eng['reachable'])}; gpubox invoke and gpubox ui send only the routes "
                "above"
            )
        if eng and eng.get("engine_args"):
            out.append("engine args: " + ", ".join(f"{_s(k)}={_s(v)}" for k, v in sorted(eng["engine_args"].items())))
        if doc.get("quality_risk"):
            out.append(
                f"quality:  accepted unevaluated: {', '.join(_s(r) for r in doc['quality_risk'])} (it changes "
                "outputs; gpubox's eval gate comes with the first quality-changing preset)"
            )
        if sel and sel.get("prompts"):
            out.append("prompts:  " + ", ".join(_s(p) for p in sel["prompts"]) + ' (send "prompt_name" per request)')
        return [*out, *(f"note:     {_s(n)}" for n in (sel or {}).get("notes", []))]

    def availability_lines(self) -> list[str]:
        """How it scales and how long a deploy takes, a first deploy's likely total, the start timeout, and how a
        later update goes."""
        doc, eng, out = self.doc, self.eng, []
        a = (eng or {}).get("availability")
        if a:
            copies, nodes = a["copies"], a.get("instances", a["copies"])  # fill the node: an instance runs copies/nodes
            one = nodes == 1
            what = (
                "one copy on one instance"
                if copies == 1
                else f"up to {_s(copies)} copies on one instance"
                if one
                else f"up to {_s(copies)} copies, one per instance"
                if copies == nodes
                else f"up to {_s(copies)} copies on up to {_s(nodes)} instances, {copies // nodes} per instance"
            )
            idle = "scales to zero when idle" if a["scale_to_zero"] else "never scales to zero"
            k = a.get("scale_in") == "idle"  # render.idle_release, with target tracking's scale-in off at k > 1
            if k or span_of(doc, "idle_after_s"):  # or idle_after's idle pair at k = 1 (render.idle_periods)
                gone = "all copies go" if a["scale_to_zero"] else "the copies above its floor go"
                light = "; a light load keeps every instance it scaled out to until then" if nodes > 1 else ""
                load = (
                    f"with {copies // nodes} copies an instance, it scales out with load and scales in only when idle: "
                )
                idle += f" ({load if k else ''}{gone} at once after {quiet_of(doc, self.rows)} with no calls{light})"
            cold = f"about {_s(a['cold_start_min'])} min{carried_note(a)}"
            out.append(f"scale:    {what}, {idle}{': not highly available' if one else ''}; a cold start takes {cold}")
            if a.get("deploy_min"):  # target.availability: the weights' phases, then the start
                n = a["weights_bytes"]
                size = f"{n / 10**9:.1f} GB" if n >= 10**9 else f"{max(1, round(n / 10**6))} MB"
                steps = [f"about {_s(a['stage_min'])} min to stage {size} of weights"] if a["stage_min"] else []
                if a["copy_min"]:
                    what = "them" if steps else f"{size} of weights"
                    steps.append(f"about {_s(a['copy_min'])} min to copy {what} into the model's own prefix")
                then = (
                    f"a cold start of {cold}"
                    if a["start"] == "cold"
                    else f"the new copy's start, about {_s(a['update_down_min'])} min{carried_note(a)}"
                )
                out.append(
                    f"time:     this deploy takes about {_s(a['deploy_min'])} min, an estimate: {', '.join(steps)}, "
                    f"then {then}"
                )
            elif {r.get("action") for r in doc.get("resources", []) if r.get("kind") == "endpoint"} == {"create"}:
                # first-user trial 7: no weights to move (an own image, or reused ones), so the deploy is the cold start
                out.append(
                    f"time:     this deploy takes about {_s(a['cold_start_min'])} min, an estimate: a cold start, "
                    "with no weights to move"
                )
        acts = {r.get("action") for r in doc.get("resources", []) if r.get("kind") == "endpoint"}
        # a replaced endpoint (delete, then create) has an update warning that names this line
        first = acts == {"create"}
        if a and first and (run := run_of(doc, a)) is not None:  # trial 2 (2026-11-03): a run's likely total
            out.append(
                f"run cost: about ${run[0]:.2f} if left to scale to zero ({_s(a.get('deploy_min', a['cold_start_min']))} min "
                f"to deploy, then billing stops {run[1]:.0f} min after it is done); "
                "gpubox down right after use stops it sooner"
            )
        # trial 2026-11-03: the expected time first, then the timeout and what a start that fails bills, each labelled
        if eng and eng.get("start_bound_min"):
            out.append(
                f"timeout:  a copy not started in {_s(eng['startup_s'] // 60)} min has failed; at worst it bills "
                f"{_s(eng['start_bound_min'])} min before gpubox reports it"
            )
        # how a later update goes: nothing to update on a first deploy (trial 2026-11-03)
        if a and not first:
            out.append(f"update:   {update_clause(a)}")
        return out


# Task 17A: the update line's words for each reason an update recreates the IC (update.UPDATE_REASONS)
UPDATE_WHY = {
    "stack-too-old": "the gpubox stack predates zero-downtime updates",
    "ic-failed": "its inference component failed",
    "zero-copies": "no copy runs now",
    "no-scaling": "its scale to zero was never armed",
    "gpus-changed": "the copies an instance holds change",
    "quota": "the quota has no room for a second instance",
    "no-spare-instance": "this endpoint has no spare instance: down, then deploy, once to get one",
}


def carried_note(a: dict) -> str:
    """An availability's minutes were run on another type: its label (update.carried)."""
    return f" (an estimate, carried over from {_s(a['carried_over_from'])})" if a.get("carried_over_from") else ""


def update_clause(a: dict) -> str:
    """The update line's words (Task 17A): kept serving while a copy runs (a demo deployment often sits at 0
    copies, where an update recreates), with the surge instance's estimate; or down for the family's minutes and why;
    or, at 0 copies, replaced with nothing serving to take down (review R2-13, as ZERO_COPIES says). A plan from
    before this task has no `update`: today's words."""
    estimate = " (an estimate)" if a.get("update_down_estimate") else ""  # no measured IC start yet (review I4)
    minutes = f"{_s(a['update_down_min'])} min{estimate}{carried_note(a)}"
    down = f"an update takes it down for about {minutes} and doesn't roll back"
    if a.get("update") == "rolling":
        return (
            f"an update keeps it serving while a copy runs (a second instance for about "
            f"{_s(a['update_extra_min'])} min, about ${_s(a['update_extra_usd'])}, an estimate): a new version that "
            "can't start leaves the current one serving, and one whose smoke fails is rolled back"
        )
    reason = a.get("update_reason")
    if reason == "zero-copies":
        return (
            f"an update replaces it in about {minutes} and nothing serving goes down "
            f"({_s(UPDATE_WHY[reason])}); it doesn't roll back"
        )
    return f"{down} ({_s(UPDATE_WHY.get(reason, reason))})" if reason else down
