"""The consent view (P6 design 5.5): what the person approves, on the page and in `gpubox approve` alike, as one view
(ConsentView) and the one formatter both surfaces print (ConsentView.card)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property

from gpubox import gate, targets
from gpubox.card.cost import STOP_WINDOW_S, _s, _t, plan_cost, request_of, training_of, warm_text
from gpubox.card.lines import NETWORK_WORDS, EngineCard, bench_line, row_note, smoke_line, warning_line
from gpubox.escape import no_runs, printable
from gpubox.ids import MODEL_ID_RE
from gpubox.plan import TARGET_FIELDS

HEADER_LINE = "Your coding agent runs as you. Consent is a check it agrees to respect, not a lock."
LIST_HEAD = 10  # long lists show this many, then "+N more", which expands (design 5.5, 10.1-14)
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
AGAINST = {  # what the code is compared with, as the card says it
    "nothing": "nothing deployed yet",
    "deployed": "the deployed bundle",
    "names": "the deployed bundle's file names (it has no per-file hashes)",
}
# P6 salvage section 3, baselines: the code and the changes compare the fresh render with plan.json and deployed.json
# in ~/.gpubox, which the approving process reads and the agent can edit too. Each such card line says so.
RECORD = "against gpubox's record on this machine"


def _listing(items: list) -> dict:
    return {"shown": items[:LIST_HEAD], "more": max(0, len(items) - LIST_HEAD), "all": items}


def _bundle_of(reqs: list) -> dict | None:
    """The code part of a deploy's requests: a `bundle` request, or (Task 15, one S3 prefix) a `model-dir` request's
    bundle fields, `Files` being the weights' there so the code's are `BundleFiles`, and its sha256 `Bundle`. None when
    the requests carry no code (vLLM and TEI, or a plan with neither)."""
    bundle = request_of(reqs, "bundle")
    if bundle is not None:
        return bundle
    m = request_of(reqs, "model-dir")
    if m is None:
        return None
    return {"Sha256": m.get("Bundle"), "Files": m.get("BundleFiles"), "FileSha256": m.get("FileSha256")}


def _files(bundle: dict | None) -> dict[str, str | None]:
    """A bundle request's files with their sha256s, or with None each when it was recorded before per-file hashes."""
    if not bundle:
        return {}
    hashes = bundle.get("FileSha256")
    return dict(hashes) if isinstance(hashes, dict) else dict.fromkeys(bundle.get("Files") or [])


def weights_view(weights: dict) -> dict | None:
    """A model_files staging's card view (escaped): its globs, each file with its size and the formats left out;
    None for the default selection, whose card line is today's."""
    if not weights.get("Globs"):
        return None
    sizes = weights.get("Sizes") or {}
    return {
        "globs": [_t(g) for g in weights["Globs"]],
        "left_out": [_t(x) for x in weights.get("LeftOut") or []],
        "sized": [[_t(f), int(sizes.get(f) or 0)] for f in weights.get("Files") or []],
    }


def weights_lines(view: dict) -> tuple[str, list[str]]:
    """The card's `weights:` line and its rows for a model_files staging (spec 7.1)."""
    total = sum(n for _, n in view["sized"])
    head = (
        f"{len(view['sized'])} files, {total / 10**6:.1f} MB, chosen by model_files {', '.join(view['globs'])}; "
        f"left out: {', '.join(view['left_out']) or 'no weight file'}"
    )
    return head, [f"{f} ({n / 10**6:.1f} MB)" for f, n in view["sized"]]


def access_text(a) -> str | None:
    """A gated or private repo's access (M2b), as gpubox plan and the card say it: how its owner grants access, and the
    licence its model card names, escaped and capped (the Hub's text). None for every other plan."""
    if not isinstance(a, dict):
        return None
    kinds = [
        f"gated ({_s(a['gated'])} approval)" if a.get("gated") else "",
        "private" if a.get("private") is True else "",
    ]
    return (
        f"{', '.join(k for k in kinds if k)}, licence {_t(a.get('licence')) or 'not stated'}; your Hugging Face "
        "login can read it, and its weights go to this account's bucket"
    )


def _code(p: dict, reqs: list, last: dict | None, deployed: dict | None = None) -> dict:
    """The code (5.5): the bundle's files against what is deployed. `last` (plan.json) holds the last approved plan of
    any command: none or a down's means nothing is deployed. After a stop or a start it has no bundle, so the last
    deploy's own (`deployed`, state.last_deploy; Task 17 review M-6) is compared with, and with neither there is no
    file list to compare with ("unknown"); a bundle recorded before per-file hashes compares by name only."""
    bundle = _bundle_of(reqs)
    new = _files(bundle)
    old_req = None if last is None else _bundle_of(last.get("requests") or [])
    if old_req is None and isinstance(deployed, dict) and isinstance(deployed.get("requests"), list):
        old_req = _bundle_of(deployed["requests"])
    hashed = isinstance((bundle or {}).get("FileSha256"), dict) and isinstance((old_req or {}).get("FileSha256"), dict)
    if last is None or last.get("command") == "down":
        against, old = "nothing", {}
    elif old_req is None:
        against, old = "unknown", None
    elif hashed:
        against, old = "deployed", _files(old_req)
    elif bundle and old_req.get("Sha256") == bundle.get("Sha256"):
        against, old = "deployed", new  # no per-file hashes, but the same bytes: the same files
    else:
        against, old = "names", _files(old_req)
    if old is None:
        diff: dict[str, list] = {"added": [], "changed": [], "removed": []}
    else:
        changed = sorted(f for f in set(new) & set(old) if new[f] != old[f]) if against == "deployed" else []
        diff = {
            "added": [_t(f) for f in sorted(set(new) - set(old))],
            "changed": [_t(f) for f in changed],
            "removed": [_t(f) for f in sorted(set(old) - set(new))],
        }
    every = [
        r["request"]
        for r in reqs
        if isinstance(r, dict)
        and r.get("kind") == "weights"
        and r.get("action") != "delete"
        and isinstance(r.get("request"), dict)
    ]
    weights = every[0] if every and "Name" not in every[0] else {}  # [weights.<name>]'s carry their Name (part C)
    # each [weights.<name>] file as <name>/<file>, after the model's own
    files = [f if "Name" not in w else f"{w['Name']}/{f}" for w in every for f in w.get("Files") or []]
    return {
        "bundle_sha256": _s(bundle["Sha256"]) if bundle and bundle.get("Sha256") else None,
        "files": len(new),
        "against": against,
        "diff": diff,
        "listed": _listing([_t(f) for f in sorted(new)]),
        "weights_files": _listing([_t(f) for f in files]),
        "weights_chosen": weights_view(weights),
        "weights_bytes": sum(int(n or 0) for w in every for n in (w.get("Sizes") or {}).values()),  # always sized
    }


def _changes(p: dict, last: dict | None) -> list[dict]:
    """What changes against what's deployed (5.5). A stop, start or down plan carries the deploy's model, revision,
    template and instance type forward, so those always compare; the wake and the window only against a deploy's or a
    start's (a stop warms nothing: its own window is None)."""
    if last is None or last.get("command") == "down":
        return []
    fields = ["model", "revision", "template", "instance_type"]
    if last.get("command") in targets.WARMS and p.get("command") in targets.WARMS:
        fields += ["wake", "warm_s"]
    out = []
    for k in fields:
        if last.get(k) != p.get(k):
            text = warm_text if k == "warm_s" else _t
            out.append({"field": "warm" if k == "warm_s" else k, "from": text(last.get(k)), "to": text(p.get(k))})
    return out


def raw_requests(p: dict) -> list[dict]:
    """A plan's requests as sent (api, kind, name, action, request), unescaped, for what reads them; with a request's
    `step` and its `rolling_policy` (Task 17A) when it has them, so "Show raw requests" says which
    UpdateInferenceComponent is the rollback, sent only after a failed smoke, and the DeploymentConfig an update may
    send."""
    reqs = [r for r in p.get("requests", []) if isinstance(r, dict)]
    return [
        {k: r.get(k) for k in ("api", "kind", "name", "action", "request")}
        | {k: r[k] for k in ("step", "rolling_policy") if k in r}
        for r in reqs
    ]


def raw_text(p: dict) -> str:
    """raw_requests as the page's "Show raw requests" shows them: indented JSON, printable ASCII line by line."""
    text = json.dumps(raw_requests(p), indent=2, ensure_ascii=False)
    return "\n".join(printable(x) for x in text.split("\n"))


def _row(label: str, text: str) -> str:
    """One card row, composed (Task 17 re-review N-1): gpubox's own `label` (its indent, its words, its padding), then
    `text`, which may hold no raw run of spaces and no raw tab (escape.no_runs), whatever values and words met in it.
    A label's own padding ends before column 20, the narrowest terminal the card is laid out for (the header's gap is
    followed by `(`, a resource row's columns by a gpubox- or s3:// name), so no wrapped piece of a row can start with
    a card label's indent, at any width."""
    return label + no_runs(text)


def _section(line: str, items: list[str] | None = None, *, first: bool = False, cut: bool = True) -> dict:
    items = items or []
    return {"line": line, "first": first, "items": items, "more": max(0, len(items) - LIST_HEAD) if cut else 0}


def _code_section(code: dict) -> dict | None:
    if not code["bundle_sha256"]:
        return None
    head = f"bundle {code['bundle_sha256'][:12]}, {code['files']} files; {RECORD}"
    if code["against"] not in AGAINST:
        listed = [_row("    ", f) for f in code["listed"]["all"]]
        return _section(_row("  code:      ", f"{head}, no deployed file list to compare it with"), listed)
    d = code["diff"]
    counts = f"+{len(d['added'])} ~{len(d['changed'])} -{len(d['removed'])}"
    marks = (("+", "added"), ("~", "changed"), ("-", "removed"))
    line = _row("  code:      ", f"{head}, {AGAINST[code['against']]}: {counts}")
    return _section(line, [_row(f"    {m} ", f) for m, k in marks for f in d[k]])


def card_notes(p: dict) -> list[str]:
    """The card's notes, as gpubox plan prints them too: the benchmark's, the target's own (SageMaker's idle tail,
    wake and hold: CardRows.extra_lines), the smoke request and every warning. Each is escaped already;
    printable() passes such text unchanged."""
    lines = [
        bench_line(p),
        *targets.card_rows(str(p.get("target"))).extra_lines(p),
        smoke_line(p),
        *(warning_line(w) for w in p.get("warnings", []) if isinstance(w, dict)),
    ]
    return [printable(x) for x in lines if x]


@dataclass(frozen=True)
class ConsentView:
    """A pending record's plan (`rec["plan"]`) as the person approves it, against the last approved plan `last`
    (plan.json) and the last deploy `deployed` (state.last_deploy, its bundle)."""

    rec: dict
    last: dict | None = None
    deployed: dict | None = None

    @cached_property
    def view(self) -> dict:
        """Design 5.5, pure: cost and deletes first, then the changes against what's deployed (`last`, plan.json), what
        runs, the code (against `deployed` too, the last deploy's bundle: _code), every resource by its full name, and the
        plan's hash. Strings a project or an agent controls are escaped once here, for the page and the terminal alike
        (N6, R-T9). The raw requests are never in it: the page's toggle fetches raw_text for one plan (Task 17 review
        M-7)."""
        p = self.rec["plan"]
        reqs = [r for r in p.get("requests", []) if isinstance(r, dict)]
        named = [
            {
                "action": _s(r.get("action")),
                "kind": _s(r.get("kind")),
                "name": _s(r.get("name")),
                **({"step": _s(r["step"])} if "step" in r else {}),
            }
            for r in reqs
        ]
        # a delete's body is {"ModelName": ...}: it says nothing of isolation, so a down plan makes no network claim
        live = [r for r in reqs if isinstance(r, dict) and r.get("action") != "delete"]
        model_req = request_of(live, "model")
        network = None if model_req is None else "isolated" if model_req.get("EnableNetworkIsolation") else "open"
        container = (model_req or {}).get("PrimaryContainer") or {}
        image = _t(container.get("Image"))
        env = [f"{_t(k)}={_t(v)}" for k, v in sorted((container.get("Environment") or {}).items())]
        job = training_of(live) if model_req is None else None
        if job:  # a train plan (M1c): what runs is its training job
            image, network, env = job["image"], job["network"], job["env"]
        model, revision = p.get("model"), p.get("revision")
        hub = (
            isinstance(model, str)
            and MODEL_ID_RE.match(model)
            and isinstance(revision, str)
            and COMMIT.match(revision)
            and not any(isinstance(r.get("request"), dict) and r["request"].get("Source") for r in reqs)
        )
        return {
            "first": {
                "cost": plan_cost(p, reqs),
                "models": list(
                    targets.card_rows(str(p.get("target"))).cost(p, reqs).models
                ),  # part D: [] for a single model
                "deletes": [r for r in named if r["action"] == "delete"],
                "notes": card_notes(p),
                "train": job,  # a train plan's job and data (training_of); None for any other plan
                "gate": p.get("gate"),  # deploy --from-run's eval gate (gate.verdict); None for any other plan
            },
            "changes": _changes(p, self.last),
            "where": {
                "command": _s(p["command"]),
                "deployment": _s(p["deployment"]),
                "target": _s(p.get("target")),
                "app_dir": _t(p.get("app_dir")) if p.get("app_dir") else None,
                **{k: _s(p[k]) for k in TARGET_FIELDS if k != "ship_mode" and p.get(k) is not None},
            },
            "runs": {
                "model": _t(model),
                "revision": _t(revision),
                "template": _t(p.get("template")),
                "hub_link": f"https://huggingface.co/{model}/commit/{revision}" if hub else None,
                "access": access_text(p.get("hub_access")),
                "image": image,
                "network": network,  # None: the plan runs nothing new (a stop, a start, a down)
                "env": _listing(env),
            },
            "code": _code(p, reqs, self.last, self.deployed),
            # the task, engine, routes, sizing and accepted quality risk (EngineCard, escaped there), as gpubox
            # plan prints them: a deploy's only; a stop, start or down has none
            "engine": [printable(x) for x in EngineCard.of(p).lines()],
            "resources": _listing(named),
            "plan": {"plan_hash": _s(p["plan_hash"]), "plan_hash12": _s(p["plan_hash"][:12])},
        }

    def card(self) -> dict:
        """The view as lines (design 5.5), the one formatter both surfaces print: the consent page shows each section's
        line and its first LIST_HEAD items behind "+N more", and `gpubox approve` every item (summary_lines). Cost and any
        delete come first and are marked so. Every string is the view's, escaped already, but the eval gate's line, which
        is escaped here once (its metric is the run's): nothing else here escapes again."""
        v = self.view
        c, w, f, r = v["first"]["cost"], v["where"], v["first"], v["runs"]
        window = f"; warm window {c['warm']}" if c["windowed"] or c["about_usd"] is not None else ""
        most = (
            f"; this approval costs about ${c['about_usd']} (the measured {c['first_200_s'] / 60:.0f} min to the first "
            "200, then the window, then the release; a slower start costs more)"
            if c["about_usd"] is not None
            else ""
        )
        if c["max_usd"] is not None:
            spot = "; spot bills only the seconds it trains" if (f.get("train") or {}).get("spot") else ""
            most = (
                f"; this run's compute costs at most ${c['max_usd']} (its max runtime and {STOP_WINDOW_S} s stop "
                f"window{spot}; its storage volume is "
                "extra and small)"
            )
        copies = ""
        per, (nlo, nhi) = c["per_instance"], c["instances"]
        if c["copies"][1] > 1 and c["usd_per_hour"] is not None:  # review E-5: every copy up to max is priced
            lo, hi, usd = *c["copies"], c["usd_per_hour"]
            if per == 1:
                copies = f" a copy, {lo}..{hi} copies (${usd * lo:.3f}/h at min, ${usd * hi:.3f}/h at max)"
            elif nhi > 1:
                copies = (
                    f" an instance, {per} copies each, {nlo}..{nhi} instances "
                    f"(${usd * nlo:.3f}/h at min, ${usd * nhi:.3f}/h at max)"
                )
            else:
                copies = f" an instance, its {per} copies"
        what = c["instance_type"] or ("Bedrock on demand" if c["tokens"] else "no instance")
        hyperpod = c.get("hyperpod") or []
        what = "a private cluster" if hyperpod else what
        cheaper = (
            f"; a cheaper type holds it but is not enabled: {c['cheaper_not_enabled']} (warning instance-not-enabled)"
            if c["cheaper_not_enabled"]
            else ""
        )
        cost = f"{what} at {c['price']}{copies}{window}{most}{cheaper}"
        if w["command"] == "down" and c["usd_per_hour"] is not None and not hyperpod:  # a teardown stops the rate
            cost = f"stops {cost}"
        if hyperpod and w["command"] != "down":  # its rate lines take the place of the copies and the window
            cost, hyperpod = hyperpod[0], hyperpod[1:]
        out = [
            _section(
                _row(
                    "gpubox ",
                    f"{'recommend --benchmark' if w['command'] == 'benchmark' else w['command']} {w['deployment']}",
                )
            ),
            _section(_row("  cost:      ", cost), first=True),
            *([_section(_row("  pools:     ", c["pools"]), first=True)] if c.get("pools") else []),
            *(_section(_row(label, x), first=True) for label, x in f.get("models", [])),
            _section(
                _row("  deletes:   ", str(len(f["deletes"]))),
                [_row("    (delete) ", f"{d['kind']} {d['name']}{row_note(d)}") for d in f["deletes"]],
                first=True,
                cut=False,
            ),
        ]
        out += [_section(_row("  ", x), first=True) for x in hyperpod]
        if (g := f.get("gate")) is not None:  # R9: a failed gate is marked first; its metric is the run's, escaped
            out.append(_section(_row("  eval gate: ", _s(gate.line(g))), first=not gate.passed(g)))
        if c["per_wake_usd"] is not None:
            wake = f"about ${c['per_wake_usd']} a wake, ${c['per_month_usd']}/month if it's called all the time"
            out.append(_section(_row("  wake cost: ", wake), first=True))
        if c["always_on"] and c["per_month_usd"] is not None:
            if c["per_month_max_usd"] is not None:
                floor, hi = max(1, nlo), nhi
                what = "copies" if per == 1 else "instances"
                line = (
                    f"${c['per_month_usd']}/month while deployed ({floor} always on; up to "
                    f"${c['per_month_max_usd']}/month at {hi}, as calls add {what})"
                )
            else:
                line = f"${c['per_month_usd']}/month while deployed (idle = off: no window; calls add no copy)"
            out.append(_section(_row("  always on: ", line), first=True))
        if c["bedrock"]:
            out.append(_section(_row("  bedrock:   ", c["bedrock"]), first=True))
        out += [_section(_row("  ", note), first=note.startswith("warning network-open:")) for note in f["notes"]]
        out += [
            _section(_row("  change:    ", f"{x['field']}: {x['from'] or 'none'} -> {x['to'] or 'none'} ({RECORD})"))
            for x in v["changes"]
        ]
        code = _code_section(v["code"])
        if code is not None:
            out.append(code)
        on = f" on {r['image']}" if r["image"] else ""
        from gpubox.config import format_duration

        net = f" (network {NETWORK_WORDS.get(r['network'], r['network'])})" if r["network"] else ""
        runs = _row("  runs:      ", f"{r['model'] or 'no model'}@{r['revision'] or '-'}{on}{net}")
        out.append(_section(runs, [_row("    env ", e) for e in r["env"]["all"]]))
        t = f.get("train")
        if t:
            size, spot = f"{t['bytes'] / 10**6:.1f} MB", "on" if t["spot"] else "off"
            most = format_duration(int(t["max_runtime_s"])) if t["max_runtime_s"] is not None else "unknown"
            line = (
                f"{t['files']} data files, {size}, held-out test {t['test']}; max runtime {most}; spot {spot}; "
                f"output {t['output']}"
            )
            out.append(_section(_row("  train:     ", line)))
        if r["hub_link"]:
            out.append(_section(_row("  hub:       ", r["hub_link"])))
        if r["access"]:
            out.append(_section(_row("  access:    ", r["access"])))
        for line in v.get("engine", []):  # each `label:   text` of EngineCard.lines, its label padded as the card's are
            label, _, text = line.partition(":")
            head = f"{label}:".ljust(11) if len(label) < 10 else f"{label}: "  # the card's label width (11)
            out.append(_section(_row(f"  {head}", text.lstrip(" "))))
        weights = v["code"]["weights_files"]["all"]
        chosen = v["code"].get("weights_chosen")
        if chosen and len(chosen["sized"]) == len(weights):  # with [weights.<name>] too, every file as one list
            head, items = weights_lines(chosen)
            out.append(_section(_row("  weights:   ", head), [_row("    ", x) for x in items]))
        elif weights:
            head = f"{len(weights)} files, {v['code']['weights_bytes'] / 10**6:.1f} MB"  # as the chosen view's head
            out.append(_section(_row("  weights:   ", head), [_row("    ", x) for x in weights]))
        if "context" not in w:  # S3-mode EKS also carries the bucket's account, but runs on the cluster
            where = f"account {w['account']}, region {w.get('region')}"
        else:
            where = f"context {w.get('context')}, cluster {w.get('cluster_arn')} at {w.get('cluster_server')}, namespace {w.get('namespace')}"
            where += f", HyperPod cluster {w['hyperpod_arn'].rsplit('/', 1)[-1]}" if w.get("hyperpod_arn") else ""
        out.append(_section(_row("  where:     ", where + (f", app {w['app_dir']}" if w["app_dir"] else ""))))
        rows = v["resources"]["all"]
        resources = [_row(f"    {x['action']:<7} {x['kind']:<24} ", x["name"] + row_note(x)) for x in rows]
        out.append(_section("  resources:", resources))
        out.append(_section(_row("  plan:      ", v["plan"]["plan_hash"])))
        return {"sections": out, "recap": self.recap()}

    def summary_lines(self) -> list[str]:
        """The view as `gpubox approve` prints it (already escaped): the card's lines, every list in full."""
        return [x for s in self.card()["sections"] for x in (s["line"], *s["items"])]

    def recap(self) -> str:
        """Cost and deletes again, in one line (Task 17 review I-1): they come first on the card, so once every list has
        printed they are the lines furthest from gpubox approve's `Type "yes"`; it prints this one right above its
        prompt, and the page beside Approve."""
        v = self.view
        c, n = v["first"]["cost"], len(v["first"]["deletes"])
        rate = f"${c['usd_per_hour']}/h" if c["usd_per_hour"] is not None else c["price"]
        held = c.get("hold_usd") is not None
        if c["about_usd"] is not None:  # the window's figure covers the hold (hold <= window): never two sums to add
            spend = f", about ${c['about_usd']}" + (f" (the {c['hold']} hold included)" if held else "")
        elif c["always_on"] and c["per_month_usd"] is not None:
            spend = f", ${c['per_month_usd']}/month while deployed"
        elif c["per_month_usd"] is not None:
            spend = f", up to ${c['per_month_usd']}/month if it's called all the time"
        elif c["bench_usd"] is not None:
            spend = f", up to about ${c['bench_usd']:.2f} (estimate)"
        elif c["max_usd"] is not None:
            spend = f", compute at most ${c['max_usd']}"
        else:
            spend = ""
        spend += f", hold about ${c['hold_usd']}" if held and c["about_usd"] is None else ""
        bedrock = "; per-token spend, no cap" if c["tokens"] else ""  # a Bedrock deployment's whole spend is per token
        deletes = f"{n} delete{'' if n == 1 else 's'}"
        plan_id = v["plan"]["plan_hash12"]
        what = c["instance_type"] or ("Bedrock on demand" if c["tokens"] else "no instance")
        what = "a private cluster" if c.get("hyperpod") else what
        if v["where"]["command"] == "down" and c["usd_per_hour"] is not None and not c.get("hyperpod"):
            what = f"stops {what}"  # a teardown stops the rate, it doesn't bill it
        failed = (
            ""
            if gate.passed(v["first"].get("gate"))
            else f'; eval gate FAILED: only "{gate.OVERRIDE}" typed in gpubox approve applies it'
        )
        return _row("  approve:   ", f"{what} at {rate}{spend}{bedrock}; {deletes}; plan {plan_id}{failed}")


def card_lines(fresh: dict, last: dict | None, deployed: dict | None = None) -> tuple[list[str], str]:
    """The plan the approving process rendered (`fresh`: consent.rendered, never a pending record) as a terminal
    prints it: the header line, then the 5.5 view's lines, the consent page's card with every list in full
    (ConsentView.summary_lines), against the last approved plan `last` and the last deploy's bundle `deployed`
    (state.last_deploy), which its code and change lines say are gpubox's record on this machine; and its recap
    (ConsentView.recap), which goes right above the prompt (Task 17 review I-1). The card shows each input the render
    took from the record: the app dir and the region on its where line, the instance type on its cost line, and an
    accepted quality risk (consent.RISK_INPUT) on its quality line and in its warnings. Every field is escaped once in
    the view; printable() passes that text unchanged (N6, merge review C1), so nothing in it can move the cursor,
    erase what printed before it or set the clipboard."""
    view = ConsentView({"plan": fresh}, last, deployed)
    return [HEADER_LINE, *(printable(x) for x in view.summary_lines())], printable(view.recap())
