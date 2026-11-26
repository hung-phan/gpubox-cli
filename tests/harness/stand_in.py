"""A stand-in SageMaker target that plans offline, for the tests of what make_plan and the approval's re-render do
around a target (P6 Task 6): its request set names the real bundle of the indexed app dir, as plan_deploy's does. No
AWS call, no Hub call. Register it with gpubox.targets.register and unregister it after (the built-in target loads
again on the next get), as tests/integration/local/test_ui.py does with its LocalTarget."""

import time
from typing import Any

from gpubox import state
from gpubox.config import TargetName
from gpubox.ship import leases
from gpubox.ship.bundle import build
from gpubox.targets.base import TargetPlan
from gpubox.targets.sagemaker.render import ScalingBounds
from gpubox.targets.sagemaker.target import SageMakerTarget
from tests.harness.helpers import DEP


def target_plan(**kw) -> TargetPlan:
    """A TargetPlan in the hero's account and region; keywords replace its fields."""
    base: dict[str, Any] = {
        "target_fields": {"account": "123456789012", "region": "us-east-1"},
        "requests": [{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "create", "request": {}}],
        "instance_type": "ml.c6i.xlarge",
        "price_per_hour": "unknown",
        "idle_tail": "unknown",
    }
    return TargetPlan(**{**base, **kw})


class BundleTarget:
    name = "sagemaker"

    def plan(self, ctx):
        b = build(state.indexed_app_dir(ctx.app.deployment, ctx.app_dir) / "app")
        req = {"kind": "bundle", "name": f"s3://gpubox-b/{b.key}", "action": "create", "request": {"Sha256": b.sha256}}
        it = ctx.app.instance_type or "ml.c6i.xlarge"  # the type it was asked for, as plan_deploy picks it
        risk = ("pooling=mean",) if ctx.accept_quality_risk else ()  # what --accept-quality-risk records (R9)
        return target_plan(
            requests=[req], wake=ctx.app.wake, warm_s=ctx.app.warm_s, instance_type=it, quality_risk=risk
        )

    def config_for(self, command, deployment):
        return SageMakerTarget().config_for(command, deployment)

    def apply(self, plan, approval, emit):
        raise AssertionError("a stand-in that only plans")

    def teardown(self, plan, approval, emit):
        raise AssertionError("a stand-in that only plans")

    def status(self, deployment, profile=None, serving=False):
        raise AssertionError("a stand-in that only plans")


SAMPLE_PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}  # sample_doc's


class PlannedTarget:
    """A SageMaker stand-in that plans offline from the fields it was given, as tests.harness.helpers.sample_doc builds its
    TargetPlan (requests, warnings, quota checks, the smoke request, the idle tail...), for a model-less app, so
    make_plan reads no Hub and nothing calls AWS. gpubox approve and gpubox ui render every pending plan again (P6
    salvage section 3): a plan filed from this target (file_plan) renders again to the same plan, as long as its
    fields stay. It counts its renders. Its apply and teardown run nothing (subclasses give them a body)."""

    name = "sagemaker"

    def __init__(self, **fields):
        self.fields, self.renders = fields, 0

    def config_for(self, command, deployment):
        from gpubox.config import AppConfig

        return AppConfig(deployment, "gliner2-base-v1", "", "", "", TargetName.SAGEMAKER, "us-east-1")

    def plan(self, ctx):
        self.renders += 1
        f, dep = self.fields, ctx.app.deployment
        endpoint = {"EndpointName": f"gpubox-{dep}", "EndpointConfigName": f"gpubox-{dep}-0a1b2c3d"}
        default = [{"kind": "endpoint", "name": f"gpubox-{dep}", "action": "create", "request": endpoint}]
        return TargetPlan(
            target_fields={"account": "123456789012", "region": ctx.region or "us-east-1"},
            requests=f.get("requests") or default,
            instance_type=ctx.app.instance_type or f.get("instance_type", "ml.c6i.xlarge"),
            price_per_hour=f.get("price_per_hour", SAMPLE_PRICE),
            idle_tail=f.get("idle_tail", "unknown"),
            quota_checks=list(f.get("quota_checks", [])),
            warnings=list(f.get("warnings", [])),
            excluded=list(f.get("excluded", [])),
            wake=f.get("wake"),
            warm_s=f.get("warm_s"),
            smoke=f.get("smoke"),
            engine=f.get("engine"),  # the engine doc EngineCard.lines reads (Task 17A's scale line)
            gate=f.get("gate"),  # a deploy --from-run's eval gate (gate.verdict), as the card and approve read it
            hold_s=f.get("hold_s"),  # keep-warm: a hold and idle_after, as the card prices them
            idle_after_s=f.get("idle_after_s"),
        )

    def apply(self, plan, approval, emit):
        raise AssertionError("a stand-in that only plans")

    def teardown(self, plan, approval, emit):
        raise AssertionError("a stand-in that only plans")

    def status(self, deployment, profile=None, serving=False):
        return {}


class StatusTarget(PlannedTarget):
    """A target whose status is `doc` (gpubox status's document, as a target reads it from AWS), with no AWS call."""

    def __init__(self, doc: dict, **fields):
        super().__init__(**fields)
        self.doc = doc

    def status(self, deployment, profile=None, serving=False):
        return {"deployment": deployment, **self.doc}


BLOB_BUCKET = "gpubox-123456789012-us-east-1"
BLOB_KINDS = leases.BLOB_KINDS


def shared_inputs(dep: str, **kw):
    """The real render's inputs for a deployment `dep` of one model at one sha with one app bundle: two deployments of
    it name the same content-addressed weights prefix and bundle, each with its own lease (render.deploy_requests).
    Keywords replace fields (another revision, another bundle sha256, other oids)."""
    from gpubox.engines import images
    from gpubox.targets.sagemaker import render
    from tests.harness.helpers import HERO, SHA

    base: dict[str, Any] = {
        "deployment": dep,
        "app": "hero",
        "model": HERO,
        "revision": SHA,
        "instance_type": "ml.c6i.xlarge",
        "engine": images.for_instance("ml.c6i.xlarge"),
        "bucket": BLOB_BUCKET,
        "runtime_role_arn": "arn:aws:iam::123456789012:role/gpubox-runtime",
        "weights_files": ("config.json", "model.safetensors"),
        "weights_oids": (("config.json", "git-blob:" + "1" * 40), ("model.safetensors", "sha256:" + "2" * 64)),
        "bundle_sha256": "a" * 64,
        "bundle_files": ("app/deployment.py",),
        "bundle_file_sha256": (("app/deployment.py", "b" * 64),),
    }
    return render.Inputs(**{**base, **kw})


class SharedBlobsTarget(PlannedTarget):
    """A SageMaker stand-in whose plan is the real render's (render.deploy_requests of shared_inputs, then
    render.reconcile) against a LocalCloud: a weights prefix or bundle held there is `none` (reused), else `create`,
    as plan_deploy marks them from S3. Its apply runs as SageMakerTarget's does, in its order: first the real pre-write
    check (aws.fresh_check: the approved plan rendered again), then apply.deploy's first writes through the same
    code (LedgeredWriter.record_plan, plan.json, apply.record_deployed, the index's state, the ledger's `blob` line) and each
    blob's lease (a `lease` file in the cloud), then each blob request through blobs.blob_step, the real rule, which
    "uploads" a blob by writing it to the cloud. No AWS, no Hub."""

    def __init__(self, cloud: "LocalCloud", **inputs):
        super().__init__()
        self.cloud, self.inputs = cloud, inputs

    def plan(self, ctx):
        from gpubox.targets.sagemaker import render

        self.renders += 1
        live = render.Live(blobs={name for kind, name in self.cloud.live() if kind in BLOB_KINDS})
        fresh = render.deploy_requests(shared_inputs(ctx.app.deployment, **self.inputs))
        return target_plan(requests=render.reconcile(fresh, live))

    def apply(self, plan, approval, emit):
        from gpubox import state
        from gpubox.ledger import Ledger
        from gpubox.phases import Phases
        from gpubox.targets.base import ApprovalCheck, consent_failures
        from gpubox.targets.blobs import UPLOAD, blob_step
        from gpubox.targets.sagemaker.apply import record_deployed
        from gpubox.targets.sagemaker.aws import fresh_check
        from gpubox.targets.sagemaker.writer import LedgeredWriter

        with consent_failures(plan, emit):
            fresh_check(ApprovalCheck(plan, approval))  # approve_operator's re-render, before any write
        dep = plan["deployment"]
        ledger = Ledger(state.ledger_path(dep))
        LedgeredWriter(None, ledger).record_plan(plan)
        state.atomic_write_json(state.plan_path(dep), plan)
        record_deployed(plan)
        state.update_deployment(dep, account=plan["account"], region=plan["region"], state="deploying")
        phases = Phases(emit)
        for phase, kinds in (("stage-weights", ("weights",)), ("bundle", ("bundle",))):
            with phases.run(phase) as out:
                for r in [r for r in plan["requests"] if r["kind"] in kinds]:
                    kind, q = r["kind"], r["request"]
                    ledger.append(
                        "blob",
                        bucket=q["Bucket"],
                        prefix=q.get("Prefix") or q["Key"],
                        content_hash=q.get("Revision") or q["Sha256"],
                        role=kind,
                    )
                    self.cloud.create("lease", q["Lease"])
                    step = blob_step(kind, r["action"], lambda r=r: self.cloud.exists(r["kind"], r["name"]))
                    if step == UPLOAD:
                        self.cloud.create(kind, r["name"])
                    out["reused"] = step != UPLOAD
        with phases.run("ready") as out:
            out["seconds"] = 0.0
        return {"command": "deploy", "deployment": plan["deployment"], "instance_type": plan["instance_type"]}


class IdleTarget(PlannedTarget):
    """A SageMaker stand-in for `gpubox idle on|off`: the plan's requests are the real pure render (idle.idle_requests)
    and its apply runs the idle phase and returns idle.outcome, the result idle.run returns, with no AWS call."""

    def __init__(self, verb: str):
        super().__init__()
        self.verb = verb

    def config_for(self, command, deployment):
        from gpubox.config import AppConfig

        return AppConfig(deployment, "x", "", "", "", TargetName.SAGEMAKER, "us-east-1", idle=self.verb)

    def plan(self, ctx):
        from gpubox.targets.sagemaker import idle

        on = ctx.app.idle == "on"
        reqs = idle.idle_requests(
            ctx.app.deployment, on=on, bounds=(0, 1), warm_s=14400 if on else None, window_made=()
        )
        return target_plan(requests=reqs, wake="start", warm_s=14400 if on else None)

    def apply(self, plan, approval, emit):
        from gpubox.phases import Phases
        from gpubox.targets.sagemaker import idle

        lo, hi = ScalingBounds.from_requests(plan["requests"])
        with Phases(emit).run("idle") as out:
            out.update(min_copies=lo, max_copies=hi)
        return idle.outcome(plan, lo, hi)


class TrainStandIn(PlannedTarget):
    """A sagemaker-training stand-in (M1c Task 7): it plans the indexed app's real code and dataset (bundle.build,
    dataset.scan) and the real requests (tests.harness.helpers.train_requests) on a stack's sample values, and its apply
    emits create-training-job and returns a train apply's result (Task 8's shape). No AWS, no Hub."""

    name = "sagemaker-training"

    def config_for(self, command, deployment):
        from gpubox.targets.sagemaker import train

        return train.TrainingTarget().config_for(command, deployment)  # `train`: the indexed app's gpubox.toml

    def plan(self, ctx):
        from gpubox import config, instances
        from gpubox.ship import bundle as bundles, dataset
        from tests.harness.helpers import train_requests

        self.renders += 1
        cfg, t = ctx.app, ctx.app.train
        where = state.indexed_app_dir(cfg.deployment, ctx.app_dir)
        ds, _ = dataset.scan(where / t.data, t.test)
        it = cfg.instance_type or instances.DEFAULT_TRAINING
        reqs = train_requests(cfg, ds, bundles.build(where / config.code_of(cfg).dir))
        return target_plan(
            requests=reqs, instance_type=it, price_per_hour=instances.price(it, "us-east-1", training=True)
        )

    def apply(self, plan, approval, emit):
        from gpubox.card.cost import plan_cost, training_of
        from gpubox.phases import Phases

        with Phases(emit).run("create-training-job") as out:
            out["instance_type"] = plan["instance_type"]
        t = training_of(plan["requests"]) or {}
        job = next(r["name"] for r in plan["requests"] if r["kind"] == "training-job")
        return {
            "command": "train",
            "deployment": plan["deployment"],
            "job": job,
            "instance_type": plan["instance_type"],
            "spot": t["spot"],
            "max_usd": plan_cost(plan, plan["requests"])["max_usd"],
        }


class BedrockStandIn(PlannedTarget):
    """A bedrock stand-in (M2a Task 6): it plans from Task 5's pure parts (the one request, the capped smoke, the chat
    contract) with the spike's (g) token rates, in the hero's account. No AWS call."""

    name = "bedrock"

    def config_for(self, command, deployment):
        from gpubox.targets.bedrock.target import BedrockTarget

        return BedrockTarget().config_for(command, deployment)

    def plan(self, ctx):
        from gpubox.invoke import bedrock
        from gpubox.targets.bedrock import target as bt

        self.renders += 1
        src = "arn:aws:bedrock:us-east-1::foundation-model/vendor.model-a-v1:0"
        price = {"input_per_1k": 0.00007, "output_per_1k": 0.0003, "source": "AWS Pricing API", "as_of": "2026-09-15"}
        return target_plan(
            requests=bt.requests_for(ctx.app, source=src, live=False, deployed_model=""),
            instance_type=None,
            smoke=bt.smoke(),
            token_price=price,
            contract=bedrock.contract_for(ctx.app.model).to_dict(),
        )


def file_plan(*, dep: str = DEP, command: str = "deploy", instance_type: str | None = None, now=None) -> dict:
    """A plan of the registered stand-in (a PlannedTarget), filed as the gate files it: the deployment indexed (when it
    isn't yet), its plan made by make_plan, its record written by write_pending. Returns the record."""
    from gpubox import consent, state, targets
    from gpubox.config import UserConfig

    if state.get_deployment(dep) is None:
        state.put_deployment(dep, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    cfg = targets.config_for(command, dep)
    cfg.instance_type = instance_type
    return consent.write_pending(targets.make_plan(command, cfg, UserConfig.load(), region="us-east-1"), now)


class LocalCloud:
    """A cloud of local files, one per resource (its kind and name in the file name), so a target can make and remove
    resources with no AWS. What it holds is what exists."""

    def __init__(self, root):
        from pathlib import Path

        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, kind: str, name: str):
        from urllib.parse import quote

        return self.root / f"{kind}={quote(name, safe='')}"

    def create(self, kind: str, name: str) -> None:
        self._path(kind, name).write_text(name)

    def exists(self, kind: str, name: str) -> bool:
        return self._path(kind, name).exists()

    def delete(self, kind: str, name: str) -> bool:
        try:
            self._path(kind, name).unlink()
        except FileNotFoundError:
            return False
        return True

    def live(self) -> set[tuple[str, str]]:
        from urllib.parse import unquote

        return {(p.name.split("=", 1)[0], unquote(p.name.split("=", 1)[1])) for p in self.root.iterdir()}

    def blobs(self) -> set[tuple[str, str]]:
        """The weights prefixes and bundles it holds (SharedBlobsTarget's), leases aside."""
        return {(k, n) for k, n in self.live() if k in BLOB_KINDS}


def deploy_steps(dep: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """A hero deploy's resources by the phase that makes them (as tests.harness.helpers.deployed names them)."""
    from gpubox.targets.sagemaker.render import ResourceNames

    n = ResourceNames.of(dep)
    return [
        ("create-model", [("model", f"gpubox-{dep}-0a1b2c3d")]),
        ("create-endpoint-config", [("endpoint-config", f"gpubox-{dep}-1b2c3d4e")]),
        ("create-endpoint", [("endpoint", n.endpoint)]),
        ("create-ic", [("inference-component", n.ic)]),
        (
            "scaling-armed",
            [
                ("scalable-target", n.resource_id),
                ("scaling-policy", n.tt_policy),
                ("scaling-policy", n.wake_policy),
                ("alarm", n.alarm),
            ],
        ),
    ]


STOP_BILLING_KINDS = ("alarm", "scaling-policy", "scalable-target")


class RecordsTarget(BundleTarget):
    """A stand-in SageMaker target whose apply and teardown write gpubox's records as the SageMaker ones do, through
    the same code: LedgeredWriter.record_plan, plan.json, the index's account, region and state, the ledger's intent before
    each create and `created` after it (a resume adopts an intent whose resource exists), Phases and emit_state, and
    for down the receipt (receipt.compute and settle, teardown's own read of the receipt). Its cloud is a folder of
    local files (LocalCloud): no AWS. Its down is planned by the real plan_down, from the ledger alone, and deletes
    what that plan names. `kill_after`: the process SIGKILLs itself once it has made the n-th resource, before that
    resource's `created` line (a deploy killed mid-create). `pace`: seconds it waits after each resource, so a test
    can watch each write land."""

    def __init__(self, cloud: LocalCloud, *, kill_after: int | None = None, pace: float = 0.0):
        self.cloud, self.kill_after, self.pace, self.made = cloud, kill_after, pace, 0

    def plan(self, ctx):
        if ctx.command == "down":
            from gpubox.targets.sagemaker.lifecycle import plan_down

            return plan_down(ctx)
        return super().plan(ctx)

    def apply(self, plan, approval, emit):
        import os
        import signal

        from gpubox import state
        from gpubox.ledger import Ledger
        from gpubox.phases import Phases, emit_state
        from gpubox.targets.sagemaker.writer import LedgeredWriter

        dep = plan["deployment"]
        ledger = Ledger(state.ledger_path(dep))
        LedgeredWriter(None, ledger).record_plan(plan)
        state.atomic_write_json(state.plan_path(dep), plan)
        state.update_deployment(dep, account=plan["account"], region=plan["region"], state="deploying")
        phases = Phases(emit)
        for phase, made in deploy_steps(dep):
            with phases.run(phase) as out:
                reused = 0
                for kind, name in made:
                    cur = ledger.replay().resources.get((kind, name))
                    if cur is not None and cur.status == "created":
                        reused += 1
                        continue
                    if cur is None or cur.status != "intent":
                        ledger.append("intent", resource_kind=kind, name=name)
                    if not self.cloud.exists(kind, name):  # an intent whose create a killed run made is adopted
                        self.cloud.create(kind, name)
                        self.made += 1
                        if self.made == self.kill_after:
                            os.kill(os.getpid(), signal.SIGKILL)
                    ledger.append("created", resource_kind=kind, name=name)
                    time.sleep(self.pace)
                out["reused"] = reused == len(made)
        state.update_deployment(dep, state="serving")
        emit_state(emit, dep, "serving")
        with phases.run("ready") as out:
            out["seconds"] = 0.0
        return {"command": "deploy", "deployment": dep, "instance_type": plan["instance_type"]}

    def teardown(self, plan, approval, emit):
        from gpubox import state
        from gpubox.ledger import Ledger
        from gpubox.phases import Phases
        from gpubox.targets.sagemaker import receipt
        from gpubox.targets.sagemaker.teardown import existing_receipt

        dep = plan["deployment"]
        ledger = Ledger(state.ledger_path(dep))
        ledger.append("plan", plan_hash=plan["plan_hash"], command="down")
        state.atomic_write_json(state.plan_path(dep), plan)
        phases, removed = Phases(emit), []
        live = {(r.resource_kind, r.name) for r in ledger.replay().live()}

        def gone(r: dict) -> None:
            key = (r["kind"], r["name"])
            if self.cloud.delete(*key):
                removed.append({"kind": key[0], "name": key[1]})
            if key in live:
                ledger.append("deleted", resource_kind=key[0], name=key[1])

        with phases.run("down-stop-billing") as out:
            for r in [r for r in plan["requests"] if r["kind"] in STOP_BILLING_KINDS]:
                gone(r)
            out["deleted"] = len(removed)
        with phases.run("down-delete") as out:
            for r in [r for r in plan["requests"] if r["kind"] not in STOP_BILLING_KINDS]:
                gone(r)
            out["deleted"] = len(removed)
        with phases.run("down-sweep") as out:
            left = [{"kind": k, "name": n} for k, n in sorted(self.cloud.live())]
            out["leftovers"] = len(left)
        rec = receipt.compute(
            dep,
            ledger.records(),
            plan["price_per_hour"],
            instance_type=plan.get("instance_type"),
            deleted=removed,
            kept=[],
            leftovers=left,
            warnings=[],
        )
        rec, write = receipt.settle(rec, existing_receipt(dep))
        if write:
            state.atomic_write_json(state.receipt_path(dep), rec)
        with phases.run("receipt") as out:
            out["leftovers"] = len(left)
        state.update_deployment(dep, state="deleted")
        return {"command": "down", "deployment": dep, "receipt": rec}
