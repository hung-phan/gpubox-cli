"""The read model of what is deployed: the last approved plan's carried fields (plan.json) and the replayed ledger.
Nothing is cached: each read goes to plan.json or the ledger, as a plan or a call reads them at that moment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gpubox import state
from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import GENERIC_SMOKE, Defaults, json_bytes, smoke_request
from gpubox.ledger import Ledger, LedgerState
from gpubox.serve_runtime import routes
from gpubox.serve_runtime.contract import Contract, RouteSpec
from gpubox.templates.playground import read_playground, validate_playground

# `task` is a hint, not hashed: carried so stop and start plans say what is deployed. `contract` is hashed: the routes
# the /r/ proxy, gpubox invoke and the UI send to (Task 8).
DEPLOYED = (
    "model",
    "revision",
    "template",
    "task",
    "instance_type",
    "price_per_hour",
    "smoke",
    "contract",
    "idle_after_s",
    "models",
)

SLOT_BOUNDS = "bounds:m{}"  # F2: the ledger setting of a [models] slot's own [min, max] copies; null: the main's


@dataclass(frozen=True)
class LedgerView:
    """The reads of a replayed ledger's header and settings that plans, applies and status share. A setting that
    isn't recorded (a ledger from before it was) reads as its default; presence, not a null, decides."""

    st: LedgerState

    @property
    def per_instance(self) -> int:
        """The copies an instance runs as the last applied deploy recorded them (apply.arm_scaling), else 1: a ledger
        from before fill the node."""
        return max(1, int(self.st.settings.get("per_instance", 1)))

    def bounds(self, slot: int | None = None) -> tuple[int, int]:
        """The deployment's (min, max) copies as its last applied deploy or idle verb set them (apply.arm_scaling and
        idle.run record them), else (MIN_COPIES, MAX_COPIES): a ledger from before M1b. A [models] slot with its own
        `scale` has its own (apply.record_bounds, F2); any other slot has the main model's."""
        from gpubox.targets.sagemaker import render  # imports botocore, which the CLI and UI import without

        s = self.st.settings
        own = s.get(SLOT_BOUNDS.format(slot)) if slot else None
        if isinstance(own, list) and len(own) == 2:
            return int(own[0]), int(own[1])
        return int(s.get("min_copies", render.MIN_COPIES)), int(s.get("max_copies", render.MAX_COPIES))

    def has_own_bounds(self, slot: int | None) -> bool:
        """Whether a [models] slot records its own [min, max] copies (F2), not the main model's."""
        return isinstance(self.st.settings.get(SLOT_BOUNDS.format(slot)), list)

    def own_floors(self) -> list:
        """The min copies of every [models] slot that records its own bounds (F2)."""
        prefix = SLOT_BOUNDS.format("")
        return [v[0] for k, v in self.st.settings.items() if k.startswith(prefix) and isinstance(v, list)]

    def applied_floor(self) -> int | None:
        """The min copies the ledger records as applied, while it also records a hold (LedgerState.holds): the live
        MinCapacity may then be the hold's 1, not the deployment's floor (Task 17A review I2), so an update in place
        puts back this one if SageMaker keeps the old version. None with no hold recorded: the live MinCapacity is the
        floor."""
        return self.bounds()[0] if self.st.holds() else None

    def check_identity(self, account: str, region: str) -> None:
        """Final review item 5: a deployment lives in the account and region its ledger header records. While anything
        it recorded still stands, a deploy from another account or region is refused, since its creates would go to the
        new account under the old header and Describe's "not found" there would mark the old account's resources
        deleted. A complete `down` ends the generation (LedgeredWriter.record_plan), and then any account may deploy it. No raw
        IDs here: `plan` shows the profile's account, and `gpubox down --plan` the deployment's."""
        h = self.st.header
        if h is None or not self.st.live() or (h.get("account"), h.get("region")) == (account, region):
            return
        raise GpuboxError(
            "preflight",
            "identity-mismatch",
            "the account in your profile (or its region) isn't the account this deployment lives in, and resources it "
            "made there still stand",
            "run `gpubox config set aws.profile <profile>` (and aws.region) to switch back to the account this "
            "deployment lives in (gpubox down --plan shows it) and deploy there, or run gpubox down there first; to "
            "deploy into the account in your profile instead, gpubox init a new deployment",
        )


@dataclass(frozen=True)
class DeployedRecord:
    """What a deployment was last deployed with, read from plan.json and its ledger, never from gpubox.toml."""

    deployment: str

    def ledger(self) -> LedgerState:
        """The replayed ledger; one with no header is refused: nothing is in the cloud."""
        st = Ledger(state.ledger_path(self.deployment)).replay()
        if st.header is None:
            raise GpuboxError(
                "preflight",
                "not-deployed",
                f"{self.deployment} has nothing in the cloud",
                "nothing to change; deploy it first (gpubox deploy)",
            )
        return st

    def refuse_if_deleted(self) -> None:
        """`invoke` never calls a deployment that `down` took away (it would only fail in the cloud)."""
        if (state.get_deployment(self.deployment) or {}).get("state") == "deleted":
            raise GpuboxError(
                "preflight",
                "not-deployed",
                f"{self.deployment} was taken down (gpubox down)",
                "deploy it again (gpubox deploy)",
            )

    def facts(self) -> dict:
        """What the deployment was last deployed with. plan.json holds the last approved plan of any command; a stop,
        start or down plan is planned from these fields (deployed_config) and carries them forward, so only they are
        read, never a plan's command or requests (after `down` it's the down plan, whose requests are deletes)."""
        last = state.last_plan(self.deployment) or {}
        return {k: last[k] for k in DEPLOYED if k in last}

    def contract(self) -> Contract:
        """The contract of what is deployed (the last approved plan's, carried through stop and start), never
        gpubox.toml's. A deployment from before plans carried one is a custom Ray app: /predict and its smoke's route
        (a route the grammar refuses adds none)."""
        facts = self.facts()
        if facts.get("contract"):
            return Contract.from_dict(facts["contract"])
        raw = routes.route_of((facts.get("smoke") or {}).get("custom_attributes"))
        try:
            extra = (routes.normalize(raw),) if raw else ()
        except routes.RouteError:
            extra = ()
        return catalog.load().contract("custom", "ray", deployment=self.deployment, extra_routes=extra)

    def route(self, custom_attributes: str | None, contract: Contract | None = None) -> RouteSpec:
        """A route= outside what is deployed is refused before any AWS call, so an edited gpubox.toml's [invoke],
        --route or the page's attributes never reach another path of the container (vLLM's own admin and /metrics
        routes among them: R60). TEI takes no route=. A proxy-only route (D1) is served by gpubox ui's /r/ only,
        translated. So is a string AWS's vLLM image would read another route from than gpubox does (I2:
        `xroute=/metrics`, route= twice). Returns the route the call goes to: the one route= names, else the primary.
        `contract`: the deployed contract the caller has read already (one read decides both the check and the route;
        Task 17 review N2)."""
        why = routes.ambiguous(custom_attributes)
        if why:
            raise GpuboxError(
                "invoke",
                "bad-request",
                f"AWS's route reader and gpubox's read the custom attributes' route= apart: {why}",
                "write route=<path> once, first or after a ',' (gpubox writes route=<path>,<other attributes>)",
            )
        raw = routes.route_of(custom_attributes)
        try:
            path = routes.normalize(raw) if raw is not None else None
        except routes.RouteError as e:
            raise GpuboxError(
                "invoke", "bad-request", e.detail, "fix route= in [invoke] custom_attributes or --route"
            ) from e
        if contract is None:
            contract = self.contract()
        if path is None:
            return contract.primary
        spec = contract.route(path)
        if contract.engine == "tei" or spec is None or spec.proxy_only:
            sent = [r.path for r in contract.routes if not r.proxy_only]
            known = "none (TEI takes no route=)" if contract.engine == "tei" else ", ".join(sent)
            raise GpuboxError(
                "invoke",
                "unknown-route",
                f"{path} isn't a route of what is deployed; its routes: {known}",
                "fix [invoke] custom_attributes or --route, or deploy the edited gpubox.toml",
            )
        return spec

    def smoke(self) -> dict:
        """The smoke request a start of what is deployed sends, which it carries forward like its instance type. A
        deploy from before plans carried one (2026-10-13) recorded none: start then sends what the indexed app dir's
        own playground.json says (every older init wrote one: its route and first example), or the generic `{}`. A
        project writes that file (merge review M2, C1), so a view that isn't usable as it is (it doesn't read or match
        gpubox's schema, its examples aren't a non-empty list, its headers don't pass check_headers) is the generic
        smoke, whatever it is: nothing there stops a start's plan. gpubox.toml is never read here, so a moved, deleted
        or broken one changes no start plan (spec 8.3). A stop sends nothing and never reads the app dir
        (plan_lifecycle)."""
        facts = self.facts()
        if "smoke" in facts:
            return facts["smoke"]
        where = (state.get_deployment(self.deployment) or {}).get("app_dir")
        try:
            return _view_smoke(Path(where)) if where else GENERIC_SMOKE
        except Exception:  # whatever the project wrote there: the generic smoke, never a failed plan (M2)
            return GENERIC_SMOKE

    def ceiling(self) -> int | None:
        """The live endpoint config's MaxInstanceCount as the ledger recorded it (apply.arm_scaling's
        instance_ceiling), when the ledger says the endpoint exists; None for a first deploy or one after `down` (a new
        endpoint config)."""
        from gpubox.targets.sagemaker import render  # imports botocore, which the CLI and UI import without

        st = Ledger(state.ledger_path(self.deployment)).replay()
        # not an intent: it may not exist
        made = {(r.resource_kind, r.name) for r in st.live() if r.status == "created"}
        if not {("endpoint", render.ResourceNames.of(self.deployment, s).endpoint) for s in (None, 0)} & made:  # part D
            return None
        value = st.settings.get("instance_ceiling")
        return int(value) if value is not None else None


def _view_smoke(where: Path) -> dict:
    """An older app's own smoke request, from its playground.json: its route and first example, checked as a deploy
    checks them (the route grammar, check_headers), its `route=` written by the grammar's writer (with_route)."""
    from gpubox.invoke.request import check_headers  # invoke.sagemaker reads this module at call time

    pg = read_playground(where)
    if pg is None:
        return GENERIC_SMOKE
    validate_playground(pg)
    route, examples = pg.get("route"), pg.get("examples")
    if not (isinstance(examples, list) and examples):
        return GENERIC_SMOKE
    d = Defaults(custom_attributes=routes.with_route(route) if route else None, example=json_bytes(examples[0]))
    check_headers(d.content_type, d.custom_attributes, d.accept)
    return smoke_request(d)
