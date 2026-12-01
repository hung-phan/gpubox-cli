"""Part D's consent: a [models] plan's card has one line per model (its engine, its GPUs out of the instance's) and
one line of the whole instance's rate split by GPUs; a single-model card has neither, and per_of reads a [models]
plan as one copy an instance. Placeholders only (123456789012)."""

from gpubox import plan
from gpubox.card import cost as card_cost, view as card_view
from gpubox.config import AppConfig, TargetName
from gpubox.targets.base import TargetPlan

DEP = "chat-a1b2c3"
PRICE = {"usd": 32.0, "source": "list", "as_of": "2026-11-04"}


def _ic(name: str, gpus: int) -> dict:
    spec = {"ComputeResourceRequirements": {"NumberOfAcceleratorDevicesRequired": gpus}}
    return {
        "kind": "inference-component",
        "name": name,
        "action": "create",
        "api": "sagemaker:CreateInferenceComponent",
        "request": {"InferenceComponentName": name, "Specification": spec},
    }


def _card(models: list[dict], price=PRICE) -> str:
    reqs = [_ic(f"gpubox-{DEP}-m0", 4), _ic(f"gpubox-{DEP}-m1", 1)] if models else [_ic(f"gpubox-{DEP}", 4)]
    app = AppConfig(
        deployment=DEP,
        app="chat",
        model="org/m",
        revision="",
        template="",
        target=TargetName.SAGEMAKER,
        region="us-east-1",
    )
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=reqs,
        instance_type="ml.p4d.24xlarge",
        price_per_hour=price,
        idle_tail="unknown",
        contract={"task": "chat", "engine": "vllm", "routes": []},
        models=models,
    )
    lines, _ = card_view.card_lines(plan.build_plan(command="deploy", app=app, revision_sha="", tp=tp), None)
    return "\n".join(lines)


MODELS = [
    {
        "name": "embed",
        "slot": 1,
        "model": "org/e",
        "revision": "0" * 40,
        "engine": "tei",
        "gpus": 1,
        "ic": f"gpubox-{DEP}-m1",
    }
]


def test_a_models_card_has_a_line_per_model_and_the_instance_split_by_gpus():
    text = _card(MODELS)
    assert "  model:     main: vllm, 4 of 8 GPUs" in text
    assert "  model:     embed: tei, 1 of 8 GPUs" in text
    assert "  shares:    instance billed whole $32.0/h: main $16.000/h, embed $4.000/h, unused $12.000/h" in text
    assert "rate unknown" in _card(MODELS, price="unknown")


def test_a_single_model_card_has_no_model_lines_and_per_of_reads_models_as_one():
    assert "  model:  " not in _card([]) and "shares:" not in _card([])
    assert card_cost.per_of({"per_instance": 8, "instance_type": "ml.p4d.24xlarge", "models": MODELS}) == 1
    assert card_cost.per_of({"per_instance": 8, "instance_type": "ml.p4d.24xlarge"}) == 8


def test_a_models_plan_text_has_a_line_per_extra_model_and_one_copy_in_its_layout():
    from gpubox.cli.lifecycle import _plan_lines

    lay = {"copies": 2, "gpus": 4, "why": "fits", "measured": True, "close": [{"copies": 1, "gpus": 8}]}
    eng = {
        "family": "vllm",
        "version": "0.1",
        "accelerator": "gpu",
        "network": "isolated",
        "layout": lay,
        "gpus": {"reserved": 4, "instance": 8},
    }

    def text(models: list[dict]) -> str:
        app = AppConfig(
            deployment=DEP,
            app="chat",
            model="org/m",
            revision="",
            template="",
            target=TargetName.SAGEMAKER,
            region="us-east-1",
        )
        tp = TargetPlan(
            target_fields={"account": "123456789012", "region": "us-east-1"},
            requests=[],
            instance_type="ml.p4d.24xlarge",
            price_per_hour=PRICE,
            idle_tail="unknown",
            engine=eng,
            models=models,
        )
        return (
            "\n".join(_plan_lines(plan.public_view(plan.build_plan(command="deploy", app=app, revision_sha="", tp=tp))))
            + "\n"
        )

    multi = text([{**MODELS[0], "smoke": {"method": "POST", "path": "/embed", "body": {}}}])
    assert "  model:    embed: org/e, tei, 1 of 8 GPUs" in multi
    assert "layout:   1 copy x 4 GPUs: fits\n" in multi
    single = text([])
    assert (
        "model:" not in single and "layout:   2 copies x 4 GPUs: fits; close: 1 copy x 8 GPUs (set gpus = 8)" in single
    )
