"""init's text after its first line: what to edit, the instance hint with its rate, and the next commands."""

from __future__ import annotations

import shlex

from gpubox import instances
from gpubox.config import TargetName
from gpubox.scaffold.choice import unfit_reason
from gpubox.templates.render import is_task_app


def rate(t: str, region: str) -> str:
    """The hint's "$x/h" for `t`, or "an unknown rate" for a type the region has no rate for."""
    region = instances.hint_region(region)
    return f"${instances.price(t, region)['usd']}/h" if instances.offered(t, region) else "an unknown rate"


def hint(doc: dict, region: str = instances.HINT_REGION) -> str:
    """One line: the task init chose and its engine, and the SageMaker type plan picks for it with its rate (a hint;
    instance_type, or [scale] goal, decides), or the type --instance-type named, which plan uses."""
    kind = f"task {doc['task']}" if doc["task"] else "task unknown (the Hub gives this model no pipeline_tag)"
    named = doc.get("instance_type")
    if named:
        return (
            f"Hint: {kind} on {doc['engine'] or 'Ray'}; plan uses {named} "
            f"({rate(named, region)} while a copy runs), the instance_type "
            "gpubox.toml records. Edit it, or remove it to let plan choose."
        )
    pool = instances.picks(doc["accelerator"])
    first = next((t for t in pool if instances.offered(t, instances.hint_region(region))), pool[0])
    return (
        f"Hint: {kind} on {doc['engine'] or 'Ray'}; plan picks a {doc['accelerator'].upper()} instance ({first}, "
        f"{rate(first, region)} while a copy runs) for it. Set instance_type, or "
        "[scale] goal, in gpubox.toml to choose another."
    )


def task_app_doc(doc: dict) -> bool:
    """Whether init wrote a Ray catalog task's app on the contract runtime (render_task_app) for this init doc."""
    return doc["engine"] == "ray" and doc["target"] == TargetName.SAGEMAKER and is_task_app(doc["task"] or "")


def init_lines(doc: dict, region: str = instances.HINT_REGION) -> list[str]:
    """init's text after its first line: what to edit (or that nothing needs it), the hint, the proposed
    [engine_args], and the next commands."""
    where = shlex.quote(doc["app_dir"])  # --dir, so the commands work from the directory init ran in
    what = f"to load and call {doc['model']}" if doc["model"] else "for your own code"
    unfit = unfit_reason(doc.get("warnings", ()))
    refused = next((w["code"] for w in doc.get("warnings", ()) if w.get("refused")), None)  # init_choice's _refusal
    if doc.get("image"):
        edit = "Nothing to write: your image serves."
    elif doc["edit"] and unfit:  # a task app whose default can't load this model: the reason is the warning's
        edit = f"Edit {' and '.join(doc['edit'])} {what}: {unfit}."
    elif doc["edit"]:
        edit = f"Edit {' and '.join(doc['edit'])} {what}; edit examples/request.json to match."
    elif refused:  # the files are written, but serving them as they are fails plan
        edit = (
            f"gpubox plan refuses {doc['model']} as it is ({refused}): the {refused} warning below says the fix. "
            f"{where} holds only this refused scaffold: run init again with --dir <new dir>, or delete it first."
        )
    elif task_app_doc(doc):
        edit = (
            f"Nothing to edit: the {doc['task']} contract runtime serves {doc['model']} "
            f"({', '.join(doc['routes'])}); app/deployment.py is a starting point to rewrite for this model "
            "(keep app/gpubox_serve/)."
        )
    else:
        ui = doc.get("ui_routes") or []  # served only by gpubox ui's /r/, translated (D1; review M9)
        also = f"; gpubox ui's /r/ also serves {', '.join(ui)}, translated" if ui else ""
        edit = (
            f"Nothing to edit: {doc['engine']} serves {doc['model']} with the {doc['task']} API "
            f"({', '.join(doc['routes'])}{also})."
        )
    proposed = [
        f"[engine_args] {k} = {v!r}: proposed from the engine's own list for this model type; plan and consent show it"
        for k, v in sorted(doc.get("engine_args", {}).items())
    ]
    return [
        edit,
        # SageMaker's types
        *(
            [hint(doc, region)]
            if doc["model"] and doc["target"] == TargetName.SAGEMAKER and not doc.get("image")
            else []
        ),
        *proposed,
        f"Next: gpubox plan --dir {where}",
        f"Then: gpubox deploy --dir {where}",
    ]
