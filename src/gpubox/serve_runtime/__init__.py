"""gpubox's contract runtime (task-endpoints study 6.2): the route grammar, the contract, error envelopes and the Ray
request path. gpubox imports it as `gpubox.serve_runtime`; `gpubox init` copies it into Ray apps as `app/gpubox_serve/`,
so every module uses relative imports and needs only the standard library, starlette and jsonschema (with referencing,
its own dependency), and numpy, Pillow, soundfile and scipy where a route decodes media, and torch where the app has it
(all in the pinned Ray images, docs/spikes/ds/a-freeze-ray-cpu.json and -cuda.json; those five imported only when
used). The vendored request schemas go with it as `app/gpubox_serve/schemas/`, the one folder its validate module
reads there."""

RUNTIME_VERSION = "1"


def weights_of(name: str) -> str:
    """The folder of gpubox.toml's [weights.<name>] repo, as the deployment staged it (GPUBOX_WEIGHTS_OF), with code
    its auto_map names in another repo made local (remote_code.local_weights); KeyError naming the ones there for any
    other name."""
    import json
    import os

    from .remote_code import local_weights

    found = json.loads(os.environ.get("GPUBOX_WEIGHTS_OF") or "{}")
    if name not in found:
        raise KeyError(f"gpubox.toml has no [weights.{name}]; it has: {', '.join(sorted(found)) or 'none'}")
    return local_weights(found[name])
