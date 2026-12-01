"""An EKS LLM's fixed inputs (M4b ruling 35), shared by the unit and k3d tiers: a small decoder's config.json as the
Hub API gives it, its staged weights, a chat selection, and the plan's pieces built from them."""

from __future__ import annotations

import json
from pathlib import Path

from gpubox.config import AppConfig, EksConfig, TargetName, UserConfig
from gpubox.contracts.select import Selection
from gpubox.detect.configs import parse
from gpubox.targets.base import PlanContext
from gpubox.targets.prepare import DeployPrepared

DEP, NS = "llm-a1b2c3", "team-a"
SHA = "f171d7baecaf37b5da5a3616d8833b9969753535"
G6 = {"node.kubernetes.io/instance-type": "g6.xlarge"}
# an architecture the ray-llm image's vLLM serves
SMALL = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 1024,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}
WEIGHTS = [("model.safetensors", 1_503_000_000)]
CHAT = Selection("chat", "vllm", "gpu", "r", "t")
FETCH = {"revision": SHA, "files": ["config.json", "model.safetensors"]}


def files(config: dict = SMALL):
    return parse({"config.json"}, {"config.json": json.dumps(config).encode()})


def cfg(selector: dict | None = None, *, context: str = "ctx", namespace: str = NS, **kw) -> AppConfig:
    eks = EksConfig(context, namespace, node_selector=dict(G6 if selector is None else selector))
    return AppConfig(DEP, "app", "org/m", SHA, "chat", TargetName.EKS, eks=eks, v=3, **kw)


def ctx_of(c: AppConfig) -> PlanContext:
    return PlanContext(command="deploy", app=c, user=UserConfig(), region=None, detection=None)


def prepared(sel: Selection = CHAT, config: dict = SMALL) -> DeployPrepared:
    return DeployPrepared(sel, files(config), Path(), {}, None, list(WEIGHTS), sum(n for _, n in WEIGHTS))
