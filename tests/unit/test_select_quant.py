"""The quantization rules (contracts/select/quant.py): the method and scheme as vLLM reads them: pure."""

from gpubox.contracts.select import (
    quant_method,
    quant_scheme,
)
from tests.unit.test_select import ENCODER, FP4, LLM, VLM_ARCH, ct, encoder, pick, refusal, refused, repo, risky


def test_quantized_checkpoints_only_on_vllm():
    q = {**LLM, "quantization_config": {"quant_method": "awq"}}
    assert pick("chat", repo(q, tokenizer_config_dot_json={"chat_template": "x"})).engine == "vllm"
    three = {
        "architectures": ["XForSequenceClassification"],
        "model_type": ENCODER,
        "id2label": {"0": "a", "1": "b"},
        "quantization_config": {"quant_method": "gptq"},
    }
    err = refusal("text-classification", repo(three))
    assert err.code == "quantized-needs-vllm" and "unquantized" in err.fix
    emb = refusal("embeddings", encoder(config_dot_json={**three, "architectures": ["XModel"]}), engine="tei")
    assert emb.code == "quantized-needs-vllm" and "remove engine" in emb.fix  # vLLM serves the task
    made_up = {**LLM, "quantization_config": {"quant_method": "made-up"}}
    assert refused("chat", repo(made_up)) == "quantization-unsupported"
    # vLLM 0.31.1 has no bitsandbytes method (vllm/model_executor/layers/quantization in the pinned image)
    bnb = {**LLM, "quantization_config": {"quant_method": "bitsandbytes"}}
    assert refused("chat", repo(bnb)) == "quantization-unsupported"
    assert refused("chat", repo({**LLM, "quantization_config": "awq"})) == "quantization-unsupported"  # not a table
    vlm = {"architectures": [VLM_ARCH], "text_config": {"quantization_config": {"quant_method": "fp8"}}}
    assert quant_method(repo(vlm)) == "fp8"  # a multimodal config keeps it under text_config
    assert quant_method(repo(LLM)) == "" and quant_method(repo({**LLM, "quantization_config": {}})) == ""


def test_a_quantization_scheme_the_gpu_cant_run_is_refused():
    """I2, per the pinned vLLM 0.31.1: W4A4 FP4 (FP4 activations too) has native kernels on compute capability 10.0
    and later (vLLM's SM100 and SM120 CUTLASS FP4 kernels), and on the L4 vLLM would run it weight-only, which isn't
    its numerics; weight-only FP4 (W4A16) runs on Marlin
    from 7.5 (NVFP4, compressed_tensors_w4a4_nvfp4.py) or 8.0 (MXFP4, mxfp4.py), so it is the checkpoint's own."""
    w4a4 = repo({**LLM, "quantization_config": ct(FP4, FP4)}, chat_template_dot_jinja=b"x")
    err = refusal("chat", w4a4, instance_type="ml.g6.xlarge")  # named: the L4 can't; unnamed, the walk drops it
    assert err.code == "quantization-unsupported" and "10.0" in err.cause
    assert pick("chat", w4a4).engine == "vllm"  # the catalog has GPUs of 10.0 and more
    assert pick("chat", repo({**LLM, "quantization_config": ct({**FP4, "group_size": 16}, None)})).engine == "vllm"
    assert quant_scheme(repo({**LLM, "quantization_config": ct({**FP4, "group_size": 32}, None)})) == "w4a16-mxfp4"
    assert pick("chat", repo({**LLM, "quantization_config": {"quant_method": "mxfp4"}})).engine == "vllm"  # 8.0 <= 8.9
    for algo in ({"quant_algo": "NVFP4"}, {"quantization": {"quant_algo": "nvfp4"}}):
        assert (
            refused(
                "chat",
                repo({**LLM, "quantization_config": {"quant_method": "modelopt", **algo}}),
                instance_type="ml.g6.xlarge",
            )
            == "quantization-unsupported"
        )
    a16 = {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups": {"g": {"input_activations": None}}}
    assert quant_scheme(repo({**LLM, "quantization_config": a16})) == "w4a16-nvfp4"  # modelopt.py routes it W4A16
    w4a16 = {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4"}
    assert pick("chat", repo({**LLM, "quantization_config": w4a16})).engine == "vllm"
    mixed = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"layers.0": {"quant_algo": "FP8"}, "layers.1": {"quant_algo": "NVFP4"}},
    }
    assert quant_scheme(repo({**LLM, "quantization_config": mixed})) == "w4a4-fp4"
    int4 = ct({"num_bits": 4, "type": "int"}, None)
    assert pick("chat", repo({**LLM, "quantization_config": int4}, chat_template_dot_jinja=b"x")).engine == "vllm"
    odd = {"quant_method": "compressed-tensors", "config_groups": ["not", "a", "table"]}
    assert quant_scheme(repo({**LLM, "quantization_config": odd})) == ""  # an odd shape is no scheme, not a crash
    odd_mixed = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": ["x"]}
    assert quant_scheme(repo({**LLM, "quantization_config": odd_mixed})) == ""
    assert quant_scheme(repo(LLM)) == ""


def test_the_quantization_config_is_read_where_vllm_finds_it():
    """Re-review N2, transformers_utils/config.py get_config and model_arch_config_convertor.py
    _normalize_quantization_config: with no quantization_config in config.json, vLLM reads hf_quant_config.json
    (ModelOpt 0.29 and before), sets ModelOpt's method from producer.name and the algo, and else reads the older
    compression_config; it writes compressed_tensors as compressed-tensors."""
    legacy = {"producer": {"name": "modelopt", "version": "0.19.0"}, "quantization": {"quant_algo": "NVFP4"}}
    w4a4 = repo(LLM, hf_quant_config_dot_json=legacy, chat_template_dot_jinja=b"x")
    assert quant_method(w4a4) == "modelopt_fp4" and quant_scheme(w4a4) == "w4a4-fp4"
    err = refusal("chat", w4a4, instance_type="ml.g6.xlarge")
    assert err.code == "quantization-unsupported" and "10.0" in err.cause
    fp8 = repo(LLM, hf_quant_config_dot_json={**legacy, "quantization": {"quant_algo": "FP8"}})
    assert pick("chat", fp8).engine == "vllm" and quant_method(fp8) == "modelopt"
    odd = {**legacy, "quantization": {"quant_algo": "W4A16_NVFP4"}}  # vLLM raises "Unknown ModelOpt quant algo"
    assert refused("chat", repo(LLM, hf_quant_config_dot_json=odd)) == "quantization-unsupported"
    no_algo = {**legacy, "quantization": {}, "quant_method": "modelopt"}  # no algo: the config's own method
    assert quant_method(repo(LLM, hf_quant_config_dot_json=no_algo)) == "modelopt"
    older = {"quantization": {"modelopt_quant_config": {}, "quant_algo": "FP8"}}  # the legacy marker, no producer
    assert quant_method(repo(LLM, hf_quant_config_dot_json=older)) == "modelopt"
    own = repo({**LLM, "quantization_config": {"quant_method": "awq"}}, hf_quant_config_dot_json=legacy)
    assert quant_method(own) == "awq"  # config.json's own wins
    tensors = {"quant_method": "compressed_tensors", "config_groups": {"g": {"weights": FP4, "input_activations": FP4}}}
    assert quant_method(repo({**LLM, "compression_config": tensors})) == "compressed-tensors"
    assert refused("chat", repo({**LLM, "compression_config": tensors}), instance_type="ml.g6.xlarge") == (
        "quantization-unsupported"
    )
    assert quant_method(repo({**LLM, "quantization_config": {"quant_method": "compressed_tensors"}})) == (
        "compressed-tensors"
    )


def test_a_dtype_the_quantized_kernels_dont_take_is_refused():
    """Re-review 2 M-b: vLLM 0.31.1 refuses to start when [engine_args] dtype isn't one the method's kernels take
    (config/vllm.py, get_supported_act_dtypes); plan says so first."""
    awq = repo({**LLM, "quantization_config": {"quant_method": "awq"}}, chat_template_dot_jinja=b"x")
    err = refusal("chat", awq, engine_args={"dtype": "float32"}, **risky())
    assert err.code == "dtype-unsupported" and "awq" in err.cause and "float16" in err.cause
    assert pick("chat", awq, engine_args={"dtype": "bfloat16"}, **risky()).engine == "vllm"
    mxfp4 = repo({**LLM, "quantization_config": {"quant_method": "mxfp4"}}, chat_template_dot_jinja=b"x")
    assert refused("chat", mxfp4, engine_args={"dtype": "float16"}, **risky()) == "dtype-unsupported"
    tensors = repo({**LLM, "quantization_config": {"quant_method": "compressed-tensors"}}, chat_template_dot_jinja=b"x")
    assert pick("chat", tensors, engine_args={"dtype": "float32"}, **risky()).engine == "vllm"
    assert pick("chat", awq, engine_args={"dtype": "auto"}).engine == "vllm"  # auto: the kernels' own precision
