#!/usr/bin/env python3
"""Offline contract test for the random-init GLM-4-9B training recipe."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
cfg = json.loads((ROOT / "examples/GLM/glm4_9b_pretrain_config.json").read_text())
script = (ROOT / "examples/GLM/train_glm4_9B.sh").read_text()

expected = {
    "model_type": "chatglm",
    "num_layers": 40,
    "hidden_size": 4096,
    "ffn_hidden_size": 13696,
    "num_attention_heads": 32,
    "num_query_groups": 2,
    "kv_channels": 128,
    "add_qkv_bias": True,
    "add_bias_linear": False,
    "apply_query_key_layer_scaling": True,
    "attention_softmax_in_fp32": True,
    "normalization": "RMSNorm",
    "norm_epsilon": 1.5625e-7,
    "position_embedding_type": "rope",
    "rotary_base": 10000,
    "rotary_percent": 0.5,
    "rotary_interleaved": True,
    "seq_length": 8192,
    "tie_word_embeddings": False,
    "tokenizer_vocab_size": 151343,
    "padded_vocab_size": 151552,
    "tokenizer_eos_id": 151329,
}
for key, value in expected.items():
    assert cfg[key] == value, (key, cfg[key], value)

# GLM MQA uses Q=[hidden], K/V=[groups * kv_channels], and SwiGLU doubles FC1.
q_width = cfg["num_attention_heads"] * cfg["kv_channels"]
kv_width = cfg["num_query_groups"] * cfg["kv_channels"]
assert (q_width, kv_width, kv_width) == (4096, 256, 256)
assert q_width + 2 * kv_width == 4608
assert cfg["ffn_hidden_size"] * 2 == 27392
assert cfg["kv_channels"] // 2 == 64  # partial RoPE: half of each head

required_flags = [
    "--num-layers 40", "--hidden-size 4096", "--ffn-hidden-size 13696",
    "--num-attention-heads 32", "--group-query-attention", "--num-query-groups 2",
    "--add-qkv-bias", "--disable-bias-linear", "--apply-query-key-layer-scaling",
    "--attention-softmax-in-fp32", "--norm-epsilon 1.5625e-7", "--swiglu",
    "--rotary-base 10000", "--rotary-percent 0.5", "--rotary-interleaved",
    "--untie-embeddings-and-output-weights", "--trust-remote-code", "CUDA_DEVICE_MAX_CONNECTIONS=1", "NVTE_APPLY_QK_LAYER_SCALING=1",
]
missing = [flag for flag in required_flags if flag not in script]
assert not missing, f"training script is missing flags: {missing}"

# Megatron pads vocab to a multiple of make_vocab_size_divisible_by * TP size.
for tp in (1, 2, 4, 8):
    multiple = 256 * tp
    padded = math.ceil(cfg["tokenizer_vocab_size"] / multiple) * multiple
    assert padded == cfg["padded_vocab_size"], (tp, padded)
assert "GLM4_RESUME_CHECKPOINT" in script and "--skip-train" in script
assert "--finetune" not in script
assert 'RESUME_ARGS=(--load "$GLM4_RESUME_CHECKPOINT" --no-load-optim --no-load-rng --skip-train)' in script
print("GLM4_9B_CONFIG_CONTRACT_OK")
