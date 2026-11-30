"""Verify CLI aliases and Core fields needed by GLM-4-9B on this installed build."""
import argparse
from dataclasses import fields
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.models.gpt import GPTModel

field_by_name = {f.name: f for f in fields(TransformerConfig)}
epsilon_meta = field_by_name["layernorm_epsilon"].metadata["argparse_meta"]
assert "--norm-epsilon" in epsilon_meta["arg_names"]
assert "rotary_interleaved" in field_by_name
parser = argparse.ArgumentParser()
parser.add_argument(*epsilon_meta["arg_names"], dest="layernorm_epsilon", type=float)
parser.add_argument("--rotary-interleaved", action="store_true")
ns = parser.parse_args(["--norm-epsilon", "1.5625e-7", "--rotary-interleaved"])
config = TransformerConfig(
    num_layers=2, hidden_size=16, ffn_hidden_size=32, num_attention_heads=4,
    num_query_groups=2, kv_channels=4, layernorm_epsilon=ns.layernorm_epsilon,
    rotary_interleaved=ns.rotary_interleaved, normalization="RMSNorm",
    add_qkv_bias=True, add_bias_linear=False, gated_linear_unit=True,
    apply_query_key_layer_scaling=True, attention_softmax_in_fp32=True,
)
assert config.layernorm_epsilon == 1.5625e-7
assert config.rotary_interleaved is True
assert config.apply_query_key_layer_scaling and config.attention_softmax_in_fp32
assert config.add_qkv_bias and not config.add_bias_linear and config.gated_linear_unit
assert "rotary_percent" in GPTModel.__init__.__annotations__ or "rotary_percent" in __import__("inspect").signature(GPTModel).parameters
print("GLM4_9B_RUNTIME_CONFIG_OK", config.layernorm_epsilon, config.rotary_interleaved)
