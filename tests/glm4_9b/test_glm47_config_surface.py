#!/usr/bin/env python3
"""Verify this installed MCore exposes the MLA/MoE fields used by GLM-4.7-Flash."""
from megatron.core.transformer.transformer_config import MLATransformerConfig, TransformerConfig

required = {
    "multi_latent_attention", "q_lora_rank", "kv_lora_rank", "qk_head_dim",
    "qk_pos_emb_head_dim", "v_head_dim", "num_moe_experts", "moe_ffn_hidden_size",
    "moe_shared_expert_intermediate_size", "moe_router_topk",
    "moe_router_topk_scaling_factor", "moe_router_score_function",
    "moe_router_enable_expert_bias", "moe_router_bias_update_rate",
    "moe_layer_freq", "mtp_num_layers", "mtp_loss_scaling_factor",
}
available = set(TransformerConfig.__dataclass_fields__)
missing = required - available
mla_fields = set(MLATransformerConfig.__dataclass_fields__)
missing -= mla_fields
assert not missing, f"Installed Megatron Core lacks GLM-4.7 config fields: {sorted(missing)}"
config = MLATransformerConfig(
    num_layers=2, hidden_size=64, ffn_hidden_size=128, num_attention_heads=4,
    multi_latent_attention=True, q_lora_rank=16, kv_lora_rank=16,
    qk_head_dim=16, qk_pos_emb_head_dim=4, v_head_dim=16,
    num_moe_experts=4, moe_ffn_hidden_size=32, moe_shared_expert_intermediate_size=32,
    moe_router_topk=2, moe_router_topk_scaling_factor=1.8,
    moe_router_score_function="sigmoid", moe_router_enable_expert_bias=True,
    moe_router_bias_update_rate=1e-3, moe_layer_freq=[0, 1],
    mtp_num_layers=1, mtp_loss_scaling_factor=0.1,
)
assert config.multi_latent_attention and config.num_moe_experts == 4 and config.mtp_num_layers == 1
print("GLM47_MLA_MOE_CONFIG_OK fields=17 tiny_config=constructed")
