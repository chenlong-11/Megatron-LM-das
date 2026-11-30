#!/usr/bin/env python3
"""Tiny GPU construction/forward/backward smoke for MCore MLA + MoE + MTP."""
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state, tensor_parallel
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.transformer_config import MLATransformerConfig

def main():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29893")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=1)
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(1234)
        config = MLATransformerConfig(
            num_layers=2, hidden_size=64, ffn_hidden_size=128, num_attention_heads=4,
            q_lora_rank=16, kv_lora_rank=16, qk_head_dim=12,
            qk_pos_emb_head_dim=4, v_head_dim=16, rope_type="rope", rotary_base=10000,
            rotary_percent=1.0, layernorm_epsilon=1e-5, normalization="RMSNorm",
            num_moe_experts=4, moe_layer_freq=[0, 1], moe_ffn_hidden_size=32,
            moe_shared_expert_intermediate_size=32, moe_router_topk=2,
            moe_router_topk_scaling_factor=1.8, moe_router_score_function="sigmoid",
            moe_router_pre_softmax=True, moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=1e-3, moe_aux_loss_coeff=0.0,
            mtp_num_layers=1, mtp_loss_scaling_factor=0.1, params_dtype=torch.float32,
            hidden_dropout=0.0, attention_dropout=0.0, bias_dropout_fusion=False,
            add_bias_linear=False, gated_linear_unit=True, activation_func=F.silu,
        )
        spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True, normalization="RMSNorm")
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_mtp_block_spec
        mtp_layer = get_gpt_layer_with_transformer_engine_spec(
            config.num_moe_experts, config.moe_grouped_gemm, config.qk_layernorm,
            config.multi_latent_attention,
        )
        mtp_spec = get_gpt_mtp_block_spec(config, mtp_layer, use_transformer_engine=True)
        model = GPTModel(
            config=config, transformer_layer_spec=spec, vocab_size=64, max_sequence_length=8,
            pre_process=True, post_process=True, parallel_output=True,
            share_embeddings_and_output_weights=False, position_embedding_type="rope",
            rotary_percent=1.0, rotary_base=10000, mtp_block_spec=mtp_spec,
        ).cuda().train()
        tokens = torch.randint(0, 64, (1, 8), device="cuda")
        loss_mask = torch.ones_like(tokens, dtype=torch.float32)
        losses = model(tokens, None, None, labels=tokens, loss_mask=loss_mask)
        loss = (losses.float() * loss_mask).sum() / loss_mask.sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(losses).all()
        mtp_params = [p for name, p in model.named_parameters() if name.startswith("mtp.")]
        assert mtp_params and any(p.grad is not None and torch.isfinite(p.grad).all() for p in mtp_params), (
            "MTP training path produced no finite MTP gradients"
        )
        assert any(p.grad is not None for p in model.parameters())
        print(
            f"GLM47_MLA_MOE_MTP_SMOKE_OK loss={loss.item():.6f} "
            f"losses={tuple(losses.shape)} mtp_grad_tensors="
            f"{sum(p.grad is not None for p in mtp_params)}"
        )
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()

if __name__ == "__main__":
    main()
