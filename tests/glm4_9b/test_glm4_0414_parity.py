#!/usr/bin/env python3
"""FP32 differential test for GLM-4-0414 post-sublayer-RMSNorm blocks."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/GLM"))

from glm4_0414_layer import wrap_glm4_post_norm_spec
from transformers.models.glm4.configuration_glm4 import Glm4Config
from transformers.models.glm4.modeling_glm4 import Glm4ForCausalLM
from megatron.core import parallel_state, tensor_parallel
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.transformer.transformer_config import TransformerConfig

LAYERS, HIDDEN, FFN, HEADS, GROUPS, HEAD_DIM, VOCAB, SEQ = 2, 32, 48, 4, 2, 8, 32, 6
EPS = 1e-5
LOGITS_ATOL, LOGITS_RTOL = 3e-3, 5e-2
LOSS_ATOL, LOSS_RTOL = 5e-4, 5e-4
GRAD_ATOL, GRAD_RTOL = 5e-3, 5e-2


def qkv_piece(tensor: torch.Tensor, which: str) -> torch.Tensor:
    qpg = HEADS // GROUPS
    parts = torch.split(tensor, [qpg * HEAD_DIM, HEAD_DIM, HEAD_DIM] * GROUPS, dim=0)
    if which == "q":
        return torch.cat([parts[g * 3] for g in range(GROUPS)], dim=0)
    if which == "k":
        return torch.cat([parts[g * 3 + 1] for g in range(GROUPS)], dim=0)
    if which == "v":
        return torch.cat([parts[g * 3 + 2] for g in range(GROUPS)], dim=0)
    raise ValueError(which)


def main() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29892")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=1)
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(1234)
        mcfg = TransformerConfig(
            num_layers=LAYERS, hidden_size=HIDDEN, ffn_hidden_size=FFN,
            num_attention_heads=HEADS, num_query_groups=GROUPS, kv_channels=HEAD_DIM,
            layernorm_epsilon=EPS, normalization="RMSNorm", add_qkv_bias=True,
            add_bias_linear=False, gated_linear_unit=True, activation_func=F.silu,
            apply_query_key_layer_scaling=False, attention_softmax_in_fp32=False,
            params_dtype=torch.float32, hidden_dropout=0.0, attention_dropout=0.0,
            bias_dropout_fusion=False, rotary_interleaved=False,
        )
        spec = wrap_glm4_post_norm_spec(get_gpt_layer_local_spec(normalization="RMSNorm"))
        mega = GPTModel(
            mcfg, spec, vocab_size=VOCAB, max_sequence_length=SEQ,
            position_embedding_type="rope", rotary_percent=0.5, rotary_base=10000,
            pre_process=True, post_process=True, parallel_output=False,
            share_embeddings_and_output_weights=False,
        ).cuda().eval()
        hcfg = Glm4Config(
            vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=FFN,
            num_hidden_layers=LAYERS, num_attention_heads=HEADS,
            num_key_value_heads=GROUPS, head_dim=HEAD_DIM,
            max_position_embeddings=SEQ, attention_bias=True, rms_norm_eps=EPS,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            pad_token_id=0, use_cache=False,
        )
        hcfg._attn_implementation = "eager"
        hf = Glm4ForCausalLM(hcfg).eval()
        mp, hp = dict(mega.named_parameters()), dict(hf.named_parameters())
        pairs = [
            ("embedding.word_embeddings.weight", "model.embed_tokens.weight", None),
            ("decoder.final_layernorm.weight", "model.norm.weight", None),
            ("output_layer.weight", "lm_head.weight", None),
        ]
        for i in range(LAYERS):
            m, h = f"decoder.layers.{i}.", f"model.layers.{i}."
            pairs.extend([
                (m + "input_layernorm.weight", h + "input_layernorm.weight", None),
                (m + "post_self_attn_layernorm.weight", h + "post_self_attn_layernorm.weight", None),
                (m + "pre_mlp_layernorm.weight", h + "post_attention_layernorm.weight", None),
                (m + "post_mlp_layernorm.weight", h + "post_mlp_layernorm.weight", None),
                (m + "self_attention.linear_proj.weight", h + "self_attn.o_proj.weight", None),
                (m + "mlp.linear_fc1.weight", h + "mlp.gate_up_proj.weight", None),
                (m + "mlp.linear_fc2.weight", h + "mlp.down_proj.weight", None),
            ])
            for part, hf_name in [
                ("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")
            ]:
                pairs.append((
                    m + "self_attention.linear_qkv.weight",
                    h + f"self_attn.{hf_name}.weight",
                    lambda tensor, part=part: qkv_piece(tensor, part),
                ))
                pairs.append((
                    m + "self_attention.linear_qkv.bias",
                    h + f"self_attn.{hf_name}.bias",
                    lambda tensor, part=part: qkv_piece(tensor, part),
                ))

        mapped = set()
        with torch.no_grad():
            for mn, hn, transform in pairs:
                if mn not in mp or hn not in hp:
                    raise AssertionError(f"Missing parameter mapping {mn} -> {hn}")
                value = mp[mn].detach().cpu()
                if transform is not None:
                    value = transform(value)
                if value.shape != hp[hn].shape:
                    raise AssertionError(f"Shape mismatch {mn} {value.shape} vs {hn} {hp[hn].shape}")
                hp[hn].copy_(value)
                mapped.add(hn)
        if mapped != set(hp):
            raise AssertionError(f"Unmapped HF parameters: {sorted(set(hp) - mapped)}")

        ids = torch.tensor([[1, 5, 7, 3, 9, 2], [4, 6, 8, 10, 11, 12]], device="cuda")
        mega_logits = mega(ids, None, None).float()
        hf_ids = ids.cpu()
        hf_logits = hf(input_ids=hf_ids, use_cache=False).logits.float()
        torch.testing.assert_close(mega_logits.cpu(), hf_logits, atol=LOGITS_ATOL, rtol=LOGITS_RTOL)
        mloss = F.cross_entropy(mega_logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        hloss = F.cross_entropy(hf_logits[:, :-1].reshape(-1, VOCAB), hf_ids[:, 1:].reshape(-1))
        torch.testing.assert_close(mloss.cpu(), hloss, atol=LOSS_ATOL, rtol=LOSS_RTOL)

        mega.zero_grad(set_to_none=True)
        hf.zero_grad(set_to_none=True)
        mloss.backward()
        hloss.backward()
        max_grad = 0.0
        for mn, hn, transform in pairs:
            mg, hg = mp[mn].grad, hp[hn].grad
            if mg is None or hg is None:
                raise AssertionError(f"Missing gradient {mn} -> {hn}")
            expected = mg.detach().cpu()
            if transform is not None:
                expected = transform(expected)
            torch.testing.assert_close(expected, hg, atol=GRAD_ATOL, rtol=GRAD_RTOL)
            max_grad = max(max_grad, (expected - hg).abs().max().item())
        print(
            "GLM4_0414_FORWARD_PARITY_OK "
            f"layers={LAYERS} logits_max_abs={(mega_logits.cpu()-hf_logits).abs().max().item():.3e} "
            f"loss_megatron={mloss.item():.8f} loss_hf={hloss.item():.8f} "            f"loss_abs_diff={(mloss-hloss).abs().item():.3e} grad_max_abs={max_grad:.3e} "            f"tolerances={LOGITS_ATOL:g}/{LOSS_ATOL:g}/{GRAD_ATOL:g}"
        )
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
