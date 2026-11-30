"""Megatron Core layer adapter for the post-sublayer-norm GLM-4-0414 family."""
from __future__ import annotations

import copy
from dataclasses import fields, is_dataclass
from typing import Any

import torch
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.typed_torch import apply_module


class Glm4PostNormTransformerLayer(TransformerLayer):
    """GLM4 0414 block: normalize each attention/MLP branch output before residual add."""

    def __init__(self, config, submodules, *args, **kwargs):
        super().__init__(config=config, submodules=submodules, *args, **kwargs)
        norm_builder = submodules.input_layernorm
        self.post_self_attn_layernorm = norm_builder(
            config=self.config, hidden_size=self.config.hidden_size, eps=self.config.layernorm_epsilon
        )
        self.post_mlp_layernorm = norm_builder(
            config=self.config, hidden_size=self.config.hidden_size, eps=self.config.layernorm_epsilon
        )

    @staticmethod
    def _norm_branch_output(norm, value_and_bias):
        value, bias = value_and_bias
        if bias is not None:
            value = value + bias
        return apply_module(norm)(value)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        context_mask=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        inference_context=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        padding_mask=None,
        inference_params=None,
        **kwargs,
    ):
        # The GLM4 0414 reference computes:
        # residual + post_self_attn_norm(attention(input_norm(x)))
        residual = hidden_states.float() if self.config.fp32_residual_connection else hidden_states
        attn_input = apply_module(self.input_layernorm)(hidden_states)
        attn_output = self.self_attention(
            attn_input,
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_params,
        )
        attn_output = self._norm_branch_output(self.post_self_attn_layernorm, attn_output)
        hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
            (attn_output, None), residual, self.hidden_dropout
        )

        # Then: hidden + post_mlp_norm(mlp(pre_mlp_norm(hidden)))
        residual = hidden_states.float() if self.config.fp32_residual_connection else hidden_states
        mlp_input = apply_module(self.pre_mlp_layernorm)(hidden_states)
        mlp_output = apply_module(self.mlp)(mlp_input, padding_mask=padding_mask)
        mlp_output = self._norm_branch_output(self.post_mlp_layernorm, mlp_output)
        hidden_states = self.mlp_bda(self.training, self.config.bias_dropout_fusion)(
            (mlp_output, None), residual, self.hidden_dropout
        )
        return hidden_states, None


def wrap_glm4_post_norm_spec(spec: Any) -> Any:
    """Deep-copy a Megatron GPT layer/block spec and replace TransformerLayer leaves."""
    result = copy.deepcopy(spec)
    visited: set[int] = set()

    def visit(obj: Any) -> None:
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, ModuleSpec):
            if obj.module is TransformerLayer:
                # TE's stock GPT spec fuses input RMSNorm into QKV/FC1 linears.
                # GLM4-0414 needs explicit norms around each residual branch, so
                # unpack those two fused linears before adding the post-branch norms.
                sub = obj.submodules
                attn_spec = getattr(sub, "self_attention", None)
                qkv = getattr(getattr(attn_spec, "submodules", None), "linear_qkv", None)
                qkv_cls = qkv.module if isinstance(qkv, ModuleSpec) else qkv
                if qkv_cls is not None and qkv_cls.__module__.startswith(
                    "megatron.core.extensions.transformer_engine"
                ):
                    backend = TESpecProvider()
                    sub.input_layernorm = backend.layer_norm(rms_norm=True, has_residual=True)
                    sub.pre_mlp_layernorm = backend.layer_norm(rms_norm=True, has_residual=True)
                    attn_spec.submodules.linear_qkv = backend.column_parallel_linear()
                    mlp_spec = getattr(sub, "mlp", None)
                    if isinstance(mlp_spec, ModuleSpec):
                        mlp_sub = mlp_spec.submodules
                        if hasattr(mlp_sub, "linear_fc1"):
                            mlp_sub.linear_fc1 = backend.column_parallel_linear()
                obj.module = Glm4PostNormTransformerLayer
            visit(obj.submodules)
            visit(obj.params)
            return
        if isinstance(obj, list):
            for value in obj:
                visit(value)
            return
        if isinstance(obj, tuple):
            for value in obj:
                visit(value)
            return
        if is_dataclass(obj) and not isinstance(obj, type):
            for field in fields(obj):
                try:
                    visit(getattr(obj, field.name))
                except AttributeError:
                    continue

    visit(result)
    return result
