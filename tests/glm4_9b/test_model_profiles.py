#!/usr/bin/env python3
"""Static contract checks for the supported GLM model profiles."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
registry = json.loads((ROOT / "examples/GLM/glm_family_profiles.json").read_text())
assert registry["initialization"] == "random"
profiles = registry["profiles"]
expected = {
    "glm-4-9b-chat", "glm-4-9b-0414", "glm-z1-9b-0414",
    "glm-4-32b-base-0414", "glm-4-32b-0414", "glm-z1-32b-0414", "glm-4.7-flash",
}
assert set(profiles) == expected, (set(profiles), expected)
for key, item in profiles.items():
    assert item["layers"] > 0
    if item["architecture"] != "glm4_moe_lite_mla":
        assert item["hidden_size"] % item["attention_heads"] == 0
    assert item["vocab_size"] > 0 and item["tokenizer"] == (
        "ChatGLM4Tokenizer" if key == "glm-4-9b-chat" else "HuggingFaceTokenizer"
    )
    assert item["architecture"] in {
        "chatglm4_legacy", "glm4_0414_post_norm", "glm4_moe_lite_mla"
    }
    if item["architecture"] == "glm4_0414_post_norm":
        assert item["query_groups"] == 2
        assert item["norm_epsilon"] == 1e-5 and item["partial_rotary_factor"] == 0.5
        assert item["rotary_interleaved"] is False
    if item["architecture"] == "glm4_moe_lite_mla":
        assert (item["layers"], item["num_experts"], item["moe_top_k"]) == (47, 64, 4)
        assert item["moe_first_dense_layers"] == 1
        assert item["mla_qk_head_dim"] == 192
        assert item["mla_qk_total_head_dim"] == item["mla_qk_head_dim"] + item["mla_qk_rope_head_dim"] == 256
        assert item["mla_v_head_dim"] == 256
for a, b in [
    ("glm-4-9b-0414", "glm-z1-9b-0414"),
    ("glm-4-32b-base-0414", "glm-4-32b-0414"),
    ("glm-4-32b-base-0414", "glm-z1-32b-0414"),
]:
    for field in ("architecture", "layers", "hidden_size", "ffn_hidden_size",
                  "attention_heads", "query_groups", "norm_epsilon",
                  "partial_rotary_factor", "rotary_interleaved"):
        assert profiles[a][field] == profiles[b][field], (a, b, field)
print(f"GLM_PROFILE_CONTRACT_OK profiles={len(profiles)}")
