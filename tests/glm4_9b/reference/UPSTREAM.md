# Upstream reference used for GLM parity

The differential test imports the official custom Transformers implementation from `zai-org/glm-4-9b`, pinned at revision `3b6103245f27229edca276fe011060d6c7a24116` (the snapshot whose metadata says it supports Transformers 4.44). It downloads no model weights.

- Repository: https://huggingface.co/zai-org/glm-4-9b
- `configuration_chatglm.py` SHA-256: `db714e8a9f7532eb2b6bfd4df01d24c700b373d2ab76b81eff0fe5a2617edb11`
- `modeling_chatglm.py` SHA-256: `1bafd1afe00af2b9976b8a1378e3391901afe75433bdfcfef7e51d2662fa5e3d`

The installed container Transformers is 5.16. The test sets the `max_length` field required by this pinned model code; its eager attention path is used for the numerical comparison.
