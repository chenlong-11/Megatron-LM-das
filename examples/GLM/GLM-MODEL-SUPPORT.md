# GLM random-initialization pretraining profiles

This isolated Megatron copy provides random-init pretraining profiles for the listed Z.ai repositories. It does not load Hugging Face weights or claim checkpoint-conversion support.

## Supported profiles

| Profile | Megatron architecture | Notes |
| --- | --- | --- |
| glm-4-9b-chat | legacy ChatGLM4 | Existing train_glm4_9B.sh; custom tokenizer code and tokenizer.model |
| glm-4-9b-0414 | GLM4-0414 dense + post-branch RMSNorm | 40 layers, 4096 hidden |
| glm-z1-9b-0414 | Same architecture as GLM-4-9B-0414 | Random-init recipe; Z1 weights/chat behavior are not imported |
| glm-4-32b-base-0414 | GLM4-0414 dense + post-branch RMSNorm | 61 layers, 6144 hidden |
| glm-4-32b-0414 | Same architecture as the 32B Base profile | Random-init recipe; no pretrained chat tuning |
| glm-z1-32b-0414 | Same architecture as the 32B Base profile | Random-init recipe; Z1 weights/chat behavior are not imported |
| glm-4.7-flash | GLM4 MoE-Lite + MLA + MTP | 47 layers; first layer dense, following 46 are MoE |

Exact profile values and alias relationships are in glm_family_profiles.json.

## Architecture adapters

GLM-4-0414 adds post_self_attn_layernorm and post_mlp_layernorm around the attention and MLP residual branches. gpt_builders.py activates the adapter only when GLM4_POST_NORM=1. The adapter also un-fuses Transformer Engine's input RMSNorm from its QKV/FC1 linear modules, so all four GLM branch/input norms exist as independent modules.

GLM-4.7-Flash uses Megatron Core's MLA and MoE blocks. The profile maps upstream MLA ranks/head dimensions, 64 experts, top-4 sigmoid routing with correction bias, one shared expert, one initial dense layer and one MTP layer. MCore's MLA implementation uses interleaved RoPE for its positional sub-dimension; do not add the general --rotary-interleaved switch, which MCore rejects for MLA.

## Tokenizer and data

Use official tokenizer-only repository files in a separate local tokenizer directory. The 0414 and 4.7 profiles use HuggingFaceTokenizer; legacy 9B Chat uses the existing ChatGLM4Tokenizer recipe. preprocess_glm4_jsonl.py loads the tokenizer locally with trust_remote_code=True, requires JSONL rows containing a nonempty text field, encodes without chat wrappers, appends exactly one tokenizer EOS ID per document, and writes Megatron .bin/.idx files. Check that the tokenizer directory has the repository's tokenizer.json and tokenizer_config.json for Hugging Face tokenizer profiles.

> python examples/GLM/preprocess_glm4_jsonl.py --tokenizer /path/to/tokenizer --input /path/to/train.jsonl --output-prefix /path/to/data/glm_train_text_document

## Launch GLM-4/Z1 0414

For a 9B profile on two nodes with four GPUs per node, provide an indexed dataset and tokenizer-only files visible at the same paths from both containers. Start one command per node, setting NODE_RANK to 0 or 1. Choose a fresh checkpoint directory.

> bash examples/GLM/train_glm4_0414.sh glm-4-9b-0414 /path/to/data/glm_train_text_document /path/to/tokenizer /path/to/checkpoints/glm4_9b_0414 172.20.2.88 29842 2 0 4 500 32 100

Use glm-z1-9b-0414 to select the same architecture profile. The 32B variants use the same launcher; set TP_SIZE/PP_SIZE to a topology that fits the available devices. A two-node example with TP=4 and PP=2 is:

> TP_SIZE=4 PP_SIZE=2 bash examples/GLM/train_glm4_0414.sh glm-4-32b-base-0414 /path/to/data/glm_train_text_document /path/to/tokenizer /path/to/checkpoints/glm4_32b_0414 172.20.2.88 29842 2 0 4 500 32 100

For the other 32B profiles substitute glm-4-32b-0414 or glm-z1-32b-0414. For one four-GPU node set EP_SIZE=2 (with TP_SIZE=2); all ranks must use the same profile, data, tokenizer, checkpoint, model-parallel sizes and master address; use rank 1 on the second node.

## Launch GLM-4.7-Flash

The launcher selects the 47-layer MLA/MoE/MTP model. It defaults to TP=2, PP=1 and expert parallel size 4, matching two nodes with four GPUs each, and uses a fresh output directory.

> EP_SIZE=4 bash examples/GLM/train_glm47_flash.sh /path/to/data/glm_train_text_document /path/to/tokenizer /path/to/checkpoints/glm47_flash 172.20.2.88 29842 2 0 4 500 32 100

Set NODE_RANK=1 on the second node. Override sequence length, TP/PP, MTP loss scaling, router auxiliary-loss coefficient and optimizer hyperparameters with the environment variables documented at the top of each launcher.

## Acceptance tests

Run from the code-copy root inside the training container:

> python tests/glm4_9b/test_model_profiles.py
> python tests/glm4_9b/test_config_contract.py
> python tests/glm4_9b/test_glm47_config_surface.py
> python tests/glm4_9b/test_glm4_0414_parity.py
> python tests/glm4_9b/test_glm4_0414_te_parity.py
> python tests/glm4_9b/test_glm47_mla_moe_smoke.py
> bash -n examples/GLM/train_glm4_0414.sh examples/GLM/train_glm47_flash.sh

The two 0414 parity tests use two-layer FP32 fixtures and compare Megatron with the installed Hugging Face GLM4 implementation, including logits, loss and mapped gradients. The TE test matches the production launcher's Transformer Engine spec. FP32 attention kernels differ slightly: observed logits max absolute error was about 2.0e-3; acceptance is atol/rtol=3e-3/5e-2 for logits, 5e-4/5e-4 for loss, and 5e-3/5e-2 for gradients. The GLM-4.7 smoke constructs a tiny TE MLA model with dense+MoE layers and MTP, runs the Megatron training loss path and checks finite backward gradients, including MTP parameters.

These are architecture/configuration and tiny-model correctness checks only. They do not prove convergence or quality, exercise full 9B/32B/30B-A3B training, validate the real tokenizer files, compare every GLM-4.7 output to Hugging Face, or test pretrained-weight conversion. Run a separate short multi-GPU training smoke with production tokenizer/data before committing a long run.
