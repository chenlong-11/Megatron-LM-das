# GLM-4-9B random-init pretraining (HCU Megatron)

This example is scoped to training from random initialization. It does not import or resume Z.ai/Hugging Face model weights. It uses Megatron Core GPTModel and the installed Core implementation; the source snapshot's 3rdparty/Megatron-LM submodule is empty.

## Architecture contract

The checked contract is in glm4_9b_pretrain_config.json. The recipe maps the GLM-4-9B config to GPTModel with 40 layers, hidden 4096, FFN 13696, 32 attention heads and two KV groups. It enables QKV bias but disables dense/MLP linear bias, applies layer-number Q/K scaling with FP32 attention softmax, RMSNorm epsilon 1.5625e-7, SwiGLU, untied embeddings, and 8192 context.

RoPE uses base 10000, rotates 50% of each 128-wide attention head, and uses the interleaved even/odd layout. This matters for GLM-4 parity; Megatron defaults do not select this combination automatically.

## Tokenizer and data

The official tokenizer_config selects ChatGLM4Tokenizer from tokenization_chatglm.py and requires trust_remote_code. That implementation reads tokenizer.model and uses tiktoken; it does not need model weights. Review the model-repo tokenizer code and keep tokenizer-only files in a separate directory.

The verified tokenizer contract is vocabulary length 151343, EOD token <|endoftext|> ID 151329, and exact encode/decode roundtrip for English, Chinese, and mixed technical text. The model config lists additional stop/control token IDs 151336 and 151338; plain-text pretraining appends the tokenizer's eos_token ID 151329 only. Do not add chat-role wrappers to plain pretraining text.

Prepare a Megatron indexed dataset from raw JSONL using the same tokenizer:

The source snapshot has an empty `3rdparty/Megatron-LM`, so its upstream `tools/preprocess_data.py` is unavailable. This isolated copy includes `preprocess_glm4_jsonl.py`, which uses the verified `ChatGLM4Tokenizer` and the installed Megatron Core `IndexedDatasetBuilder`. Each JSONL record must have a nonempty `text` string; one tokenizer EOS (151329) is appended per document.

> mkdir -p /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/data
> python /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/examples/GLM/preprocess_glm4_jsonl.py --tokenizer /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/tokenizer --input /path/to/train.jsonl --output-prefix /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/data/glm4_train_text_document

Check the generated glm4_train_text_document.bin and .idx before launching. Use a held-out document split; do not evaluate on the training records.

## Run

Place this code copy under the experiment tree, use a fresh output directory, and make sure both nodes see identical data/tokenizer paths. Example below assumes p8c7 is rank 0, p8c9 is rank 1, each has four cards, and the node network address/master port are reachable from both containers.

On each node, enter its training container:

> docker exec -it s_chenlong-megatron bash

On p8c7 (rank 0):

> bash /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/examples/GLM/train_glm4_9B.sh 172.20.2.88 29842 /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/data/glm4_train_text_document /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/tokenizer /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/checkpoints 2 0 4 500 32 100

On p8c9 (rank 1):

> bash /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/examples/GLM/train_glm4_9B.sh 172.20.2.88 29842 /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/data/glm4_train_text_document /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/tokenizer /public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/checkpoints 2 1 4 500 32 100

The checkpoint directory must be new or empty. By default, the launcher has no resume option and initializes model weights from scratch. It defaults to TP=2/PP=1 (`TP_SIZE` and `PP_SIZE` can override), making a 4-card node use DP=2. The explicit `GLM4_RESUME_CHECKPOINT` environment variable is reserved for checkpoint reload acceptance; it adds `--load --no-load-optim --no-load-rng --skip-train` and does not change the default random-init path.

## Acceptance plan

1. Offline config contract: run `python tests/glm4_9b/test_config_contract.py` and `python tests/glm4_9b/test_runtime_config.py`. These check the model flags, computed QKV dimensions (Q=4096, K=V=256), SwiGLU projection dimensions, vocab padding to 151552 for TP sizes 1/2/4/8, and installed Core config fields.
2. Tokenizer parity: run `python tests/glm4_9b/test_tokenizer.py /path/to/tokenizer`. It checks class, vocab length, EOD ID, and round trips. It requires the official tokenizer-only files and trust_remote_code.
3. HCU random-init training smoke: first check target HCU memory/utilization; run only if the available memory can accommodate the chosen smoke. Use a separate output directory, NNODES=1, NODE_RANK=0, GPUS_PER_NODE=4, TP_SIZE=2, PP_SIZE=1, TRAIN_ITERS=2 or 3, GLOBAL_BATCH=2 or 4, SAVE_INTERVAL=1. Confirm finite loss/grad norm, zero skipped/NaN iterations, and a saved checkpoint.
4. HF differential forward/backward parity: run `python tests/glm4_9b/test_forward_parity.py` on one HCU. It imports the pinned upstream GLM-4 Transformers code in `tests/glm4_9b/reference/hf_glm4_9b/`, initializes a tiny 2-layer model in Megatron, maps the same random parameters to HF (including Megatron's group-interleaved QKV conversion), then compares logits, next-token loss, and every mapped parameter gradient in FP32. Acceptance tolerance is atol=rtol=5e-4. This validates computation and the mapping logic without downloading model weights.
5. Training checkpoint reload: set `GLM4_RESUME_CHECKPOINT` to the smoke checkpoint and launch; the launcher adds `--load`, `--no-load-optim`, `--no-load-rng`, and `--skip-train`. Confirm Megatron reports loading the expected iteration and produces finite validation/test losses. This smoke checks model-weight checkpoint reload and forward execution; it intentionally does not validate optimizer/RNG restoration.

   > ```bash
   > GLM4_RESUME_CHECKPOINT=/path/to/glm4_smoke_checkpoint TP_SIZE=2 PP_SIZE=1 DATA_SPLIT=8,1,1 EVAL_ITERS=1 EVAL_INTERVAL=1 \
   > bash examples/GLM/train_glm4_9B.sh 127.0.0.1 29866 /path/to/glm4_smoke_text_document /path/to/tokenizer /path/to/fresh_reload_output 1 0 4 2 2 1
   > ```
6. Full two-node acceptance: 8 cards, 2-3 steps, fresh checkpoint directory, same log checks. Full-scale pretraining and model-quality evaluation are separate jobs and are not part of this support patch.

## Short HCU smoke result

A two-step random-init smoke completed on p8c9 using four BW1300 devices (TP=2, PP=1, DP=2), 10 synthetic documents, split `8,1,1`, `EVAL_INTERVAL=1`, and `EVAL_ITERS=1`. It is only an implementation/data-pipeline smoke, not a quality result.

- Iteration 1: LM loss 12.67239, grad norm 740.651, skipped 0, NaN 0; validation LM loss 12.68570.
- Iteration 2: LM loss 12.67271, grad norm 743.284, skipped 0, NaN 0; validation LM loss 2.491420.
- Final validation/test losses: 2.501773 / 2.505495. Training exited with code 0.
- Checkpoints saved at iterations 1 and 2. `latest_checkpointed_iteration.txt` is 2. The checkpoint is under `/public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/checkpoints/glm4_smoke_p8c9_retry3` and occupies about 246 GB; it is retained as the only successful smoke checkpoint for review.
- Full log: `/public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/logs/glm4_9b_2step_smoke_p8c9_retry3.log`.

The launcher verifies and uses the installed Core `helpers_cpp` extension because this wheel lacks its dataset Makefile. It also exports `NVTE_APPLY_QK_LAYER_SCALING=1`, which the installed Transformer Engine requires when Q/K layer-number scaling is enabled. The original source snapshot and installed Core package were not modified.

## Correctness test results

- HF differential parity passed on p8c9, one BW1300, with the tiny 2-layer FP32 configuration: logits max absolute error `7.451e-08`, loss `3.46019626`, gradient max absolute error `1.229e-07` (both below the `5e-4` tolerances). Log: `/public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/logs/glm4_9b_forward_parity.log`.
- Model checkpoint reload passed on four BW1300 cards (TP=2, PP=1): Megatron loaded iteration 2 from the successful smoke checkpoint and completed validation/test forward passes with losses `2.491950` / `2.505495`, exit code 0. The verification output directory contains only TensorBoard metadata; the source smoke checkpoint was not modified. Log: `/public01/home/s_chenlong/experiments/glm4-9b-pretrain-support-20261126/code/logs/glm4_9b_checkpoint_reload.log`.
- The HF reference files are pinned to repo revision `3b6103245f27229edca276fe011060d6c7a24116`; see `tests/glm4_9b/reference/UPSTREAM.md`. Only model/config Python source was fetched, not weights. The source code expects Transformers 4.44-era config; the test sets `max_length` explicitly to accommodate the container's Transformers 5.16.

## Current limitations

The container itself has no outbound network; the small HF reference Python files were fetched from the official model repository from the workstation and pinned by commit/hash. No full-scale pretraining or quality evaluation was run. HF pretrained-weight conversion, optimizer/RNG checkpoint-state reload, SFT/chat-template data, and long-context extrapolation are out of scope.


### Installed Core dataset helper compatibility

The provided HCU Megatron Core wheel contains a prebuilt `helpers_cpp` extension but omits its dataset `Makefile`. The GLM launcher uses `pretrain_glm4_9B.py` to verify that extension and skip Core’s unconditional runtime `make` call. The installed package and original source snapshot are left unchanged.
