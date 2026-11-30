#!/usr/bin/env bash
# Random-init GLM-4.7-Flash (GLM4 MoE-Lite + MLA + MTP) pretraining.
# Default topology for 8 GPUs: TP_SIZE=2 PP_SIZE=1 EP_SIZE=4; override for your cluster.
# Usage: DATA_PREFIX TOKENIZER_DIR CHECKPOINT MASTER_ADDR PORT NNODES RANK GPUS [ITERS] [GLOBAL_BATCH] [SAVE_INTERVAL]
set -euo pipefail
if [ "$#" -lt 8 ]; then
  echo "Usage: $0 DATA_PREFIX TOKENIZER_DIR CHECKPOINT MASTER_ADDR PORT NNODES RANK GPUS [ITERS=500] [GLOBAL_BATCH=32] [SAVE_INTERVAL=100]" >&2
  exit 2
fi
DATA_PATH="$1"; TOKENIZER_PATH="$2"; CHECKPOINT_PATH="$3"; MASTER_ADDR="$4"; MASTER_PORT="$5"
NNODES="$6"; NODE_RANK="$7"; GPUS_PER_NODE="$8"
TRAIN_ITERS="${9:-500}"; GLOBAL_BATCH="${10:-32}"; SAVE_INTERVAL="${11:-100}"
for p in "$DATA_PATH.bin" "$DATA_PATH.idx" "$TOKENIZER_PATH/tokenizer.json" "$TOKENIZER_PATH/tokenizer_config.json"; do
  [ -f "$p" ] || { echo "Required input is missing: $p" >&2; exit 3; }
done
mkdir -p "$CHECKPOINT_PATH" "$CHECKPOINT_PATH/tensorboard"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$(dirname "$HERE")")"
[ -f /opt/dtk/env.sh ] && source /opt/dtk/env.sh
export MEGATRON_PATH="$ROOT"
export PYTHONPATH="$ROOT/3rdparty/Megatron-LM:$ROOT/3rdparty/Megatron-Bridge/src:$ROOT:$HERE:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1 GPU_MAX_HW_QUEUES=4 OMP_NUM_THREADS=1
export MASTER_ADDR MASTER_PORT NNODES NODE_RANK GPUS_PER_NODE
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eno2}" NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno2}"
exec torchrun --nnodes "$NNODES" --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" --nproc_per_node "$GPUS_PER_NODE" \
  "$HERE/pretrain_glm4_9B.py" --use-mcore-models --transformer-impl transformer_engine \
  --seq-length "${SEQ_LENGTH:-4096}" --max-position-embeddings 202752 \
  --num-layers 47 --moe-layer-freq '[0]+[1]*46' --hidden-size 2048 --ffn-hidden-size 10240 \
  --num-attention-heads 20 --kv-channels 256 --disable-bias-linear --normalization RMSNorm --norm-epsilon 1e-5 --swiglu \
  --position-embedding-type rope --rope-type rope --rotary-base 1000000 --rotary-percent 1.0 \
  --multi-latent-attention --q-lora-rank 768 --kv-lora-rank 512 --qk-head-dim 192 --qk-pos-emb-head-dim 64 --v-head-dim 256 \
  --num-experts 64 --moe-ffn-hidden-size 1536 --moe-shared-expert-intermediate-size 1536 \
  --moe-router-topk 4 --moe-router-topk-scaling-factor 1.8 --moe-router-score-function sigmoid \
  --moe-router-enable-expert-bias --moe-router-bias-update-rate 1e-3 --moe-router-pre-softmax \
  --moe-router-load-balancing-type seq_aux_loss --moe-aux-loss-coeff "${MOE_AUX_LOSS_COEFF:-0.0}" \
  --mtp-num-layers 1 --mtp-loss-scaling-factor "${MTP_LOSS_SCALING_FACTOR:-0.1}" \
  --untie-embeddings-and-output-weights --make-vocab-size-divisible-by 32 \
  --micro-batch-size "${MICRO_BATCH_SIZE:-1}" --global-batch-size "$GLOBAL_BATCH" --train-iters "$TRAIN_ITERS" \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02 --clip-grad 1.0 --bf16 \
  --attention-dropout 0.0 --hidden-dropout 0.0 --lr "${LR:-3.0e-5}" --lr-decay-style cosine --min-lr "${MIN_LR:-3.0e-6}" --lr-warmup-iters 1 \
  --ckpt-format torch --ddp-average-in-collective --overlap-grad-reduce --use-distributed-optimizer --sequence-parallel \
  --tensor-model-parallel-size "${TP_SIZE:-2}" --pipeline-model-parallel-size "${PP_SIZE:-1}" --expert-model-parallel-size "${EP_SIZE:-4}" --context-parallel-size 1 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_PATH" --trust-remote-code \
  --data-path "$DATA_PATH" --split "${DATA_SPLIT:-949,50,1}" --save "$CHECKPOINT_PATH" --save-interval "$SAVE_INTERVAL" \
  --eval-interval "${EVAL_INTERVAL:-1000}" --eval-iters "${EVAL_ITERS:-5}" --log-interval 1 --log-throughput \
  --num-workers 2 --tensorboard-dir "$CHECKPOINT_PATH/tensorboard"
