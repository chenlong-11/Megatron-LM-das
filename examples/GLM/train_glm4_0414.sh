#!/usr/bin/env bash
# Random-init pretraining for GLM-4/Z1 0414 profiles.
# 9B defaults to TP=2/PP=1; 32B defaults to TP=4/PP=2. Override TP_SIZE/PP_SIZE as needed.
# Usage: MODEL_PROFILE DATA_PREFIX TOKENIZER_DIR CHECKPOINT MASTER_ADDR PORT NNODES RANK GPUS [ITERS] [GLOBAL_BATCH] [SAVE_INTERVAL]
set -euo pipefail
if [ "$#" -lt 9 ]; then
  echo "Usage: $0 PROFILE DATA_PREFIX TOKENIZER_DIR CHECKPOINT MASTER_ADDR PORT NNODES RANK GPUS [ITERS=500] [GLOBAL_BATCH=32] [SAVE_INTERVAL=100]" >&2
  exit 2
fi
PROFILE="$1"; DATA_PATH="$2"; TOKENIZER_PATH="$3"; CHECKPOINT_PATH="$4"
MASTER_ADDR="$5"; MASTER_PORT="$6"; NNODES="$7"; NODE_RANK="$8"; GPUS_PER_NODE="$9"
TRAIN_ITERS="${10:-500}"; GLOBAL_BATCH="${11:-32}"; SAVE_INTERVAL="${12:-100}"
case "$PROFILE" in
  glm-4-9b-0414|glm-z1-9b-0414)
    LAYERS=40; HIDDEN=4096; FFN=13696; HEADS=32; GROUPS=2; ADD_QKV=(--add-qkv-bias); TP_DEFAULT=2; PP_DEFAULT=1 ;;
  glm-4-32b-base-0414|glm-4-32b-0414|glm-z1-32b-0414)
    LAYERS=61; HIDDEN=6144; FFN=23040; HEADS=48; GROUPS=2; ADD_QKV=(); TP_DEFAULT=4; PP_DEFAULT=2 ;;
  *)
    echo "Unsupported 0414 profile: $PROFILE" >&2; exit 2 ;;
esac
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
export NVTE_APPLY_QK_LAYER_SCALING=0
export MASTER_ADDR MASTER_PORT NNODES NODE_RANK GPUS_PER_NODE
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eno2}" NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno2}"
export GLM4_POST_NORM=1
exec torchrun --nnodes "$NNODES" --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" --nproc_per_node "$GPUS_PER_NODE" \
  "$HERE/pretrain_glm4_9B.py" --use-mcore-models --transformer-impl transformer_engine \
  --seq-length "${SEQ_LENGTH:-4096}" --max-position-embeddings 32768 \
  --num-layers "$LAYERS" --hidden-size "$HIDDEN" --ffn-hidden-size "$FFN" \
  --num-attention-heads "$HEADS" --group-query-attention --num-query-groups "$GROUPS" \
  "${ADD_QKV[@]}" --disable-bias-linear --normalization RMSNorm --norm-epsilon 1e-5 --swiglu \
  --position-embedding-type rope --rotary-base 10000 --rotary-percent 0.5 \
  --untie-embeddings-and-output-weights --make-vocab-size-divisible-by 256 \
  --micro-batch-size "${MICRO_BATCH_SIZE:-1}" --global-batch-size "$GLOBAL_BATCH" --train-iters "$TRAIN_ITERS" \
  --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02 --clip-grad 1.0 --bf16 \
  --attention-dropout 0.0 --hidden-dropout 0.0 --lr "${LR:-3.0e-5}" --lr-decay-style cosine --min-lr "${MIN_LR:-3.0e-6}" --lr-warmup-iters 1 \
  --ckpt-format torch --ddp-average-in-collective --overlap-grad-reduce --use-distributed-optimizer --sequence-parallel \
  --tensor-model-parallel-size "${TP_SIZE:-$TP_DEFAULT}" --pipeline-model-parallel-size "${PP_SIZE:-$PP_DEFAULT}" --context-parallel-size 1 \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model "$TOKENIZER_PATH" --trust-remote-code \
  --data-path "$DATA_PATH" --split "${DATA_SPLIT:-949,50,1}" --save "$CHECKPOINT_PATH" --save-interval "$SAVE_INTERVAL" \
  --eval-interval "${EVAL_INTERVAL:-1000}" --eval-iters "${EVAL_ITERS:-5}" --log-interval 1 --log-throughput \
  --num-workers 2 --tensorboard-dir "$CHECKPOINT_PATH/tensorboard"
