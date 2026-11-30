#!/usr/bin/env bash
# Random-init GLM-4-9B pretraining on the installed Megatron Core GPTModel.
# Args: MASTER_ADDR MASTER_PORT DATA_PREFIX TOKENIZER_DIR CHECKPOINT_DIR NNODES NODE_RANK GPUS_PER_NODE [TRAIN_ITERS] [GLOBAL_BATCH] [SAVE_INTERVAL]
set -eo pipefail

if [ "$#" -lt 8 ]; then
  echo "Usage: $0 MASTER_ADDR MASTER_PORT DATA_PREFIX TOKENIZER_DIR CHECKPOINT_DIR NNODES NODE_RANK GPUS_PER_NODE [TRAIN_ITERS=500] [GLOBAL_BATCH=32] [SAVE_INTERVAL=100]" >&2
  exit 2
fi

MASTER_ADDR="$1"
MASTER_PORT="$2"
DATA_PATH="$3"
TOKENIZER_PATH="$4"
CHECKPOINT_PATH="$5"
NNODES="$6"
NODE_RANK="$7"
GPUS_PER_NODE="$8"
TRAIN_ITERS=500
GLOBAL_BATCH=32
SAVE_INTERVAL=100
TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-1}"
DATA_SPLIT="${DATA_SPLIT:-949,50,1}"
EVAL_ITERS="${EVAL_ITERS:-5}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
if [ "$#" -ge 9 ]; then TRAIN_ITERS="$9"; fi
if [ "$#" -ge 10 ]; then GLOBAL_BATCH="${10}"; fi
if [ "$#" -ge 11 ]; then SAVE_INTERVAL="${11}"; fi

for p in "$DATA_PATH.bin" "$DATA_PATH.idx" "$TOKENIZER_PATH/tokenizer.model" "$TOKENIZER_PATH/tokenizer_config.json" "$TOKENIZER_PATH/tokenization_chatglm.py"; do
  if [ ! -f "$p" ]; then
    echo "Required input is missing: $p" >&2
    exit 3
  fi
done
mkdir -p "$CHECKPOINT_PATH" "$CHECKPOINT_PATH/tensorboard"

CURRENT_DIR="$(cd "$(dirname "$0")" && pwd)"
MEGATRON_PATH="$(dirname "$(dirname "$CURRENT_DIR")")"
if [ -f /opt/dtk/env.sh ]; then source /opt/dtk/env.sh; fi
export MEGATRON_PATH
export PYTHONPATH="$MEGATRON_PATH/3rdparty/Megatron-LM:$MEGATRON_PATH/3rdparty/Megatron-Bridge/src:$MEGATRON_PATH:$PYTHONPATH"
export GPU_MAX_HW_QUEUES=4
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_APPLY_QK_LAYER_SCALING=1
export OMP_NUM_THREADS=1
export TRITON_HOME="/tmp/triton-glm4-9b"
mkdir -p "$TRITON_HOME"
export MASTER_ADDR MASTER_PORT NNODES NODE_RANK GPUS_PER_NODE
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eno2}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eno2}"

# Default runs always start from random initialization. This explicit opt-in is
# only for checkpoint-reload acceptance; it skips optimizer/RNG restoration and training.
RESUME_ARGS=()
if [ -n "${GLM4_RESUME_CHECKPOINT:-}" ]; then
  RESUME_ARGS=(--load "$GLM4_RESUME_CHECKPOINT" --no-load-optim --no-load-rng --skip-train)
fi
# GPTModel's TransformerConfig fields express GLM-4's QK scaling, GQA, QKV bias,
# RMSNorm and partial interleaved RoPE in this Megatron Core build.
exec torchrun \
\
  --nnodes "$NNODES" \
  --node_rank "$NODE_RANK" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  --nproc_per_node "$GPUS_PER_NODE" \
  "$CURRENT_DIR/pretrain_glm4_9B.py" \
  --use-mcore-models \
  --transformer-impl transformer_engine \
  --seq-length 8192 \
  --max-position-embeddings 8192 \
  --num-layers 40 \
  --hidden-size 4096 \
  --ffn-hidden-size 13696 \
  --num-attention-heads 32 \
  --group-query-attention \
  --num-query-groups 2 \
  --add-qkv-bias \
  --disable-bias-linear \
  --apply-query-key-layer-scaling \
  --attention-softmax-in-fp32 \
  --normalization RMSNorm \
  --norm-epsilon 1.5625e-7 \
  --swiglu \
  --position-embedding-type rope \
  --rotary-base 10000 \
  --rotary-percent 0.5 \
  --rotary-interleaved \
  --untie-embeddings-and-output-weights \
  --make-vocab-size-divisible-by 256 \
  --micro-batch-size 1 \
  --global-batch-size "$GLOBAL_BATCH" \
  --train-iters "$TRAIN_ITERS" \
  --weight-decay 0.1 \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --init-method-std 0.02 \
  --clip-grad 1.0 \
  --bf16 \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --lr 3.0e-5 \
  --lr-decay-style cosine \
  --min-lr 3.0e-6 \
  --lr-warmup-iters 1 \
  --ckpt-format torch \
  --ddp-average-in-collective \
  --overlap-grad-reduce \
  --use-distributed-optimizer \
  --sequence-parallel \
  --tensor-model-parallel-size "$TP_SIZE" \
  --pipeline-model-parallel-size "$PP_SIZE" \
  --context-parallel-size 1 \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "$TOKENIZER_PATH" \
  --trust-remote-code \
  --data-path "$DATA_PATH" \
  --split "$DATA_SPLIT" \
  --save "$CHECKPOINT_PATH" \
  --save-interval "$SAVE_INTERVAL" \
  --eval-interval "$EVAL_INTERVAL" \
  --eval-iters "$EVAL_ITERS" \
  --log-interval 1 \
  --log-throughput \
  --num-workers 2 \
  --tensorboard-dir "$CHECKPOINT_PATH/tensorboard" \
  "${RESUME_ARGS[@]}"
