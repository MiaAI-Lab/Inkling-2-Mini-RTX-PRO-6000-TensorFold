# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
# Settings marked PROVISIONAL follow the engine build in patches/ and change when it is re-measured.
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# The checkpoint, mounted read-only at /models/ink. Default: upstream thinkingmachines/Inkling-2-Mini at a pinned
# revision, fetched into MODEL_DIR by scripts/fetch.sh when it is missing. RERISKED=1 (alias DERISKED=1): the local
# Inkling-2-Mini-Derisked folder (Blackfrost's derivative, never downloaded). SHARD_SHA256 is the target shard's
# (the hub's LFS SHA-256 upstream, the derivative README's otherwise); both share the byte-identical MTP module.
RERISKED="${RERISKED:-${DERISKED:-0}}"
[[ "$RERISKED" =~ ^[01]$ ]] || { echo "RERISKED is 0 or 1, not $RERISKED" >&2; exit 1; }
if [[ "$RERISKED" == 1 ]]; then
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini-Derisked}"
  MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini-Derisked}"
  SHARD_SHA256="${SHARD_SHA256:-b1156b5d53ddabf927a8e3f209eebc5da610d2b90ed8c14a6a945b78080bef21}"
  MODEL_FETCH=0
else
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini}"
  MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini}"
  SHARD_SHA256="${SHARD_SHA256:-65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1}"
  MODEL_FETCH="${MODEL_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh when the folder is incomplete
fi
SHARD_NAME="model-00001-of-00001.safetensors"
MTP_NAME="mtp.safetensors"
MTP_SHA256="${MTP_SHA256:-7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2}"
MODEL_MOUNT=/models/ink
QUANT_LABEL="ModelOpt NVFP4 experts, MXFP8 layers 20-23, bf16 MTP"
CKPT_GIB=20

# GPU selection and CUDA architecture (RTX PRO 6000 Blackwell: sm_120, single GPU 0 by default).
GPU_ID="${GPU_ID:-0}"
SM="${SM:-120}"
# PTX ISA 9.2 native FP4/FP8 tensor-core decode (sm_120a+, nvcc 13.2+) and native host CPU tuning.
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"
ZIG_CPU="${ZIG_CPU:-native}"

# The engine: TensorFold's Zig engine at Jürgen Schmied's Inkling 2 Mini CUDA head (TensorFold PR #4441, "C4"),
# plus this recipe's patches/*.patch. The commit is reachable as refs/pull/4441/head on ashhart/TensorFold and as
# the branch inkling2-mini-c4 on jschmied/TensorFold; the fork is fetched because a PR ref is not a branch.
TF_REPO="${TF_REPO:-https://github.com/jschmied/TensorFold.git}"
TF_REF="${TF_REF:-dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568}"   # PR #4441 head (C4), on main 1587c8caee
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
HOST_ARCH="$(uname -m)"
# libtfgrammar.so (xgrammar: structured output, required tool calls) is built from the patched tree over xgrammar at
# TensorFold's pinned release, checked by commit. Patch 0015 turns xgrammar's own compile cache off (a v0.2.8 bug).
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
case "$HOST_ARCH" in
  x86_64|amd64)
    ZIG_ARCH="x86_64"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    ;;
  aarch64|arm64)
    ZIG_ARCH="aarch64"
    ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
    ;;
  *) echo "unsupported host architecture: $HOST_ARCH" >&2; exit 1 ;;
esac
CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
UBUNTU="${UBUNTU:-ubuntu24.04}"
BUILD_BASE_IMAGE="${BUILD_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU}}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}}"
TF_TAG="c4-${TF_REF:0:7}-sm${SM}"
IMAGE="${IMAGE:-tensorfold-inkling2:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF sm-$SM nfp-$NATIVE_FP_DECODE cpu-$ZIG_CPU zig-$ZIG_VERSION-$ZIG_ARCH-$ZIG_SHA256 $BUILD_BASE_IMAGE $RUNTIME_BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-inkling2-mini-tf}"

SERVED_NAME="${SERVED_NAME:-$MODEL_LABEL}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
# 1M context (1,047,552 served tokens -> exact 1,048,576-position physical KV ring after the 1,024-token verify margin).
CONTEXT="${CONTEXT:-1047552}"
# 3 full 1M windows at fp8 KV with DFlash2 on 96 GiB VRAM (maximum concurrent 1M streams: 3 x 17.27 GiB + 8.2 GiB prompt cache).
# (The Derisked kit's vLLM command leaves its KV cache at "auto", bf16: KV_DTYPE=bf16 PARALLEL=1 serves 1M, or PARALLEL=4 at 262144.)
PARALLEL="${PARALLEL:-3}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# DRAFTS=1 drafts with DRAFTER; 0 passes --no-drafts.
DRAFTS="${DRAFTS:-1}"
# DRAFTER=dflash2 (default): incoai/Inkling-2-Mini-DFlash2 (Apache-2.0), a block-diffusion draft model at a pinned
# revision, fetched into DRAFTER_DIR by scripts/fetch.sh and SHA-256 checked, mounted read-only at /models/draft.
# DRAFTER=dspark: the checkpoint's own DSpark head (mtp.safetensors), as before.
DRAFTER="${DRAFTER:-dflash2}"
[[ "$DRAFTER" =~ ^(dflash2|dspark)$ ]] || { echo "DRAFTER is dflash2 or dspark, not $DRAFTER" >&2; exit 1; }
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Inkling-2-Mini-DFlash2}"
DRAFTER_REPO="${DRAFTER_REPO:-incoai/Inkling-2-Mini-DFlash2}"
DRAFTER_REV="${DRAFTER_REV:-4f9088ea66c21f2b99ed657d1941c306b03e84d2}"
DRAFTER_NAME="model.safetensors"
DRAFTER_SHA256="${DRAFTER_SHA256:-217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee}"
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh drafter when the folder is incomplete
DFLASH2=0; [[ "$DRAFTS" == 1 && "$DRAFTER" == dflash2 ]] && DFLASH2=1
# What loading takes of VRAM: the engine reported "model 22.82 GiB" with no drafter (2026-11-22, GB10). The DSpark
# drafter adds its 0.6 GiB of weights, a 0.1 GiB folded head and its scratch; DFlash2 1.67 GiB (FP8 layers, an NVFP4
# target head copy, the selector's codebooks and scratch; measured on GB10, 2026-11-24). PROVISIONAL.
if [[ "$DFLASH2" == 1 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-25}"; else WEIGHTS_GIB="${WEIGHTS_GIB:-24}"; fi
drafts_label() { if [[ "$DRAFTS" != 1 ]]; then echo off; elif [[ "$DRAFTER" == dflash2 ]]; then echo DFlash2; else echo DSpark; fi; }
# VISION=1 loads the checkpoint's inkling2_vision tower (--vision, ~0.6 GiB weights) for image_url / multimodal inputs.
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
# The chat template's reasoning_effort: none, minimal, low, medium, high (its default, 0.9), xhigh, max, or a number in
# [0, 0.99]. "none" still reasons a little (the model card: minimum effort does not fully disable reasoning).
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
# generation_config.json: do_sample, temperature 1.0; the card names no top_p or top_k.
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
# Discrete 96 GiB GPU (RTX PRO 6000 Blackwell): 4 GiB VRAM reserve leaves ~91.6 GiB for weights, KV and prompt cache.
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-4}"

# The target's attention caches: bf16 (exact, the default) or fp8 (`--kv-cache fp8`: e4m3 codes with a scale a position and
# key head, about half the bytes; lossy, so a reply can differ from the bf16 one). The drafter's own caches stay bf16.
KV_DTYPE="${KV_DTYPE:-fp8}"
# FP8 attention projections (patch 0012; lossy, the engine's default is off): half the attention weight bytes, decode
# about +22% at one stream. Teacher-forced top-1 agreement with bf16 98.26% (fp8 KV alone 98.52%).
# TF_INKLING2_ATTN_FP8=0 serves the exact bf16 projections.
export TF_INKLING2_ATTN_FP8="${TF_INKLING2_ATTN_FP8:-1}"
# RTX PRO 6000 Blackwell (188 SMs, 1792 GB/s) runtime tuning (all exact; override to 0/1 to ablate):
# - Enable sm_120-calibrated verify and DFlash2 hold cost tables (patch 0051; measured via TF_INKLING2_VERIFY_TRACE=1
#   and TF_INKLING2_DRAFT_TRACE=1 at 1-8 streams: 8.1-30.3 ms verify and 0.80-1.26 ms holds). Replaces GB10's 24-128 ms
#   tables that caused -25% to -50% drops at 2-3 streams; yields +2.6% to +26.4% across 1-3 streams with zero EMA drift
#   and bit-identical output (override TF_INKLING2_SM120_COSTS=0 / SHARED_COSTS=0 / HOLD_COSTS=0 to ablate).
# - Split FP4 down-projection across 2 warps/unit to fill 188 SMs, enable Blackwell PDL, and uncap global attention z-blocks.
export TF_INKLING2_SHARED_COSTS="${TF_INKLING2_SHARED_COSTS:-1}"
export TF_INKLING2_HOLD_COSTS="${TF_INKLING2_HOLD_COSTS:-1}"
export TF_INKLING2_SM120_COSTS="${TF_INKLING2_SM120_COSTS:-1}"
export TF_NVFP4_SPLIT_DOWN="${TF_NVFP4_SPLIT_DOWN:-1}"
export TF_INKLING2_PDL="${TF_INKLING2_PDL:-1}"
export TF_INKLING2_GLOBAL_ZCAP="${TF_INKLING2_GLOBAL_ZCAP:-0}"
# Blackwell native FP4/MXFP8 block-scaled tensor cores for prefill experts (patch 0014):
# 1 = 2-term residual FP4 + MXFP8 (~8-bit activations, near-lossless); 2 = 1-term W4A4 + MXFP8; 0 = exact BF16 MMA.
export TF_INKLING2_PREFILL_TC="${TF_INKLING2_PREFILL_TC:-1}"
# FP8 tensor-core prompt attention projections (patch 0022; lossy, engine default off): prompt activations
# quantized per-row to e4m3 for native FP8 MMA (decode stays BF16). TF_INKLING2_ATTN_FP8_TC=0 for exact BF16.
export TF_INKLING2_ATTN_FP8_TC="${TF_INKLING2_ATTN_FP8_TC:-1}"
# Patches 0031-0049 (v2 + v3 from the DGX Spark recipe) are on by default in the engine; each has its own switch for an
# A/B (=0 turns it off): TF_INKLING2_DFLASH2_VCAP, _DFLASH2_HOTVOCAB, _DFLASH2_BV, _DFLASH2_BV_FULL, _PROMPT_ATTN_V2,
# _PREFILL_GLUE_V2, _PROMPT_ATTN_FA2, _LOOP_TC, _ROWS_TC, _SAMPLED_TAIL_V2, _FA2_KV8_EXPAND, _QKV3, _HEAD_BF16X,
# _PROMPT_MOE_V2, _PROMPT_MOE_V3, _DFLASH2_PRICING_V2, _LOOP_TC_R1, TF_QMMF_BN64_NAT_E4M3 and TF_CK8_3STAGE.
# The kit's vLLM serves reasoning in a `reasoning` field (its inkling reasoning parser); TensorFold names it
# reasoning_content. For Derisked both are sent (TF_REASONING_FIELD: reasoning_content, reasoning or both).
if [[ "$RERISKED" == 1 ]]; then export TF_REASONING_FIELD="${TF_REASONING_FIELD:-both}"; fi

# One stream's cache at a CONTEXT-token window. Per token: the 8 full visits' K and V (bf16: 8 x 1024 x 2 x 2 = 32,768 bytes;
# fp8: 8 x 2 x (1024 + 8 scales x 4) = 16,896 bytes); the 40 sliding visits keep fixed 1,536-row rings and 48 visits keep conv
# states (~0.24 GiB together a stream). The engine reported 1.24 GiB a stream at 32,768 tokens, which this reproduces.
# The DSpark head's global layer adds 4,096 bytes a token; DFlash2 a fixed 40 MiB ring a stream (5 layers' K and V over
# its 2,048-position window), inside the rounding. PROVISIONAL.
kv_gib() {
  local ctx=${1:-$CONTEXT} per=32768
  [[ "$KV_DTYPE" == fp8 ]] && per=16896
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  [[ "$DRAFTS" == 1 && "$DRAFTER" == dspark ]] && per=$((per + 4096))
  echo $(( (per * ctx + 268435456 + 1073741823) / 1073741824 ))
}
# GPU VRAM a start needs: weights, every stream's window, scratch slack and the VRAM reserve.
mem_need_gib() {
  local ctx=${1:-$CONTEXT}
  echo $(( WEIGHTS_GIB + PARALLEL * $(kv_gib "$ctx") + 4 + MEM_FLOOR_GIB ))
}
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
HOST_MEM_FLOOR_GIB="${HOST_MEM_FLOOR_GIB:-8}"

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-inkling2}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/inkling2-mini-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-inkling2/logs}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-15}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# size and mtime of the weight files (and the DFlash2 draft's): a change makes prepare.sh hash them again
weights_stamp() {
  local f out=""
  local -a files=("$MODEL_DIR/$SHARD_NAME" "$MODEL_DIR/$MTP_NAME")
  [[ "$DFLASH2" == 1 ]] && files+=("$DRAFTER_DIR/$DRAFTER_NAME")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR $(weights_stamp)image=$label patches=$(image_hash)"
}
