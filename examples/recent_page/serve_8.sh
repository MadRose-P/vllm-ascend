#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start one arm inside an existing eight-device allocation. Never select physical cards here.
set -eo pipefail
if [[ $# != 5 || ! $1 =~ ^(native|recent)$ || ! $3 =~ ^[0-3]$ || ! $4 =~ ^([1-9]|1[0-6])$ || ! $5 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash serve_8.sh native|recent MODEL_PATH MTP LOCAL_MAX_SEQS HOST_GIB_PER_RANK" >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/../.." && pwd)
mtp=$3
hot=4096
spec=()
if (( mtp >= 2 )); then hot=8192; fi
if (( mtp )); then
    spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp,\"quantization\":\"ascend\",\"enforce_eager\":false}")
fi
config='{"enable_fused_mc2":2}'
if [[ $1 == recent ]]; then
    bf="${BF_ORDERED_BUILD:-$root/../kv-decode/.local/bf16-ordered}"
    qli="$root/../kv-union-test/build/qli-ordered"
    source "$bf/opp/vendors/bfordered_transformer/bin/set_env.bash"
    source "$qli/vendors/gptv2ordered_transformer/bin/set_env.bash"
    export PYTHONPATH="$qli/python${PYTHONPATH:+:$PYTHONPATH}"
    config=$(python3 - "$root/csrc/recent_page_echo/build/libsimt_vs_echo_ops.so" "$bf/libbf16_ordered_dispatch.so" <<'PY'
import json
import sys
from pathlib import Path

echo, bf = (str(Path(p).resolve(strict=True)) for p in sys.argv[1:])
print(json.dumps({"enable_fused_mc2": 2, "recent_page_config": {
    "role": "decode", "echo_library": echo, "bf16_indexer_library": bf}}))
PY
)
fi

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_MS
exec vllm serve "$2" --trust-remote-code --quantization ascend --seed 0 \
    --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
    --max-model-len 126976 --max-num-seqs "$4" --max-num-batched-tokens 4096 \
    --block-size 128 --kv-cache-dtype fp8 --no-enable-prefix-caching \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --attention-config "{\"indexer_kv_dtype\":\"fp8\",\"hisparse_config\":{\"reserve_hot_on_admission\":true,\"eager_host_mirror\":true,\"device_buffer_size\":$hot}}" \
    --kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$5,\"transfer_backend\":\"memfabric\"}}" \
    --additional-config "$config" "${spec[@]}"
