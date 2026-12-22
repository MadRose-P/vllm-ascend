# GLM recent pages with native HiSparse loads

## Feature introduction

This experimental option replaces residency planning for GLM IndexShare target decode on Ascend 950. It keeps the current verification rows in T and up to 128 recent positions per request in a ring. Only older selections enter Echo's historical LRU.

### Working principle

The leader runs the ordered Indexer and resolves the group's historical misses on the native copy stream. Each request has one compact miss list. The resolver splits it into chunks of at most 2048 rows using the actual query boundaries. It writes the zero-based Host and Hot row IDs and counts into Core's shared swap buffers, including zero counts for padding. Members use Core's shared page geometry. The layer's own packed KV base determines the addresses used by attention.

Both configurations call Core's `swap_in`. Core schedules the same compact gather, group prefetch and consumer waits. It also owns Host mirroring and draft KV. This branch does not install projection or MoE load hooks.

### Usage scenarios

Compare native and recent-page residency planning for GLM-5.2 on identical inputs, with native MegaMoE enabled. Capture each configuration in its own process.

### Constraints and limitations

Use vLLM 0.35.0 with the [Hot admission patch](../../../../patches/vllm/v0.35.0-hot-admission.patch). It adds an opt-in reservation for local prefill and reports newly admitted requests to invalidate recycled rows. Use the same reservation in both runs. The experiment assumes TP1, PP1, PCP1, DCP1, Top-2048, 128-row pages, at most 32 requests per rank, and MTP0 through MTP3. The local two-card test uses FP8 main KV. BF16 uses a separate row packer.

## Feature usage

### Environment preparation

Use the [eight-card handoff](../../../../examples/recent_page/EIGHT_CARD.md) to build the pinned dependencies, apply the Core patch and start separate native and recent-page instances. The [standalone Echo Plan](../../../../examples/recent_page/README.md) can also be used with a custom loader. All target verification rows of a request share a single LRU and a deduplicated miss list. The standalone check does not require model weights.

### Usage example

Use the [HiSparse setup](hisparse.md) with Model Runner V2, FP8 Indexer, `eager_host_mirror=true`, `reserve_hot_on_admission=true`, and `device_buffer_size=8192` for MTP3. Enable expert parallelism and use `FULL_DECODE_ONLY` for the target and draft. Supply this additional config for the candidate, replacing the paths with your builds.

```json
{
  "enable_fused_mc2": 2,
  "recent_page_config": {
    "role": "decode",
    "echo_library": "/path/to/libsimt_vs_echo_ops.so",
    "bf16_indexer_library": "/path/to/libbf16_ordered_dispatch.so"
  }
}
```

For the native run use `{"enable_fused_mc2": 2}` and native Indexer operators.

### Verifying the feature

Compare all generated token IDs per request. Check actual MegaMoE calls, target graph replays, and nonempty history loads on prompts longer than 2048. Measure the planning interval and the gather interval separately. A correctness run alone cannot establish a speedup.

## Configuration parameters

The `recent_page_config.role` default is `off`. Select `decode` for target planning. The `prefill` role uses the native path. The two library paths are required only for decode. Use 4096 Hot rows for MTP0/1 and 8192 for MTP2/3.
