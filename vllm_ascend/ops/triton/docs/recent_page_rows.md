# GLM IndexShare recent-page rows

The Ascend 950 HiSparse backend separates current verification rows from each request's 128-row recent page and historical Hot pages. The [integration notes](../../../../docs/source/user_guide/feature_guide/RECENT_PAGE_INTEGRATION.md) describe the storage, external operator contracts and graph configuration.

`order_rows` tags cutoff ties for FP8 decode. For prefill and draft rows it restores native SFA order with a stable partition in the same kernel. Short rows keep their original order and padding.

`advance_recent` checks Hot page mappings while advancing the request window. A changed mapping, request or discontinuous position resets Echo for that request. `pack_rows` preserves ascending historical positions and the indexer's original cutoff-tie order. `restore_slots` scatters the results into SFA column order. `publish_history` splits each request’s miss union across its actual query span and converts one-based Echo token and slot IDs through separate, strided Host and Hot page tables. Padding or an invalid page produces a physical row of -1.

`LayerRows.retain` copies the current BF16 rows to the request's ring. `attention_rows` and `LayerRows.pack` select historical, recent and current KV for SFA. Latent and RoPE widths are 512 and 64. The kernels operate on device inputs during graph capture and replay.

`PackedLayerRows.write` copies native C8 payload bytes to Resident, T and the live request's ring. `attention_rows` uses the physical Hot stride and the direct bank's slab offset in units of packed rows. The C8 path compacts valid indices in their original order before calling native QSFA.

The [device regression](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_recent_page_rows.py) checks noncontiguous page tables, request-local miss counts, numbering, padding, and byte-preserving C8 addressing.
