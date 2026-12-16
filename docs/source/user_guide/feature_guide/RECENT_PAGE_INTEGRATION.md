# GLM 近期页与历史 Load 交接

基线为 vLLM-Ascend `v0.34.0rc1`（`f76408ca`）和 vLLM core `v0.34.0`。适用范围为 Ascend 950、GLM IndexShare、BF16 或 FP8 E4M3FN 主 KV、128 行/页、TopK 2048、TP1/PP1/PCP1/DCP1。各 DP rank 独立维护近期页，专家可以跨卡组成 EP 组。实现源自 [kv-decode 串行交付提交](https://gitcode.com/pengshihao/kv-decode/tree/560f64a27a58f75c692c6b056d341cbaca7227ae)。

## 从 QKV 到 Load

1. 新 KV 经 RMSNorm/RoPE 后写入框架的 Resident，供原生 Host mirror 归档。目标层将 decode 前缀的新行写入本层的 T 区和每请求的近期环形页。MTP draft 使用原生 HiSparse 的生命周期。
2. IndexShare 组首按位置信息把可从 T 和近期页读取的 token 排除，再对其余有序 TopK 运行一次 Echo。组内各层共用规划结果。请求换行、重新入场、位置不连续及组内 Hot 页重新分配均会使相应的状态失效。
3. 每层用自己的 Host 和 Hot 页表将 Echo 的逻辑 miss 翻译为物理行。串行分支在主流调用 `RecentHiSparseImpl.load_history(runtime, descriptors)`。随后按原生 TopK 列序映射到 Hot、环形页和 T，交给框架 SFA。[Attention 接入点](../../../../vllm_ascend/hisparse/recent_page/attention.py) · [物理行映射](../../../../vllm_ascend/hisparse/recent_page/rows.py)

| 字段 | Load 接口约定 |
| --- | --- |
| `counts[r]` | 第 r 个 decode 请求的有效历史 miss 数，设备端 int32。 |
| `host_rows[r,j]` | 当前层 Host pool 的 0 基物理行号，从 `runtime.host_cache[src]` 读取。 |
| `hot_rows[r,j]` | 当前层 Hot 的 0 基物理行号，写入 `runtime.hot.cache[dst // 128, dst % 128]`。 |

两个行号张量的形状均为 `[本批 decode 请求数, (MTP+1) × 2048]`。每请求仅 `j < counts[r]` 有效。Load 按当前主 KV 格式拷整行字节。BF16 行为 1152 字节，FP8 行为 656 字节。各层 HMA 页间距由实际 tensor stride 决定。采用侧流时，需等组首规划和本层描述符就绪，在 SFA 读 Hot 和下一步覆写计数或复用槽前完成对应同步。

## 主 KV 的 FP8 存储

使用 Ascend 950 上框架原生的 `kv_cache_dtype=fp8`。主 KV 的 C8 行包含 512 字节 E4M3FN latent、128 字节 BF16 RoPE 和 16 字节 FP32 scale。QLI Indexer 有独立的 dtype 配置。近期页与 T 保留规范的 packed 字节，Resident、Host 和 Hot 沿用框架布局。

框架的 C8 量化路径生成 packed 行。目标层通过一次设备写入将有效行分发到 Resident、每请求的近期环形页和本轮验证使用的 T 区。QSFA 使用 BF16 query，在算子内读取量化的 latent 与 scales。近期页和 T 占用同一设备 slab 的尾部，SFA 通过 packed 行号直接访问 Hot、近期页和 T。历史 Load 使用各自内存池的物理行号。SFA 的 packed 行号由本层 stride 和 slab 偏移计算。

IndexShare 组内使用同一对 Host 和 Hot 页表的层共用行号描述符。每层按自身的 `runtime.host_cache` 和 `runtime.hot.cache` 做 Load。描述符的有效范围为当前回放内的当前 IndexShare 组，改造侧流时需要以该组下次覆写描述符为同步边界。

## 0.32 容器中的版本配套

- 在同一进程内配套使用 vLLM `0.34.0` 和本分支的 Ascend `0.34.0rc1`。0.32 core 缺少新版 worker 导入的 `vllm.v1.core.kv_cache_config_builder`。源码覆盖时，以各 rank 实际导入的包路径及版本为准。[官方 A5 Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/Dockerfile.a5)
- Hot 页需要在首次调度时预留。在 **vLLM core v0.34.0 源码树**应用随附的补丁，并启用 `hisparse_config.reserve_hot_on_admission` 和 `eager_host_mirror`。MTP0/1 的 `device_buffer_size` 为 4096，MTP2/3 为 8192。[core 配套补丁](../../../../patches/vllm/v0.34.0-hot-admission.patch)
- 原有 A5 容器已验证的组合为 Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7、Triton Ascend 3.6.0.post2、CANN 9.2.1 和 MemFabric 1.3.0。Ascend C++ 扩展、`sparse_flash_attention_vllm` 和 `hisparse_resolve_residency` 的 OPP 使用 0.34.0rc1 版本。FP8 主 KV 还使用同版本的 `kv_quant_sparse_flash_attention_vllm` OPP。MegaMoE 使用框架原生 EP 配置和 `enable_fused_mc2=2`。
- 使用框架标准 worker，由 `additional_config.recent_page_config` 选择角色。P 侧使用 `role=prefill`。FP8 主 KV 的 P、D 两侧均使用 rc1 原生的 Indexer 精度选择。BF16 主 KV 的交接配置按 checkpoint 的 `indexer.quant_type=FP8_DYNAMIC` 选择 C8 Indexer 层。D 侧 `role=decode` 同时配置 `echo_library` 和 `bf16_indexer_library` 的实际动态库路径，并提供保序 FP8 QLI 的 Python 包和对应 OPP。每个 worker 进程加载一份 Echo。验证标准为 Model Runner V2 的 `FULL_DECODE_ONLY`，启用 MTP 时 target 和 draft 均开启图回放。[配置表](../configuration/additional_config.md)
- 单独构建的算子依赖包括 road2 Echo 的 `echo_lru_qli`、BF16 dispatcher 的 `select_dual` 以及有序 FP8 QLI 及其配套 metadata。三者必须与各自的缓存和索引 ABI 配套。[Echo 源码](https://gitcode.com/pengshihao/kv-decode/tree/560f64a27a58f75c692c6b056d341cbaca7227ae/vendor/echo) · [BF16 dispatcher](https://gitcode.com/pengshihao/kv-decode/tree/560f64a27a58f75c692c6b056d341cbaca7227ae/experiments/bf16-ordered-indexer) · [FP8 QLI 的构建与补丁](https://gitcode.com/pengshihao/kv-union-test/tree/26f3d17329193fc5db9c7103a913270398eff53c)

## 迁入框架后的验证

BF16 主 KV 在两卡 950、DP2/EP2、11 层 GLM target 上与原生 HiSparse 比较贪心输出。MTP0 和 MTP3 各有 6 条请求，每条生成 16 个 token，两档各 96 个 token 逐项相等。每档观测到 90 次真实 target 整图回放，MTP3 另有 90 次 draft prefill 图和 90 次 draft decode 图回放。输入长度覆盖 19–20、145–146、2113–2114，包含超过 TopK 的历史 miss。

FP8 主 KV 验证使用 11 层 GLM target、1 层 MTP draft、MegaMoE、MTP3 和 `FULL_DECODE_ONLY`。每请求输入 125,000 个 token，target 和 draft 均回放 Graph。两卡 DP2/EP2 每卡实际同时 decode 8 条请求，每轮 32 个验证位置。四卡 DP4/EP4 每卡实际同时 decode 16 条请求，每轮 64 个验证位置。

| 规模 | 逐 token 完全一致 | 原版默认 → 近期页 target 最快设备回放 | 原版默认 → 近期页 target P50 | 原版串行 → 近期页 Load 前 P50 | 原版串行 → 近期页 Load P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 卡，每卡 8 条 | 4,160 | 9.082 → 9.590 ms | 9.362 → 9.822 ms | 1.457 → 1.666 ms | 0.058 → 0.285 ms |
| 4 卡，每卡 16 条 | 10,240 | 10.315 → 10.988 ms | 9.768 → 10.295 ms | 2.001 → 2.283 ms | 0.081 → 0.609 ms |

最快设备回放取 4 轮 CANN trace 中各轮最慢 rank 的最小值。整图 P50 使用未采集 trace 的 60 轮设备事件。Load 前按各层 `MlaPrologV3` 起点到本层 H2D gather 起点累计 11 层，Load 按 11 层 gather 核函数时长累计，两列的 P50 均排除 profiler 启动首轮。两卡对照和四卡串行对照均使用同一组卡。四卡原版默认一列取自另一组卡上的同配置运行，本轮原版默认重跑在初始化时遇到容器磁盘空间不足。四卡目标层实际回放 155–156 次，两卡为 256–257 次。

正确性对照已通过。这两个规模的 Load 前均有额外开销，串行历史 Load 在四卡 B16 的额外开销更大，FP8 版本尚未达到性能交接标准。
