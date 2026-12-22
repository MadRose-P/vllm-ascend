# vLLM 0.35 近期页 Echo Plan：接入自定义预取

在自己的分支上只取 `feat/echo-plan-035` 这一个提交。它在 Ascend `f599048` 上新增 Plan、近期页辅助函数、Echo 源码和校验脚本，不注册 attention、worker、MoE 或 Load 钩子。接入点是 [EchoGroup.resolve](../../vllm_ascend/hisparse/recent_page/plan.py)。如果要直接跑原生 HiSparse Load 和 MegaMoE 的完整对照，使用另一个分支 `feat/recent-page-native-load`。

```bash
git fetch https://github.com/MadRose-P/vllm-ascend.git refs/heads/feat/echo-plan-035
git cherry-pick FETCH_HEAD
```

已有同名模块时先对照本提交的差异，保留自己的预取、事件和消费端逻辑。只替换动态库不会改变调用方把每个 query 当成一个请求的行为。

## 先在单卡验证

在目标 950DT 的 vLLM 0.35.0、torch-npu、Triton Ascend 和 CANN 环境，从仓库根目录构建。使用本机卡池时先检查规则和租约。脚本在分配到的逻辑卡 0 上运行，无需模型权重、QLI 包或 Core 补丁。

```bash
bash csrc/recent_page_echo/build.sh
npu-run submit 1 --minutes 10 -- python3 examples/recent_page/check_mtp.py csrc/recent_page_echo/build/libsimt_vs_echo_ops.so
```

[检查脚本](check_mtp.py) 直接调用生产 Plan，同时检查原始 miss、发布后的 Host/Hot 行、每个 query 的槽号、短请求、padding、重新入场和图回放。125000 位置的请求 0 实测如下，数字为历史行数，未执行 KV 拷贝。第二个请求即使选中相同逻辑位置，也有独立页表和计数。

| MTP | 验证行数 | 完全相同的 TopK 首次 | 原样再命中 | 每行错开 512 的冷启动 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 2048 | 0 | 2048 |
| 1 | 2 | 2048 | 0 | 2560 |
| 2 | 3 | 2048 | 0 | 3072 |
| 3 | 4 | 2048 | 0 | 3584 |

## 一次调用的边界

每个 rank 的每个 target IndexShare 组常驻一个实例。初始化在图捕获外完成。B 表示该 rank 的请求容量，P 为 MTP+1。MTP3 同一请求的 4 行共享 8192 个历史槽和一套 HTD、DTH、LRU。独立 draft 层沿用其原有缓存。

```python
from vllm_ascend.hisparse.recent_page.plan import EchoGroup, EchoPlan

P = mtp + 1
C = 4096 if P <= 2 else 8192
group = EchoGroup(EchoPlan(B, P, max_model_len + 1, device, library, capacity=C), 128)

# 每步更新请求身份；每个组只由 leader 调用一次，传入全部实际验证行。
group.request_ids.copy_(generations)
group.resolve(indices, owners, ends, positions, host_table, hot_table,
              host_blocks, hot_blocks, slots, src, dst, counts)
```

- `generations` 为设备 int64[B]。0 表示空行，换请求或重新准入必须更换正代次，否则保持稳定。可用 `update_request_ids` 对接 worker。Hot 映射变化或位置跳变时会重置该请求。
- `indices` 为位置升序、零基、连续 int32[N, 2048]，尾部填 -1。不要再加一。保序 QLI 加分数用 [order_rows](../../vllm_ascend/hisparse/recent_page/ordered_rows.py) 标记截断并列项；框架原生两段升序输出用 `encode_native` 一次。N 是所有请求的验证行数，含图 padding。只传 target decode 部分。
- `owners` 为每行所属的请求下标，padding 为 -1。`ends` 为每请求 query 结束偏移，即 `query_start_loc[1:b+1]`，不带最初的 0。两者为连续 int32；`positions` 是每行的零基绝对位置。例如两条请求验证 4 行和 2 行，`owners=[0,0,0,0,1,1]`，`ends=[4,6]`。传入两条请求，不能拆成六个 Plan。
- Host/Hot 页表每请求一行，页大小 128，Hot 表至少 C/128 列。两个 blocks 参数是对应的物理页总数。组内各层共享编号，每层使用自己的 KV 基址和物理步幅。
- 预分配连续 int32 的 `slots/src/dst[N,2048]` 和 `counts[N]`，保持图回放地址有效。`slots` 是 SFA 的逐 query 逻辑映射，允许重复。历史槽为 [0,C)，近期环为 [C,C+128)，T 从 C+128 起算，-1 无效。接入方必须逐层写入 T 并维护近期页，且按 [rows.py](../../vllm_ascend/hisparse/recent_page/rows.py) 解析直读槽。仅有普通 Hot 存储时不能直接使用直读槽号。

## 如何定位重复搬运

1. [Echo 内核](../../csrc/recent_page_echo/csrc/echo/echo_lru_decode_tiles.h) 对同一请求的所有验证行合并，重复 token 复用同一槽。原始 `plan.buffers["miss_count"][r]` 只有一个计数，`miss_tokens` 和 `miss_slots` 的有效前缀是一基编号。
2. [history.py](../../vllm_ascend/hisparse/recent_page/history.py) 将这个并集切成互不重叠的 2048 行分片。每层只消费一次每个 `src[i, :counts[i]] → dst[i, :counts[i]]`，均为零基物理行。四行全相同时计数是 `[2048, 0, 0, 0]`，部分重叠例为 `[2048, 1536, 0, 0]`。不能用每行的 TopK 或重复的 `slots` 重建搬运列表。
3. 每个请求范围内 `sum(counts)` 应等于原始 miss 数。若两者正确而实际搬运更多，按 rank、步、请求、层和物理行核对提交，检查是否对每个 query 重放整份并集，或预取后又执行同步回退。不同层的 KV 内容不同，逐层各搬一次是必要的。侧流读完清单前不要覆盖缓冲区，丢弃本次 Load 后不能把未填入的槽当成下一步命中。

Echo 源码固定为 [kv-decode 的 vendor/echo](https://gitcode.com/pengshihao/kv-decode/tree/b5e8c5cf464e8b50bf9d51499c414ab9a803d8e1/vendor/echo)，树 ID 为 `748be6536b7cd48f05d746d36e084e3a612a7708`，保留原文件头。一个进程只加载一份 Echo 库。
