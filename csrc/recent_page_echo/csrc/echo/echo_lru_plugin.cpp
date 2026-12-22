#include <algorithm>
#include <cstring>
#include <limits>
#include <torch/all.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "echo_lru_launch.h"
// [v2.9 环二] kernel-2 (混合基座: 壳 compress + VF 簿记) 的 host 直调声明 ——
//   坑⑤ 纪律头 (GM_ADDR + extern "C" + g++ 侧 void* 兜底)。两连发的指针面:
//   只传 11 张量 + workspace 原基址 + tiling (scratch 段定位 = kernel-2 壳内
//   单一源, 见该 cpp "workspace 段推进" 注释 —— plugin 侧零布局镜像)。
#include "echo_v2_kernel2_launch.h"

namespace {
// [v2.3 2026-10-21] flags 世代号计数器已随 flags GM 数组整体删除 (v2.2 上板:
//   gen 机制致 HitMiss 稳定回退且机理不明, hit 标记改 kernel 内 UB 现清自建,
//   见 echo_lru_kernel.h OpClassifyEvictRow 头注释) —— host 侧不再有任何
//   per-invocation 状态。

int64_t EchoCoreCount() {
  int32_t device = 0;
  TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS, "echo_lru: cannot query current device");
  int64_t cores = 0;
  auto ret = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
  TORCH_CHECK(ret == ACL_SUCCESS && cores > 0, "echo_lru: cannot query vector cores, ret=", ret);
  return cores;
}

// [2026-11-18 offload-host] 每调用 host 开销削减（QLI→plan 连接延迟）：
//   ①core count 是设备常量 —— 原先每次 op 调用都 aclrtGetDevice/GetDeviceInfo；
//   ②tilingDev 原先每次 at::empty+memcpy+**同步 H2D**（stream 有在飞任务时
//     会阻塞到队列排空，把 plan launch 串行到 QLI 之后）。
//   两者都做线程级缓存：shape 不变（serving 稳态）时零 runtime 查询、零 H2D。
//   tiling 内容按 memcmp 判等（Check 的 EchoLruTiling 零初始化、padding 恒 0）；
//   shape 变化时重建一次（同步 copy 与后续 kernel 同 stream，天然有序）。
struct EchoTilingCache {
  at::Tensor dev;
  ascend_kernel::EchoLruTiling tiling{};
  c10::DeviceIndex device = -1;
  bool valid = false;
};

int64_t CachedCoreCount() {
  int32_t device = 0;
  TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS, "echo_lru: cannot query current device");
  static thread_local int32_t cachedDevice = -1;
  static thread_local int64_t cachedCores = 0;
  if (cachedDevice != device || cachedCores <= 0) {
    int64_t cores = 0;
    auto ret = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
    TORCH_CHECK(ret == ACL_SUCCESS && cores > 0, "echo_lru: cannot query vector cores, ret=", ret);
    cachedDevice = device;
    cachedCores = cores;
  }
  return cachedCores;
}

const at::Tensor& CachedTilingDev(const at::Tensor& like,
                                  const ascend_kernel::EchoLruTiling& tiling) {
  static thread_local EchoTilingCache cache;
  const auto deviceIndex = like.device().index();
  if (!cache.valid || cache.device != deviceIndex ||
      std::memcmp(&cache.tiling, &tiling, sizeof(tiling)) != 0) {
    at::Tensor cpu = at::empty({static_cast<int64_t>(sizeof(tiling))},
                               at::TensorOptions().dtype(at::kByte));
    std::memcpy(cpu.data_ptr(), &tiling, sizeof(tiling));
    cache.dev = cpu.to(like.device(), false);
    cache.tiling = tiling;
    cache.device = deviceIndex;
    cache.valid = true;
  }
  return cache.dev;
}

bool DecodeTileShape(int64_t requests, int64_t positions, int64_t topk, int64_t capacity,
                     int64_t maxToken, bool specEnabled) {
  return !specEnabled && requests <= 32 && positions <= 4 && topk == 2048 &&
         capacity >= topk && capacity <= 8192 && maxToken <= (1 << 24);
}

ascend_kernel::EchoLruTiling Check(const at::Tensor& pos, const at::Tensor& spl, const at::Tensor& resetMask, const at::Tensor& htd, const at::Tensor& dth, const at::Tensor& lru, const at::Tensor& freeSlots, const at::Tensor& avail, const at::Tensor& fifo, const at::Tensor& fresh, const at::Tensor& curSlots, const at::Tensor& missCount, const at::Tensor& missTokens, const at::Tensor& missSlots, const at::Tensor& workspace, int64_t blocks, bool specEnabled, bool npu) {
  // [v3.0 环一 2026-11-02] R 语义拆分 (规格 docs/echo_mtp_form_spec.md §5):
  //   tokens = pos 行数 (张量域 [num_tokens, topk]), requests = htd 行数
  //   (kernel 行域 [requests, max_token]), positions = tokens/requests
  //   (整除断言 —— 形状即契约载体, op schema 零变化; host 布局保证同 request
  //   的 P 个 token 行连续分组 [r·P,(r+1)·P), kernel 侧展平行距 P·topkDim 即
  //   其逆映射)。P=1 时两域同值 = mtp=0 退化恒等 (现行全部基准形态)。
  TORCH_CHECK(pos.dim() == 2 && pos.size(0) > 0 && pos.size(1) > 0,
              "echo_lru: pos must have shape [num_tokens, topk]");
  const int64_t tokens = pos.size(0), topk = pos.size(1);
  TORCH_CHECK(htd.dim() == 2 && htd.size(0) > 0 && htd.size(1) > 1,
              "echo_lru: invalid htd shape");
  const int64_t requests = htd.size(0), maxToken = htd.size(1);
  TORCH_CHECK(tokens % requests == 0,
              "echo_lru: pos rows (num_tokens=", tokens,
              ") must be divisible by htd rows (requests=", requests, ")");
  const int64_t positions = tokens / requests;
  TORCH_CHECK(topk <= 65535, "echo_lru: v3.2 k1-ws requires topk <= 65535 (MrgSort lens domain)");
  TORCH_CHECK(dth.dim() == 2 && dth.size(0) == requests, "echo_lru: invalid dth shape");
  const int64_t capacity = dth.size(1) - 1;
  const bool tileShape = DecodeTileShape(requests, positions, topk, capacity, maxToken, specEnabled);
  TORCH_CHECK(positions == 1 || positions == 2 || positions == 4 || (positions == 3 && tileShape) || (positions >= 5 && positions <= 8),
              "echo_lru: unsupported position count for this shape: ", positions);
  TORCH_CHECK(htd.scalar_type() != at::kShort || tileShape,
              "echo_lru: int16 HTD requires ordered tiled decode, topk=2048 and capacity=2048..8192");
  TORCH_CHECK(capacity > 0 && capacity <= ascend_kernel::ARGTOPK_B_MAX,
              "echo_lru: capacity must be in [1, 16384]");
  // [2026-11-18 S2] P=8 的 freeIdx/victim 窗口 = flatDim = P·topk：
  //   ① flatDim ≤ capacity（窗口必须落在 ubT=B 词内；生产 capacity=P·topk）；
  //   ② freeStackSize = capacity + min(topk,capacity) ≥ flatDim（新受害者段
  //      最大 = raw miss ≤ P·topk）。
  if (positions > 4) {
    TORCH_CHECK(positions * topk <= capacity,
                "echo_lru: P=5..8 requires capacity >= P*topk (flatDim victim window); got ",
                positions * topk, " > ", capacity);
    TORCH_CHECK(capacity + std::min<int64_t>(topk, capacity) >= positions * topk,
                "echo_lru: P=5..8 requires capacity+topk >= P*topk; got capacity=",
                capacity, " topk=", topk);
  }
  const int64_t limit = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(tokens <= limit && requests <= limit && topk <= limit && maxToken <= limit &&
              // [v3.0] flat 查询域 (pos/curSlots/miss 三件 + freeIdx/rawSlots/
              //   wsMissRank scratch 段) 的 32 位索引界
              tokens <= limit / topk &&
              requests <= limit / maxToken &&
              // [v2.9.3] lru 行距 = capacity+ECHO_LRU_ROW_PAD (B+8, 对齐化) ——
              //   该界覆盖 dth/wsCumsum (B+1) 与 lru (B+8) 两类 flat 索引
              //   (pitch 界更紧, 对旧两项仍安全)。
              requests <= limit / (capacity + ascend_kernel::ECHO_LRU_ROW_PAD) &&
              requests <= limit / (capacity + std::min(topk, capacity)),
              "echo_lru: shape exceeds 32-bit kernel indexing");
  // [v3.0] kernel grid 按 request 行域分块 (rowsPerCore/tailRows 的行 = request)
  TORCH_CHECK(blocks > 0 && blocks <= requests, "echo_lru: invalid block count");
  const int64_t chunk = (requests + blocks - 1) / blocks;
  TORCH_CHECK((blocks - 1) * chunk < requests, "echo_lru: last block would be empty; use echo_partition");
  // [2026-11-18 P=8] B=16384 只支持 1 行/核（k2 K2-C 共享区的 UB 预算：
  //   rpc=2 时 150.5+64 ≈ 214.5 KiB 超 192；生产 rows=32/blocks=32 恒 rpc=1）。
  TORCH_CHECK(!(capacity > 8192 && chunk > 1),
              "echo_lru: capacity>8192 requires 1 row per core (blocks >= requests); got rows/core=",
              chunk);
  auto tensor = [&](const at::Tensor& value, at::ScalarType type,
                    at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(value.scalar_type() == type && value.sizes() == shape && value.is_contiguous(),
                "echo_lru: shape/dtype/contiguity mismatch for ", name);
    TORCH_CHECK(value.device() == pos.device(), "echo_lru: tensors must share a device");
  };
  tensor(pos, at::kInt, {tokens, topk}, "pos");
  tensor(spl, at::kInt, {requests}, "spl");
  tensor(resetMask, at::kByte, {requests}, "reset_mask");
  tensor(htd, htd.scalar_type() == at::kShort ? at::kShort : at::kInt, {requests, maxToken}, "htd");
  tensor(dth, at::kInt, {requests, capacity + 1}, "dth");
  // [v2.9.3] lru 行距对齐化 (刀③): B+1 → B+ECHO_LRU_ROW_PAD (4097 → 4104,
  //   8 词死垫区) —— 垫后 4104×4B=16416B 恰 32 的倍数, kernel-2 壳 compress
  //   的 CopyIn MTE 直读 lru 行合法 (kernel-1 的 w 拷贝/w scratch 退役)。
  //   dth 行距仍 B+1 不动 (其 [0,B] 槽位被 flags clamp 的 sv<=B 路径读取)。
  tensor(lru, at::kInt, {requests, capacity + ascend_kernel::ECHO_LRU_ROW_PAD}, "lru");  // [v2] 秩→槽位顺序数组 (v1: pri 时间戳)
  tensor(freeSlots, at::kInt, {requests, capacity + std::min(topk, capacity)}, "free_slots");
  tensor(avail, at::kInt, {requests}, "avail");
  tensor(fifo, at::kInt, {requests}, "fifo");
  tensor(fresh, at::kByte, {requests}, "fresh");   // [v2.6] 持久状态: init 置 1、decode 清 0 (per request)
  tensor(curSlots, at::kInt, {tokens, topk}, "current_slots");
  // [v3.0 环三 §4-v2] compact 三件 (miss 四件退役, 规格 docs/echo_mtp_form_spec.md
  //   末节 owner 拍板): missCount [requests] + missTokens/missSlots [requests,
  //   flatDim] (flatDim = positions·topk 从 pos/htd 形状派生 —— 形状即契约
  //   载体的延续; -1 尾填由 kernel-2 OpCompactTail2/装载体保证全宽)。
  //   32 位索引界: requests·flatDim = tokens·topk ≤ limit/topk 已覆盖。
  tensor(missCount, at::kInt, {requests}, "miss_count");
  tensor(missTokens, at::kInt, {requests, positions * topk}, "miss_tokens");
  tensor(missSlots, at::kInt, {requests, positions * topk}, "miss_slots");
  const uint64_t required = EchoWorkspaceElements(requests, tokens, topk, capacity, blocks);
  TORCH_CHECK(required <= uint64_t(limit) && workspace.dim() == 1 &&
              workspace.numel() >= static_cast<int64_t>(required) &&
              workspace.scalar_type() == at::kInt && workspace.is_contiguous() &&
              workspace.device() == pos.device(), "echo_lru: workspace is invalid or too small");
  if (npu) {
    TORCH_CHECK(pos.device().type() == c10::DeviceType::PrivateUse1, "echo_lru: expected NPU");
  }
  ascend_kernel::EchoLruTiling tiling{};
  tiling.blockNum = blocks;
  tiling.rowsPerCore = chunk;
  tiling.tailRows = requests - chunk * (blocks - 1);
  tiling.numRequests = requests;
  tiling.numTokens = tokens;
  tiling.topkBufferB = capacity;
  tiling.freeStackSize = capacity + std::min(topk, capacity);
  tiling.maxModelLenP1 = maxToken;
  tiling.topkDim = topk;
  tiling.effTopk = std::min(topk, capacity);
  tiling.specPositions = positions;
  tiling.specEnabled = specEnabled;
  tiling.argtopkDebugRow = 0xFFFFFFFFu;
  tiling.argtopkGroupThreads = ascend_kernel::ARGTOPK_GROUP_THREADS;
  return tiling;
}

template<bool FromQli>
void EchoMeta(const at::Tensor& pos, const at::Tensor& spl, const at::Tensor& resetMask, const at::Tensor& htd, const at::Tensor& dth, const at::Tensor& lru, const at::Tensor& freeSlots, const at::Tensor& avail, const at::Tensor& fifo, const at::Tensor& fresh, const at::Tensor& curSlots, const at::Tensor& missCount, const at::Tensor& missTokens, const at::Tensor& missSlots, const at::Tensor& workspace, int64_t blocks, bool specEnabled) {
  const auto tiling = Check(pos, spl, resetMask, htd, dth, lru, freeSlots, avail, fifo, fresh, curSlots, missCount, missTokens, missSlots, workspace, blocks, specEnabled, false);
  TORCH_CHECK(!FromQli || DecodeTileShape(tiling.numRequests, tiling.specPositions, tiling.topkDim,
                                          tiling.topkBufferB, tiling.maxModelLenP1, specEnabled),
              "echo_lru_qli requires ordered tiled decode");
}

template<bool FromQli>
void EchoNpu(const at::Tensor& pos, const at::Tensor& spl, const at::Tensor& resetMask, const at::Tensor& htd, const at::Tensor& dth, const at::Tensor& lru, const at::Tensor& freeSlots, const at::Tensor& avail, const at::Tensor& fifo, const at::Tensor& fresh, const at::Tensor& curSlots, const at::Tensor& missCount, const at::Tensor& missTokens, const at::Tensor& missSlots, const at::Tensor& workspace, int64_t blocks, bool specEnabled) {
  const c10::OptionalDeviceGuard guard(pos.device());
  const auto tiling = Check(pos, spl, resetMask, htd, dth, lru, freeSlots, avail, fifo, fresh, curSlots, missCount, missTokens, missSlots, workspace, blocks, specEnabled, true);
  const auto vectorCores = CachedCoreCount();
  TORCH_CHECK(blocks <= vectorCores, "echo_lru: block count exceeds available vector cores");
  const bool compact = htd.scalar_type() == at::kShort;
  const bool tiled = DecodeTileShape(tiling.numRequests, tiling.specPositions, tiling.topkDim,
                                     tiling.topkBufferB, tiling.maxModelLenP1, specEnabled);
  const uint32_t shards = tiled ? std::max<int64_t>(1, vectorCores / tiling.numRequests) : 0;
  TORCH_CHECK(!FromQli || tiled, "echo_lru_qli requires ordered tiled decode");
  at::Tensor tilingDev;
  if (!tiled) tilingDev = CachedTilingDev(pos, tiling);
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  // [v3.2 k1-ws 2026-11-13] **三连发 → 二连发（k0 退役）**：k1-ws 的驻留驱动
  //   扫描直读 dth/lru（workspace sortedBuffer 三段不再被任何 kernel 消费——
  //   段保留 = 布局零改义务，k2 壳段推进照做）⟹ launch_echo_v2_sort 调用移除
  //   （k0 的 TU/CMake 构建条目保留留档、仅断开发射；profile_kernel.py 的
  //   三元聚合同步改二元）。**同一 stream 顺序两调 = 保序的唯一依据**（v2.9
  //   两连发论证的延续）：kernel 边界 = GM 可见性（k1-ws 的 masks/counts/
  //   handoff/numMisses/freeSize/curSlots 对 k2 可见）。
  // [v3.2 launch 形态] blockDim 退役（混合 TU 三参 launch：帧线程数 = kernel
  //   侧常量 ECHO_WS_VF_THREADS=512 —— 原 ceil(topk/4) 自适应随纯 SIMT 形态
  //   退役；t512 消融甜点由常量钉死）；B/topkDim/specPositions = launch 内
  //   dynUB 计算标量（ECHO_WS_ELEMS 单一源，值与 kernel 从 tiling 读到恒等）。
  auto launch = [=]() -> int {
    launch_echo_lru(htd.data_ptr(), dth.data_ptr<int32_t>(), lru.data_ptr<int32_t>(),
                    freeSlots.data_ptr<int32_t>(), avail.data_ptr<int32_t>(), fifo.data_ptr<int32_t>(),
                    pos.data_ptr<int32_t>(), spl.data_ptr<int32_t>(),
                    resetMask.data_ptr<uint8_t>(),
                    fresh.data_ptr<uint8_t>(),
                    curSlots.data_ptr<int32_t>(), missCount.data_ptr<int32_t>(),
                    missTokens.data_ptr<int32_t>(), missSlots.data_ptr<int32_t>(),
                    workspace.data_ptr(), tiled ? nullptr : tilingDev.data_ptr(),
                    tiling.topkBufferB, tiling.topkDim, tiling.specPositions,
                    tiling.maxModelLenP1, compact, shards, tiling.numRequests, blocks, FromQli, reinterpret_cast<void*>(stream));
    if (shards != 0) return 0;
    // [v2.9→v3.2] decode 二连发的第二发: kernel-2 (echo_v2_kernel2, 混合基座
    //   壳 compress + VF 簿记; 规格 docs/echo_v29_conversion_spec.md §2)。
    //   **同一 stream 顺序两调 = 保序的唯一依据** (kernel 边界 = GM 可见性,
    //   v2.6 init→decode 同款) —— kernel-1-ws 写的 masks/counts/handoff/
    //   numMisses/freeSize/curSlots 对 kernel-2 可见。
    //   Python 派发面零变化 (schema/张量集合不变, kernel 拆分是 .so 内部事)。
    //   [v3.0 环一] kernel-2 壳读 tiling.numTokens 为行域 R —— P=1 与
    //   numRequests 同值零影响; P>1 的位置环/展平消费 (壳段推进第五镜像) =
    //   环二同步点 (见 kernel.h Init 镜像注释)。
    //   [scratch 指针计算] 本连发只传 workspace 原基址 —— 段定位 (freeIdx/
    //   rawSlots/wsMissRank/numMisses/freeSize/masks/counts/handoff) 在
    //   kernel-2 壳内做 (逐字镜像 kernel.h Init 的切段推进, 单一源论证见
    //   echo_v2_kernel2.cpp "workspace 段推进" 注释): EchoWorkspaceLayoutOf
    //   只覆盖 5 个段 offset, 四个簿记段 (numMisses/freeSize/rawSlots/
    //   wsMissRank) 无 host 单一源 —— plugin 侧 ±R 算术推导 = 三镜像外新增
    //   无对账副本, 故收回 host 侧计算 (它仍在 Check() 的 workspace 容量校验
    //   EchoWorkspaceElements 里服役, 单一源不失效)。B/topkDim/rowsPerCore
    //   = launch 侧 dynUB 计算标量 (值与 kernel 从 tiling 读到恒等, 单一源
    //   = Check 构造的同一 tiling)。blockNum 与 kernel-1 同 grid (handoff
    //   逐块 1:1 的前提); kernel-2 无 blockDim 概念 (壳无线程维, VF = 编译
    //   期常量 512)。
    launch_echo_v2_kernel2(lru.data_ptr<int32_t>(), dth.data_ptr<int32_t>(),
                           htd.data_ptr<int32_t>(), freeSlots.data_ptr<int32_t>(),
                           avail.data_ptr<int32_t>(), fifo.data_ptr<int32_t>(),
                           pos.data_ptr<int32_t>(), curSlots.data_ptr<int32_t>(),
                           missCount.data_ptr<int32_t>(), missTokens.data_ptr<int32_t>(),
                           missSlots.data_ptr<int32_t>(), workspace.data_ptr(),
                           tilingDev.data_ptr(), tiling.topkBufferB, tiling.topkDim,
                           tiling.rowsPerCore, blocks,
                           reinterpret_cast<void*>(stream));
    return 0;
  };
  at_npu::native::OpCommand::RunOpApi("EchoLru", launch);
}

// [v2.6-P1 2026-10-23] init 算子 (cold 方案第一层, §9.28): 把 reset 语义摘出
//   decode 关键路径 —— vllm-ascend 准入时调用 (或基准 cold 口径的计时窗外),
//   写与 in-kernel reset 逐位一致的初始态 + fresh 置位 (kernel 侧
//   echo_lru_init_kernel 头注释有完整论证)。tiling 复用 EchoLruTiling (reset
//   只需六字段); blockDim 定 512 (与生产 decode 一致, reset 是带宽型 t1024 曾
//   持平 §9.21)。
ascend_kernel::EchoLruTiling InitCheck(const at::Tensor& initMask, const at::Tensor& htd, const at::Tensor& dth, const at::Tensor& lru, const at::Tensor& freeSlots, const at::Tensor& avail, const at::Tensor& fifo, const at::Tensor& fresh, int64_t blocks, bool npu) {
  TORCH_CHECK(htd.dim() == 2 && htd.size(0) > 0 && htd.size(1) > 1,
              "echo_lru_init: invalid htd shape");
  const int64_t rows = htd.size(0), maxToken = htd.size(1);
  TORCH_CHECK(dth.dim() == 2 && dth.size(0) == rows, "echo_lru_init: invalid dth shape");
  const int64_t capacity = dth.size(1) - 1;
  TORCH_CHECK(capacity > 0 && capacity <= ascend_kernel::ARGTOPK_B_MAX,
              "echo_lru_init: capacity must be in [1, 16384]");
  const int64_t freeStack = freeSlots.size(1);
  const int64_t limit = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(rows <= limit && maxToken <= limit && freeStack <= limit &&
              rows <= limit / maxToken &&
              // [v2.9.3] 同 Check(): pitch 界覆盖 dth (B+1) 与 lru (B+8)。
              rows <= limit / (capacity + ascend_kernel::ECHO_LRU_ROW_PAD) &&
              rows <= limit / freeStack,
              "echo_lru_init: shape exceeds 32-bit kernel indexing");
  TORCH_CHECK(blocks > 0 && blocks <= rows, "echo_lru_init: invalid block count");
  const int64_t chunk = (rows + blocks - 1) / blocks;
  TORCH_CHECK((blocks - 1) * chunk < rows, "echo_lru_init: last block would be empty; use echo_partition");
  auto tensor = [&](const at::Tensor& value, at::ScalarType type,
                    at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(value.scalar_type() == type && value.sizes() == shape && value.is_contiguous(),
                "echo_lru_init: shape/dtype/contiguity mismatch for ", name);
    TORCH_CHECK(value.device() == htd.device(), "echo_lru_init: tensors must share a device");
  };
  tensor(initMask, at::kByte, {rows}, "init_mask");
  tensor(htd, htd.scalar_type() == at::kShort ? at::kShort : at::kInt, {rows, maxToken}, "htd");
  tensor(dth, at::kInt, {rows, capacity + 1}, "dth");
  // [v2.9.3] lru 行距对齐化 (B+8, 同 Check(); init 态的 lru 全行清零含死垫区
  //   —— OpResetDthLru 写宽 [0,PITCH), compare.py init-golden 的 -777 整张量
  //   污染由它洗掉)。
  tensor(lru, at::kInt, {rows, capacity + ascend_kernel::ECHO_LRU_ROW_PAD}, "lru");
  tensor(freeSlots, at::kInt, {rows, freeStack}, "free_slots");
  TORCH_CHECK(freeStack >= capacity, "echo_lru_init: free stack must cover capacity");
  tensor(avail, at::kInt, {rows}, "avail");
  tensor(fifo, at::kInt, {rows}, "fifo");
  tensor(fresh, at::kByte, {rows}, "fresh");
  if (npu) {
    TORCH_CHECK(htd.device().type() == c10::DeviceType::PrivateUse1, "echo_lru_init: expected NPU");
  }
  ascend_kernel::EchoLruTiling tiling{};
  tiling.blockNum = blocks;
  tiling.rowsPerCore = chunk;
  tiling.tailRows = rows - chunk * (blocks - 1);
  // [v3.0 环一] init 侧行域 = requests (htd 行; 旧 R 语义归 numRequests)。
  //   numTokens 退化为同值 (init 无 pos 张量, token 域不可派生; init kernel
  //   不读本字段); specPositions 恒 1 (init/reset 语义与 P 无关)。
  tiling.numRequests = rows;
  tiling.numTokens = rows;
  tiling.topkBufferB = capacity;
  tiling.freeStackSize = freeStack;
  tiling.maxModelLenP1 = htd.scalar_type() == at::kShort ? 0 : maxToken;
  tiling.specPositions = 1u;
  // topkDim/effTopk/specEnabled 等 reset 不依赖的字段置 0 (kernel 侧不读)。
  tiling.specEnabled = 0;
  tiling.argtopkDebugRow = 0xFFFFFFFFu;
  tiling.argtopkGroupThreads = ascend_kernel::ARGTOPK_GROUP_THREADS;
  return tiling;
}

void EchoInitMeta(const at::Tensor& initMask, const at::Tensor& htd, const at::Tensor& dth, const at::Tensor& lru, const at::Tensor& freeSlots, const at::Tensor& avail, const at::Tensor& fifo, const at::Tensor& fresh, int64_t blocks) {
  InitCheck(initMask, htd, dth, lru, freeSlots, avail, fifo, fresh, blocks, false);
}

void EchoInitNpu(const at::Tensor& initMask, const at::Tensor& htd, const at::Tensor& dth, const at::Tensor& lru, const at::Tensor& freeSlots, const at::Tensor& avail, const at::Tensor& fifo, const at::Tensor& fresh, int64_t blocks) {
  const c10::OptionalDeviceGuard guard(htd.device());
  const auto tiling = InitCheck(initMask, htd, dth, lru, freeSlots, avail, fifo, fresh, blocks, true);
  TORCH_CHECK(blocks <= CachedCoreCount(), "echo_lru_init: block count exceeds available vector cores");
  const at::Tensor& tilingDev = CachedTilingDev(htd, tiling);
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto launch = [=]() -> int {
    // [v3.2] init launch：blockDim 退役（帧线程数 = kernel 侧常量 512；dynUB =
    //   kernel.h ECHO_WS_INIT_UB_BYTES 单一源）。
    launch_echo_lru_init(htd.data_ptr(), dth.data_ptr<int32_t>(),
                         lru.data_ptr<int32_t>(), freeSlots.data_ptr<int32_t>(),
                         avail.data_ptr<int32_t>(), fifo.data_ptr<int32_t>(),
                         fresh.data_ptr<uint8_t>(), initMask.data_ptr<uint8_t>(),
                         tilingDev.data_ptr(), blocks, reinterpret_cast<void*>(stream));
    return 0;
  };
  at_npu::native::OpCommand::RunOpApi("EchoLruInit", launch);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(sparse_kv_plan_op, m) {
  m.def("echo_lru_core_count() -> int", EchoCoreCount);
  const std::string arguments = "(Tensor pos, Tensor spl, Tensor reset_mask, Tensor(a!) htd, "
        "Tensor(b!) dth, Tensor(c!) lru, Tensor(d!) free_slots, Tensor(e!) avail, "
        "Tensor(f!) fifo, Tensor(g!) fresh, Tensor(h!) current_slots, "
        "Tensor(i!) miss_count, Tensor(j!) miss_tokens, Tensor(k!) miss_slots, "
        "Tensor(l!) workspace, int blocks, bool spec_enabled) -> ()";
  m.def(("echo_lru" + arguments).c_str());
  m.def(("echo_lru_qli" + arguments).c_str());
}
TORCH_LIBRARY_IMPL(sparse_kv_plan_op, Meta, m) {
  m.impl("echo_lru", EchoMeta<false>);
  m.impl("echo_lru_qli", EchoMeta<true>);
}
TORCH_LIBRARY_IMPL(sparse_kv_plan_op, PrivateUse1, m) {
  m.impl("echo_lru", EchoNpu<false>);
  m.impl("echo_lru_qli", EchoNpu<true>);
}

// [v2.6-P1] init 算子独立 FRAGMENT 块 (先例 = 同 .so simt 侧 sparse_kv_plan 的
//   独立注册): 只写六个状态张量 + fresh, 无输入张量/输出/workspace —— 准入期
//   一次性调用, decode 主算子 schema 不受影响。
TORCH_LIBRARY_FRAGMENT(sparse_kv_plan_op, m) {
  m.def("echo_lru_init(Tensor init_mask, Tensor(a!) htd, Tensor(b!) dth, "
        "Tensor(c!) lru, Tensor(d!) free_slots, Tensor(e!) avail, Tensor(f!) fifo, "
        "Tensor(g!) fresh, int blocks) -> ()");
}
TORCH_LIBRARY_IMPL(sparse_kv_plan_op, Meta, m) { m.impl("echo_lru_init", EchoInitMeta); }
TORCH_LIBRARY_IMPL(sparse_kv_plan_op, PrivateUse1, m) { m.impl("echo_lru_init", EchoInitNpu); }
