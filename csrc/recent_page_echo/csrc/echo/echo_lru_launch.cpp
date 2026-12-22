// [2026-11-16 首板修复] include 顺序对齐仓库惯例（echo_v2_sort_tu.cpp L36-37
//   同款：kernel_operator.h 先、launch.h 后）——kernel.h 引入 kernel_operator
//   先定义 GM_ADDR (__gm__ uint8_t*) ⟹ launch.h 的 #ifndef 守卫跳过 void*
//   回落定义 ⟹ 双定义警告消除（v3.2 翻新时顺序写反）。编译域不变（同 TU）。
#include "echo_lru_kernel.h"
#include "echo_lru_decode_tiles.h"
#include "echo_lru_launch.h"

// [v3.2 k1-ws 2026-11-13] launch 实体：三参形态 <<<blockNum, dynUB, stream>>>
//   （k0/k2 同款；纯 SIMT 的 <<<blockNum, blockDim, 0, stream>>> 随 TU 混合化
//   退役——echo_lru_kernel.h 文件头 [launch 形态] 块）。dynUB = ECHO_WS_ELEMS
//   单一源宏（kernel.h）—— 与壳内 pipe.InitBuffer(wsBuf, ECHO_WS_ELEMS(...)·4)
//   同一公式（两处漂移 = 设备错误级静默陷阱，k2 echo_v2_ub_bytes 同款纪律；
//   host 侧在此展开 = 任务点名的 "host/device 双写同步义务" 的落点）。
//   B/topkDim/specPositions = plugin 传的 host 标量（值与 kernel 从 tiling
//   读到恒等——同一 tiling 张量单一源，k2 launch 同款论证）。
void launch_echo_lru(GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR freeSlots,
                     GM_ADDR avail, GM_ADDR fifo, GM_ADDR pos, GM_ADDR spl,
                     GM_ADDR resetMask, GM_ADDR fresh, GM_ADDR curSlots,
                     GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
                     GM_ADDR workspace, GM_ADDR tiling,
                     uint32_t B, uint32_t topkDim, uint32_t specPositions,
                     uint32_t cols, bool compact, uint32_t shards, uint32_t requests, uint32_t blockNum, bool fromQli, void* stream) {
  if (shards != 0) {
    const uint32_t n = topkDim * specPositions;
    echo_lru_prepare<<<requests * shards, ascend_kernel::prepareTileBytes, stream>>>(
        htd, dth, pos, workspace, avail, resetMask, n, B, cols, shards, compact, fromQli);
    const uint32_t scratchWords = 2 * n + (3 * n > 2 * B + 72 ? 3 * n : 2 * B + 72) + B;
    const uint32_t words = ((scratchWords > 4 * n ? scratchWords : 4 * n) + 7) & ~7u;
    echo_lru_commit<<<requests, words * sizeof(int32_t), stream>>>(
        htd, dth, lru, freeSlots, avail, fifo, workspace, resetMask, fresh, curSlots,
        missCount, missTokens, missSlots, specPositions, topkDim, B, cols, words, compact, fromQli ? ascend_kernel::qliPaddingKey : 0);
    return;
  }
  echo_lru_kernel<<<blockNum,
                    // [2026-11-18 P=8] 2×4 分块：workset 按块内 Pl = min(P,4)；
                    //   P≤4 时与 specPositions 恒等。
                    ascend_kernel::echo_ws_elems(topkDim, B,
                        (specPositions > 4u) ? 4u : specPositions) * sizeof(int32_t),
                    stream>>>(
      htd, dth, lru, freeSlots, avail, fifo, pos, spl, resetMask, fresh, curSlots,
      missCount, missTokens, missSlots, workspace, tiling);
}

// [v2.6-P1→v3.2] init 算子 launch：blockDim 退役（帧线程数 = kernel 侧常量
//   512）；dynUB = ECHO_WS_INIT_UB_BYTES（形式性小 TBuf，kernel.h 单一源）。
void launch_echo_lru_init(GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR freeSlots,
                          GM_ADDR avail, GM_ADDR fifo, GM_ADDR fresh, GM_ADDR initMask,
                          GM_ADDR tiling, uint32_t blockNum, void* stream) {
  echo_lru_init_kernel<<<blockNum, ascend_kernel::ECHO_WS_INIT_UB_BYTES, stream>>>(
      htd, dth, lru, freeSlots, avail, fifo, fresh, initMask, tiling);
}
