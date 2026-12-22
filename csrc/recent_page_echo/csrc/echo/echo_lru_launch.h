#pragma once

#include <cstdint>
// [2026-11-16 首板编译修复] tiling POD 定义源回归：v3.1 旧版本文件头部即
//   include 此头——v3.2 翻新时被误删 ⟹ plugin.cpp（g++ 侧，经本文件引入）
//   的 ascend_kernel::EchoLruTiling 不可见（Check 定义挂 + at::empty 连锁）。
//   修复纪律：翻新文件头时对照旧版 include 面（ascend-skills 教训的仓库内
//   变体——include 链是契约面的一部分）。
#include "echo_lru_tiling.h"

// [v3.2 k1-ws 2026-11-13] echo_lru_kernel（kernel-1 = UB 工作集置换版，混合
//   TU）的 host 直调声明。本文件同时被两套编译器编译: bisheng
//   (csrc/echo/echo_lru_launch.cpp —— 定义侧，经 kernel.h 引入 kernel_
//   operator.h) 与 g++ (csrc/echo/echo_lru_plugin.cpp —— 调用侧)。
//
// [坑⑤ 纪律，echo_v2_kernel2_launch.h 定案形态照抄]:
//   ① launch 形参 = GM_ADDR + extern "C"（plain 指针 → __gm__ 指针的
//      reinterpret_cast 被 bisheng 拒绝；同为 GM_ADDR 后零转换直传）;
//   ② GM_ADDR 双 TU 类型双定义: bisheng 侧 kernel_operator.h 先定义
//      (__gm__ uint8_t*)，g++ 侧下方回落 void* —— 指针等宽 ABI + C 链接
//      使之成立（probe + v2.8 compress 全链上板验证）。
//
// [v3.2 形参面变化（相对 v3.1）]:
//   - **blockDim 形参退役**（纯 SIMT 4 参 launch 形态随 TU 混合化退役；
//     帧线程数 = kernel 侧编译期常量 ECHO_WS_VF_THREADS = 512）⟹
//     <<<blockNum, dynUB, stream>>> 三参形态（k0/k2 同款）;
//   - **+B/topkDim/specPositions 三个 host 标量**（仅用于 launch 内 dynUB
//     计算 = ECHO_WS_ELEMS 单一源宏（kernel.h）—— TPipe 预算与 <<<>>> 第二
//     实参必须同值，host/device 双写同步义务（任务 dynUB 单一源翻新项）；
//     值源 = plugin 的 tiling 字段，与 kernel 从 tiling GM 读到恒等（同一
//     tiling 张量的单一源论证，k2 launch 同款）;
//   - 张量面零变化（17 形参 = v3.1 同名同序 —— plugin 调用点最小机械差分）。
//
// init 算子（launch_echo_lru_init）：blockDim 同退役；dynUB = 固定小预算
//   （kernel.h ECHO_WS_INIT_UB_BYTES —— 帧无 UB 消费、TPipe 形式性保留以
//   规避未验证的"无 TPipe 帧发射"形态）。
#ifndef GM_ADDR
#define GM_ADDR void*
#endif

// ===========================================================================
// [GM workspace 布局 —— v3.1 旧版 launch.h 的完整布局区回归（2026-11-16
//   首板编译修复：v3.2 翻新误删，plugin Check 的 EchoWorkspaceElements 消
//   失）]。三镜像同步义务（改任一处必须三处同步）：
//     ① kernel.h EchoLruKernel::Init 的段推进（权威源，v3.2 布局零改——
//        sortedBuffer 三段保留为死段、k2 壳段推进不动，A 报告与 spec §10
//        承诺面）；
//     ② 本头文件（host 侧偏移/总量 —— plugin 的 workspace 校验共用）；
//     ③ compare.py 的 workspace 上界公式（Python 镜像）。
//   （第四镜像 = echo_perf_step.py 打点区偏移。）
//   [v3.0 环三] R 语义拆分：requests = kernel 行域 / tokens = 张量域
//   (= requests×P)；P=1 数值恒等。
struct EchoWorkspaceLayout {
  uint64_t freeIdxOff;   // freeIdx 段基址 (kernel-2 壳 compress 写 → VF 侧 OpFreePersist/OpAllocPop 读)
  uint64_t masksOff;     // masks 段基址 (kernel-1 写 → kernel-2 壳读; 行距 3*ceil(B/32))
  uint64_t countsOff;    // counts 段基址 (kernel-1 写 → kernel-2 壳/VF 读; 行距 8)
  uint64_t handoffOff;   // handoff 段基址 (kernel-1 写 → kernel-2 壳/VF 读; blockNum×2)
  uint64_t endOff;       // 全部段末 (打点区之前的总元素数)
};

// 与 kernel.h Init 段推进逐字一致（三镜像同步义务见上）。
inline EchoWorkspaceLayout EchoWorkspaceLayoutOf(uint32_t requests, uint32_t tokens,
                                                 uint32_t topk, uint32_t capacity, uint32_t blocks) {
  const uint64_t R = uint64_t(requests);
  const uint64_t Tk = uint64_t(tokens);
  const uint64_t B = uint64_t(capacity);
  EchoWorkspaceLayout l{};
  uint64_t o = 0;
  o += R * (B + 1ULL);          // wsCumsum [request 域]
  o += R;                       // pushCount [request 域]
  o += R;                       // numHits (rbBase) [request 域]
  o += R;                       // numMisses [request 域]
  o += R;                       // missRun0 [request 域] — [P=8] chunk0 nm
  l.freeIdxOff = o;             // freeIdx [token 域, 行距 P·topk (P=1 数值恒等)]
  o += Tk * uint64_t(topk);
  o += R;                       // freeSize [request 域]
  o += Tk * uint64_t(topk);     // rawSlots [token 域]
  o += Tk * uint64_t(topk);     // wsMissRank [token 域 —— v3.2 missPos 顺产载体段]
  o = (o + 7ULL) & ~7ULL;       // 32B 段基址对齐 (masks 段; kernel-2 壳 MTE 整窗载入合法前提)
  l.masksOff = o;
  o += R * (3ULL * ((B + 31ULL) / 32ULL));   // masks (行距 3*ceil(B/32)) [request 域]
  l.countsOff = o;  o += R * 8ULL;           // counts (行距 8) [request 域]
  l.handoffOff = o; o += uint64_t(blocks) * 2ULL;   // handoff (每块 2 词)
  l.endOff = o;
  return l;
}

// GM workspace 总量（与 kernel.h Init 逐项一致）。[v3.2] k1 分步打点随 TU
//   混合化退役（ECHO_PERF_NUM_STEPS 常量已随删、k2 侧从来零打点）⟹ 打点区
//   perBlock 恒 0——总量 = endOff 对齐即止（CMake 的 ECHO_PERF_STEP 旋钮
//   保留只为响亮拒绝历史调用方，无容量面）。
inline uint64_t EchoWorkspaceElements(uint32_t requests, uint32_t tokens,
                                      uint32_t topk, uint32_t capacity, uint32_t blocks) {
  const EchoWorkspaceLayout l = EchoWorkspaceLayoutOf(requests, tokens, topk, capacity, blocks);
  return (l.endOff + 1ULL) & ~1ULL;   // 8 字节对齐 (2×int32)
}

#ifdef __cplusplus
extern "C" {
#endif

void launch_echo_lru(GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR freeSlots,
                     GM_ADDR avail, GM_ADDR fifo, GM_ADDR pos, GM_ADDR spl,
                     GM_ADDR resetMask, GM_ADDR fresh, GM_ADDR curSlots,
                     GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
                     GM_ADDR workspace, GM_ADDR tiling,
                     uint32_t B, uint32_t topkDim, uint32_t specPositions,
                     uint32_t cols, bool compact, uint32_t shards, uint32_t requests, uint32_t blockNum, bool fromQli, void* stream);

void launch_echo_lru_init(GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR freeSlots,
                          GM_ADDR avail, GM_ADDR fifo, GM_ADDR fresh, GM_ADDR initMask,
                          GM_ADDR tiling, uint32_t blockNum, void* stream);

#ifdef __cplusplus
}
#endif
