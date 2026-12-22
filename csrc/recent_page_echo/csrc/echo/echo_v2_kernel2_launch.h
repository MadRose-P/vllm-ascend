#pragma once

#include <cstdint>

// [v2.9 2026-10-31] echo_v2_kernel2 (kernel-2 —— decode 主算子两连发的第二发,
//   混合基座: 壳 compress (向量) + VF 帧 (SIMT 簿记), 规格
//   docs/echo_v29_conversion_spec.md §2) 的 host 直调声明。本文件同时被两套
//   编译器编译: bisheng (csrc/echo/echo_v2_kernel2.cpp, SIMT_FLAGS mixed TU ——
//   定义侧) 与 g++ (csrc/echo/echo_lru_plugin.cpp —— 调用侧)。
//
// [坑⑤ 纪律 2026-10-30/31, 母本 echo_compress_launch.h 定案形态照抄]:
//   ① launch 形参 = GM_ADDR + extern "C" —— bisheng 拒绝 plain int32_t* →
//      __gm__ 指针的 reinterpret_cast (v2.8 owner 首次构建 8 错实测定案),
//      launch 与 kernel 形参同为 GM_ADDR 后零转换直传;
//   ② GM_ADDR 双 TU 类型双定义: bisheng TU 由 kernel_operator.h 先定义
//      (__gm__ uint8_t*), g++ TU 无 kernel_operator → 下方回落 void*。两 TU
//      形参类型不同但同为指针宽度 —— extern "C" C 链接去 mangling + 指针等宽
//      ABI 使之成立 (probe 五探针 + v2.8 compress 全链多次上板验证此形态)。
//
// [形参面 —— 为什么只传 workspace 基址而不传 scratch 段指针 (与 v2.8 compress
//   launch 的差异, 主会话环二设计决策)]:
//   v2.8 的 compress launch 传 masks/counts/w/handoff/freeIdxOut 五个段指针
//   (EchoWorkspaceLayoutOf 覆盖面内)。v2.9 的 kernel-2 簿记侧 (VF 五 callee)
//   还需要 numMisses/freeSize/rawSlots/wsMissRank 四段 —— EchoWorkspaceLayoutOf
//   **不含这四段** (它只镜像 freeIdx/masks/counts/handoff/end 四个 offset;
//   [v2.9.3] w 段已随刀③ 退役, kernel-2 壳 CopyIn 直读 lru 张量本体);
//   plugin 侧从 freeIdxOff 做 ±R 算术推导 = 在 kernel.h Init / launch.h /
//   compare.py 三镜像之外新增第四份无对账源的布局副本。**选型 = kernel-2 壳
//   从 workspace 基址自算全部段** (壳读 tiling 后逐段推进, 公式与
//   kernel.h EchoLruKernel::Init 的切段代码逐字同序同系数 —— 两份设备侧代码
//   同输入同公式, 可逐行对照; 详见 echo_v2_kernel2.cpp 壳体段推进注释)。
//   ⟹ plugin 侧只传 11 个状态/IO 张量 + workspace 原基址, "scratch 指针计算"
//   退化为零 (EchoWorkspaceLayoutOf 仍在 plugin 的 Check() workspace 容量校验
//   里服役, 环一现状, 单一源不失效)。
//
// [形参 (几何全部与 kernel-1 的 tiling 同源 —— plugin 从 Check() 构造的 tiling
//   字段取, 勿另立张量形状第二来源)]:
//   lru/dth/htd/free/avail/fifo/pos/curSlots/missCount/missTokens/missSlots:
//                      kernel-1 同名张量 (两连发共享同一批 device 张量 ——
//                      kernel-2 的 VF 簿记链读写它们; spl 不传: 五 callee 的
//                      GM 读集不含 spl (kernel-1 独占); [v3.0 环三 §4-v2]
//                      miss 四件退役 → compact 三件 (missCount [requests] +
//                      missTokens/missSlots [requests, flatDim], -1 尾填 ——
//                      kernel-2 侧 OpCompactTail2/Admit' 发射的输出契约; 最强版
//                      sparse_kv_plan 对齐, Transfer 消费形态));
//   workspace         : kernel-1 同一 workspace 张量 (段推进 = kernel-2 壳内
//                      单一源, 见上; masks/counts/handoff/numMisses/freeSize/
//                      freeIdx/rawSlots/wsMissRank 全在其中; [v2.9.3] w 段
//                      退役 —— lru 数据不经 workspace, 壳直读张量本体);
//   tiling            : 设备侧 tiling 缓冲 (与 kernel-1 launch 同一来源 ——
//                      plugin 每次 H2D 的 tilingDev)。kernel 体的 rows/B/topkDim
//                      /行分区从它 GM 直读 (sparse_kv_plan 入口同款已验证形态)
//                      —— kernel 形参全 GM_ADDR、零传值标量 (v2.8 compress
//                      "首轮构建不赌未验证形态"纪律沿用);
//   B/topkDim/rowsPerCore: host 侧标量, **仅用于 launch 内 dynUB 计算**
//                      (echo_v2_ub_bytes —— TPipe 预算与 <<<>>> 第二实参必须
//                      同值; 值源 = plugin 的 tiling 字段, 与 kernel 从 tiling
//                      读到的恒等 (同一 tiling 张量)); 不进 kernel 形参。
//                      rowsPerCore = surv/hit UB 段的行容量上界 (尾核 tailRows
//                      ≤ rowsPerCore, dynUB 取统一最大预算, 浪费无害)。
//   blockDim 刻意不传: 壳段无线程维 (<<<blockNum, dynUB, stream>>> 三参形态,
//   母本/probe/sparse_kv_plan 同款); VF 线程数 = kernel 侧编译期常量
//   ECHO_V2_VF_THREADS (512, LAUNCH_BOUND 同源 —— P7 P7_THREADS 同型)。
//   stream            : 与 kernel-1 同一 NPU stream —— 两连发顺序保序的唯一
//                      依据 (plugin 侧同一 stream 顺序两调, 规格 §2)。
#ifndef GM_ADDR
#define GM_ADDR void*
#endif

#ifdef __cplusplus
extern "C" {
#endif

void launch_echo_v2_kernel2(GM_ADDR lru, GM_ADDR dth, GM_ADDR htd, GM_ADDR free,
                            GM_ADDR avail, GM_ADDR fifo, GM_ADDR pos, GM_ADDR curSlots,
                            GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
                            GM_ADDR workspace, GM_ADDR tiling,
                            uint32_t B, uint32_t topkDim, uint32_t rowsPerCore,
                            uint32_t blockNum, void* stream);

#ifdef __cplusplus
}
#endif

// [v3.1 sortjoin 独立 TU 2026-11-12] launch_echo_v2_sort 的声明已随 k0 迁往
//   独立 TU 头 echo_v2_sort_tu_launch.h (符号名/形参逐字不变) —— 此处转发
//   include 保 plugin 的 include 面零变化 (plugin 只 include 本头; 刻意放在
//   本头 extern "C" 块**之外**, 新头的自有 extern "C"/include 免嵌套污染);
//   定义侧 = csrc/echo/echo_v2_sort_tu.cpp (bisheng 编译,
//   kernel_echo_v2_sort_tu.o 经 KERNEL_OBJECTS 自动入 simt_vs_echo_ops ——
//   .so 名与加载点零变化)。
#include "echo_v2_sort_tu_launch.h"
