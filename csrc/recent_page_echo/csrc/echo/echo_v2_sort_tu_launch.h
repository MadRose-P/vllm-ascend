#pragma once

#include <cstdint>

// [v3.1 sortjoin 独立 TU 2026-11-12] echo_v2_sort_tu (k0 = 排序预 kernel 的
//   独立编译单元, 从 echo_v2_kernel2.cpp 拆出 —— 独立 blob/注册路径/符号
//   空间的环境层二分试验, 详见 echo_v2_sort_tu.cpp 头注释) 的 host 直调声明。
//   本文件同时被两套编译器编译: bisheng (csrc/echo/echo_v2_sort_tu.cpp ——
//   定义侧) 与 g++ (csrc/echo/echo_lru_plugin.cpp —— 调用侧, 经
//   echo_v2_kernel2_launch.h 的转发 include, plugin include 面零变化)。
//
// [坑⑤ 纪律 2026-10-30/31, 母本 echo_compress_launch.h 定案形态]:
//   ① launch 形参 = GM_ADDR + extern "C" —— bisheng 拒绝 plain 指针 cast;
//   ② GM_ADDR 双 TU 类型双定义: bisheng 侧 kernel_operator.h 先定义
//      (__gm__ uint8_t*), g++ 侧下方回落 void* —— 指针等宽 ABI + C 链接
//      使之成立 (probe 五探针 + v2.8 compress 全链多次上板验证)。
//
// [形参面 (与拆出前逐字不变 —— 符号名/形参零变化, plugin 调用点零触碰)]:
//   dth/resetMask/avail: k0 的状态张量读集 (resetMask = reset 时序缝合,
//   见 TU 头注释 occ 职责 ②); workspace/tiling: k1/k2 共享同一批;
//   B 仅供 host 侧 dynUB 计算 (值与 kernel 从 tiling 读到恒等 —— 同一
//   tiling 张量的单一源论证); blockNum 与 kernel-1 同 grid;
//   k0 无 blockDim 概念 (纯向量壳, 无线程维)。
#ifndef GM_ADDR
#define GM_ADDR void*
#endif

#ifdef __cplusplus
extern "C" {
#endif

void launch_echo_v2_sort(GM_ADDR dth, GM_ADDR resetMask, GM_ADDR avail,
                         GM_ADDR workspace, GM_ADDR tiling,
                         uint32_t B, uint32_t blockNum, void* stream);

#ifdef __cplusplus
}
#endif
