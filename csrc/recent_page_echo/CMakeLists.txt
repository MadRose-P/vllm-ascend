# SPDX-License-Identifier: Apache-2.0
# 阅读顺序：依赖 → 两个 kernel 的编译选项 → 两个 plugin → 合并共享库。
# 不使用算子自动发现、子目录注册宏、setup.py 或 wheel 打包。
cmake_minimum_required(VERSION 3.16)
project(simt_vs_echo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 1. CANN 与 bisheng：覆盖入口与原 main 一致。
set(NPU_ARCH "ascend950" CACHE STRING "目标 SoC")
if(NOT NPU_ARCH STREQUAL "ascend950")
    message(FATAL_ERROR "本目录仅测试 Ascend 950 / dav-3510")
endif()
set(ASCEND_CANN_PACKAGE_HOME "" CACHE PATH "CANN 根目录")
set(_cann_candidates
    "${ASCEND_CANN_PACKAGE_HOME}"
    "$ENV{ASCEND_CANN_PACKAGE_HOME}"
    "$ENV{ASCEND_HOME_PATH}"
    "/usr/local/Ascend/ascend-toolkit/latest")
set(_cann_found "")
foreach(_candidate IN LISTS _cann_candidates)
    if(NOT _cann_found AND EXISTS "${_candidate}/include")
        set(_cann_found "${_candidate}")
    endif()
endforeach()
if(NOT _cann_found)
    message(FATAL_ERROR "未找到 CANN，请 source set_env.sh 或设置 ASCEND_CANN_PACKAGE_HOME")
endif()
set(ASCEND_CANN_PACKAGE_HOME "${_cann_found}" CACHE PATH "CANN 根目录" FORCE)
if(NOT BISHENG_CXX)
    find_program(BISHENG_CXX NAMES bisheng_compiler bisheng ccec_compiler
        PATHS "${ASCEND_CANN_PACKAGE_HOME}/bin"
              "${ASCEND_CANN_PACKAGE_HOME}/compiler/bin"
              "${ASCEND_CANN_PACKAGE_HOME}/compiler/bisheng/bin"
              "${ASCEND_CANN_PACKAGE_HOME}/compiler/tbe/bin")
endif()
if(NOT BISHENG_CXX)
    message(FATAL_ERROR "未找到 bisheng，可设置 BISHENG_CXX")
endif()
set(CANN_INCLUDE_DIRS "${ASCEND_CANN_PACKAGE_HOME}/include")
if(EXISTS "${ASCEND_CANN_PACKAGE_HOME}/asc/include")
    list(APPEND CANN_INCLUDE_DIRS "${ASCEND_CANN_PACKAGE_HOME}/asc/include")
endif()
set(CANN_LIB_DIR "${ASCEND_CANN_PACKAGE_HOME}/lib64")
if(NOT EXISTS "${CANN_LIB_DIR}")
    set(CANN_LIB_DIR "${ASCEND_CANN_PACKAGE_HOME}/lib")
endif()
# 保留服务器 CANN 9.1.0 的 runtime 静态库；另一个安装布局可显式覆盖。
set(ASCENDC_RUNTIME_LIBRARY
    "${ASCEND_CANN_PACKAGE_HOME}/aarch64-linux/lib64/libascendc_runtime.a"
    CACHE FILEPATH "AscendC runtime 静态库")
if(NOT EXISTS "${ASCENDC_RUNTIME_LIBRARY}")
    message(FATAL_ERROR "缺少 ${ASCENDC_RUNTIME_LIBRARY}，请设置 ASCENDC_RUNTIME_LIBRARY")
endif()
get_filename_component(CANN_RUNTIME_LIB_DIR "${ASCENDC_RUNTIME_LIBRARY}" DIRECTORY)

# 2. 始终查询本次选择的 Python 环境，避免链接另一套 torch / torch_npu。
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import torch; print(torch.utils.cmake_prefix_path)"
    RESULT_VARIABLE _torch_result OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _torch_result EQUAL 0)
    message(FATAL_ERROR "当前 Python 无法 import torch")
endif()
find_package(Torch REQUIRED PATHS ${TORCH_CMAKE_PREFIX} NO_DEFAULT_PATH)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    RESULT_VARIABLE _torch_lib_result OUTPUT_VARIABLE TORCH_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _torch_lib_result EQUAL 0 OR NOT EXISTS "${TORCH_LIB_DIR}/libtorch_python.so")
    message(FATAL_ERROR "当前 torch/lib 中找不到 libtorch_python.so: ${TORCH_LIB_DIR}")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    RESULT_VARIABLE _npu_result OUTPUT_VARIABLE TORCH_NPU_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _npu_result EQUAL 0)
    message(FATAL_ERROR "当前 Python 无法 import torch_npu")
endif()
set(TORCH_NPU_LIB_DIR "${TORCH_NPU_DIR}/lib")
if(NOT EXISTS "${TORCH_NPU_LIB_DIR}")
    set(TORCH_NPU_LIB_DIR "${TORCH_NPU_DIR}")
endif()
message(STATUS "Python: ${Python3_EXECUTABLE}")
message(STATUS "CANN: ${ASCEND_CANN_PACKAGE_HOME}")
message(STATUS "bisheng: ${BISHENG_CXX}")
message(STATUS "torch lib: ${TORCH_LIB_DIR}; torch_npu: ${TORCH_NPU_DIR}")

# 3. bisheng 单独生成两个 object。两种编程模式的选项原样保留 main。
# SIMT 是 mixed 外壳 + VF；Echo 是 pure SIMT，不能用同一组编译选项。
# ECHO_PERF_STEP=ON 时给 Echo kernel 与 plugin 同时定义 ECHO_PERF_STEP 宏：
# kernel 在 workspace 尾部写每核分步 clock() 周期（EchoWorkspaceElements 同步扩容），
# 供 echo_perf_step.py 读取；会改变计时特性，正式性能对比（compare.py）请保持 OFF。
option(ECHO_PERF_STEP "Instrument echo_lru per-step cycles into workspace" OFF)
option(ECHO_WS_PHASE "Instrument k1 P>1 phase boundaries into workspace tail" OFF)
# ⚠ 宏必须走 ECHO_WS_DIAG_FLAGS（echo TU 只消费 SIMT_FLAGS + 该收集器），
#   不能 append 到 ECHO_FLAGS —— 后者对 echo TU 无效（[2026-11-16 通道断裂
#   修复] 的八轮假消融教训）。见下方 ECHO_WS_DIAG_FLAGS 声明处。
# Echo 每核线程数（消融实验用，32 的倍数，[64,1024]）。
# ⚠ kernel（下方 ECHO_FLAGS）与 plugin（下方 target_compile_definitions）两处必须注入
# 同一个 ECHO_LRU_THREAD_NUM_OVERRIDE 值：plugin 用 ECHO_LRU_THREAD_NUM 做
# <<<blockNum, ECHO_LRU_THREAD_NUM>>> 的 blockDim，两处不同值会导致
# kernel __launch_bounds__ 与实际启动线程数静默错位。
set(ECHO_LRU_THREADS "1024" CACHE STRING "Echo 每核线程数（消融实验用，32 的倍数，[64,1024]）")
# [2026-11-11 机器故障事件根因修复] 删除 -mllvm -cce-aicore-dcci-before-kernel-end=false：
#   该选项自建仓（b97d063）起就在 SIMT_FLAGS，2026-11 HDK 环境更换后变为有害——
#   init/k1 kernel 在入口序言（entry+0x194，任何源码语句之前）确定性 507035
#   （errcode 330/354/334 混合族、崩点随任务流漂移、同 hash 二进制跨 A/B 两
#   服务器复现、最小 harness 下又全绿）。owner 删除该选项即愈（B 机 v3.0 树
#   六场景实测回归正常，2026-11-11）。**永远别加回**：同事同样是删掉它恢复
#   （初期"加上"系误传；HDK 对账：25.6.rc3 报错 / 26.2.0 与 25.1.ec1 正常
#   ——坑手册 #16）。⚠ 删除改变 k2 与 simt
#   基线二进制（kernel-end DCCI 恢复启用；k1 纯 SIMT TU 从未带过此选项不受
#   影响）⟹ P50 需重锚定（历史数字是带选项时代测的）。机理不再溯源（更低
#   层，HDK 更换引发）。
set(SIMT_FLAGS
    --cce-auto-sync=off -Wno-deprecated-declarations
    -mllvm -cce-vf-remove-membar=false
    -mllvm -cce-aicore-hoist-movemask=false)
set(ECHO_FLAGS --enable-simt -Wno-deprecated-declarations)
# 与 plugin 侧 target_compile_definitions 的 ECHO_LRU_THREAD_NUM_OVERRIDE 必须同值（见上）。
list(APPEND ECHO_FLAGS -DECHO_LRU_THREAD_NUM_OVERRIDE=${ECHO_LRU_THREADS})
# [v2.8-P0 2026-10-29] ECHO_MODE=mixed 可行性旋钮（ClassifyEvict 向量化已立项，
#   §6/probe 判读 P3 7.77×）：echo TU 的编译基组从 ECHO_FLAGS（纯 SIMT）翻成
#   SIMT_FLAGS（csrc/simt 同款 mixed 外壳+VF 组），下方 ECHO_PERF_STEP/.../
#   CUTOFF 等 append 照常生效（追加在重定基后的列表上；THREAD_NUM_OVERRIDE 与
#   模式正交、mixed 下保留）。目的 = 验证现有纯 SIMT 代码在 mixed 编译模式下
#   能否编译 + golden 通过 + 性能量级不崩——**决定 v2.8 向量代码进 kernel 的
#   形态**（方案 A 单 kernel 翻模式 vs 方案 B 拆 kernel）。build.sh 将 mixed
#   产物导向 build_v2dbg/，正式构建（pure）编译选项零变化。
#   ⚠ 旋钮警告照旧：不同编译模式 = 不同二进制（帧/代码尺寸形态差异），结论仅
#   本二进制有效、跨 commit 不可组合（stack-overflow 文档 §5）。
# [v3.2 2026-11-13 ECHO_MODE 旋钮退役] echo TU 已整体转混合形态（上方
#   echo 条目注释）——"pure 纯 SIMT"模式对 v3.2 k1-ws 不再可编译（TPipe/
#   MrgSort/帧发射需要向量 API 面）。本 knob 自 v2.8-P0 的可行性实验使命完成，
#   保留取值只为响亮拒绝历史调用方（ECHO_MODE=pure → FATAL）。
set(ECHO_COMPILE_MODE "mixed" CACHE STRING "echo TU 编译模式: v3.2 起恒 mixed（pure 已随 k1-ws 退役）")
if(NOT ECHO_COMPILE_MODE MATCHES "^(pure|mixed)$")
    message(FATAL_ERROR "ECHO_COMPILE_MODE 只能为 pure/mixed")
endif()
if(ECHO_COMPILE_MODE STREQUAL "pure")
    message(FATAL_ERROR "ECHO_COMPILE_MODE=pure 已随 v3.2 k1-ws 退役（echo TU = 混合形态壳+帧，TPipe/MrgSort 需向量 API）；请移除 ECHO_MODE/pure 调用")
endif()
# [v3.2.1 消融诊断 2026-11-16] ECHO_WS_ABLATE = build/scan/mask/front/dedup/finalize
#   （build.sh 同名环境变量透传）：build = MrgSort 本体；scan = 驻留扫描（双路）；
#   mask = 掩码发射（双路，轮2）；front = 前相（含 dcci，轮2）；
#   dedup = 去重链（轮3）；finalize = 终结链（轮3，双路）。⚠ 诊断专用——golden
#   必挂（预期，perf-only）、结论仅本二进制内有效、build.sh 导向 build_v2dbg/。
# [2026-11-16 通道断裂修复] 此前宏 append 到 ECHO_FLAGS——但 echo TU 条目
#   自 v3.2 翻基只消费 SIMT_FLAGS ⟹ **宏从未编译进 echo TU**（八轮消融数据
#   全为正式 .so 重复测量的双证据 = noop 空转 k1=78.69 + 消融构建 golden 全过）。
#   修复 = 专属收集器 ECHO_WS_DIAG_FLAGS + echo 条目直通（不带回 ECHO_FLAGS
#   的 --enable-simt 基组——v3.2 已退役）。v2.8-P0 翻基注释"ECHO_PERF_STEP
#   append 照常生效"是错误假设（同型断裂，历史旋钮代码已退役不恢复通道）。
set(ECHO_WS_DIAG_FLAGS "")
# [2026-11-19 k1 相位归因] ECHO_WS_PHASE=ON: P>1 壳相位边界写 clock() 低 32 位
#   绝对戳到 workspace 尾部（handoff 段之后 compare.py 余量区），reader 做差分。
#   诊断专用：产物进 build_v2dbg/，正式构建（OFF）零变化。
if(ECHO_WS_PHASE)
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_PHASE)
endif()
set(ECHO_WS_ABLATE "none" CACHE STRING "v3.2.1 消融诊断: none/build/scan/mask/front/dedup/finalize/pack/noop")
if(NOT ECHO_WS_ABLATE MATCHES "^(none|build|scan|mask|front|dedup|finalize|pack|noop)$")
    message(FATAL_ERROR "ECHO_WS_ABLATE 只能为 none/build/scan/mask/front/dedup/finalize/pack/noop（消融单选）")
endif()
if(ECHO_WS_ABLATE STREQUAL "build")
    # [2026-11-16 崩溃修复×2] ①MrgSort 旁路 ⟹ records 未排序 ⟹ dedup 越界
    #   （334 实测）⟹ 加 DEDUP；②dedup 跳过 ⟹ finalize 读毒化 map（-777 →
    #   uid 负 → ownerUb[负] UB 越界，341 实测）⟹ 再加 FINALIZE。洋葱三层：
    #   build = MrgSort+dedup+finalize / dedup = dedup+finalize / finalize 单独
    #   ——MrgSort 本体 = build差 − dedup差、dedup 本体 = dedup差 − finalize差。
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_BUILD -DECHO_WS_ABLATE_DEDUP -DECHO_WS_ABLATE_FINALIZE)
endif()
if(ECHO_WS_ABLATE STREQUAL "scan")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_SCAN)
endif()
if(ECHO_WS_ABLATE STREQUAL "mask")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_MASK)
endif()
if(ECHO_WS_ABLATE STREQUAL "front")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_FRONT)
endif()
if(ECHO_WS_ABLATE STREQUAL "dedup")
    # [2026-11-16 崩溃修复×2] dedup 跳过 ⟹ finalize 读毒化 map（uid 负 → UB
    #   越界 341）⟹ 同时跳 FINALIZE（洋葱三层见 build 分支注释）。
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_DEDUP -DECHO_WS_ABLATE_FINALIZE)
endif()
if(ECHO_WS_ABLATE STREQUAL "finalize")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_FINALIZE)
endif()
if(ECHO_WS_ABLATE STREQUAL "pack")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_PACK)
endif()
if(ECHO_WS_ABLATE STREQUAL "noop")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_ABLATE_NOOP)
endif()
# [v3.2.1 消融诊断轮4] ECHO_WS_THREADS（build.sh 同名环境变量，默认 512）：
#   非默认值时 override ECHO_WS_VF_THREADS 编译常量——栅栏份额的线程数对照
#   （t256 判别实验；非消融但同为诊断轮，build.sh 同导向 build_v2dbg/）。
set(ECHO_WS_THREADS "512" CACHE STRING "v3.2.1 帧线程数诊断对照: 512(默认)/256/1024")
if(NOT ECHO_WS_THREADS MATCHES "^(128|256|512|1024)$")
    message(FATAL_ERROR "ECHO_WS_THREADS 只能为 128/256/512/1024")
endif()
if(NOT ECHO_WS_THREADS STREQUAL "512")
    list(APPEND ECHO_WS_DIAG_FLAGS -DECHO_WS_VF_THREADS_OVERRIDE=${ECHO_WS_THREADS})
endif()
# [44 线 2026-11-16] ECHO_V2_ABLATE = k2 (echo_v2_kernel2 TU) 消融旋钮（k1 侧
#   ECHO_WS_ABLATE 同款模式；任务 = mtp=3 full_75 的 k2 26.27 μs 构成分解，
#   owner 跑一轮后按数据立项）：noop = 整 kernel 全跳（prologue 地板）/
#   emit = 壳 compress 段（k1 掩码发射产物的消费/压缩面）/ scatter = Scatter'
#   lru K/H 重建 / freep = FreePersist' 受害清理+推栈 / merge = miss 准入链
#   （P>1 MergeAdmit' + P=1 MissScan'，admissions 规模保真钳位）/ tail =
#   CompactTail'+FreeUnusedDth' 尾段 / alloc = AllocAppend' A 段+尾零+fifo/
#   avail 折叠 / sync = 行末 SyncGrid'（含 dcci_entire）。值语义/毒化面/
#   判定门/命令单 = csrc/echo/echo_v2_kernel2.cpp 头部 [44 线 k2 消融旋钮] 块。
#   ⚠ 诊断专用——golden 必挂（预期，perf-only）、结论仅本二进制内有效、
#   build.sh 导向 build_v2dbg/、与 ECHO_WS_ABLATE 互斥（同开 = k1/k2 归因
#   混淆，下方 FATAL + build.sh 同款双侧拒绝）。
#   [通道纪律——2026-11-16 断裂教训（3208a8b）的复发防线] 专属收集器
#   ECHO_V2_DIAG_FLAGS + kernel2 条目直通：echo_v2_kernel2 恒消费 SIMT_FLAGS，
#   ECHO_FLAGS 通道对本 TU 无效（八轮假消融的同型断裂）。三链 grep 闭环义务：
#   ①本收集器 append 的宏名 ②kernel2.cpp 的 #ifndef 消费名 ③kernel2 条目
#   的 _flags 拼接——三处一致才算闭环（本机零运行纪律下 grep 是唯一防线）。
set(ECHO_V2_DIAG_FLAGS "")
set(ECHO_V2_ABLATE "none" CACHE STRING "44 线 k2 消融诊断: none/noop/emit/scatter/freep/merge/tail/alloc/sync")
if(NOT ECHO_V2_ABLATE MATCHES "^(none|noop|emit|scatter|freep|merge|tail|alloc|sync)$")
    message(FATAL_ERROR "ECHO_V2_ABLATE 只能为 none/noop/emit/scatter/freep/merge/tail/alloc/sync（消融单选）")
endif()
if(ECHO_V2_ABLATE STREQUAL "noop")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_NOOP)
endif()
if(ECHO_V2_ABLATE STREQUAL "emit")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_EMIT)
endif()
if(ECHO_V2_ABLATE STREQUAL "scatter")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_SCATTER)
endif()
if(ECHO_V2_ABLATE STREQUAL "freep")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_FREEP)
endif()
if(ECHO_V2_ABLATE STREQUAL "merge")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_MERGE)
endif()
if(ECHO_V2_ABLATE STREQUAL "tail")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_TAIL)
endif()
if(ECHO_V2_ABLATE STREQUAL "alloc")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_ALLOC)
endif()
if(ECHO_V2_ABLATE STREQUAL "sync")
    list(APPEND ECHO_V2_DIAG_FLAGS -DECHO_V2_ABLATE_SYNC)
endif()
if(NOT ECHO_WS_ABLATE STREQUAL "none" AND NOT ECHO_V2_ABLATE STREQUAL "none")
    # 同开 = 两 kernel 同时带旁路 ⟹ 消融差无法归因到 k1/k2（混淆归因防线，
    #   build.sh 同款双侧拒绝——单独直接 cmake 调用也拦得住）。
    message(FATAL_ERROR "ECHO_WS_ABLATE(k1)=${ECHO_WS_ABLATE} 与 ECHO_V2_ABLATE(k2)=${ECHO_V2_ABLATE} 不可同开——逐个开（混淆归因防线）")
endif()
if(ECHO_PERF_STEP)
    list(APPEND ECHO_FLAGS -DECHO_PERF_STEP)
endif()
# [v2.1-prof 2026-10-20] ECHO_PERF_DRAIN=ON (需配 ECHO_PERF_STEP=ON): PerfEnd 读
#   clock 前先 SyncGrid 排空写缓冲, 量"真实边界 vs 记账边界"(deep_dive §9.23)。
#   强扰动旋钮 (每标记 +一道栅栏价), 结论仅本二进制内有效; build.sh 将其产物
#   导向 build_v2dbg/。仅 kernel 侧需要该宏 (plugin 的 EchoWorkspaceElements
#   不引用), 正式构建 (OFF) 编译选项零变化。
set(ECHO_PERF_DRAIN "OFF" CACHE STRING "echo_lru perf: SyncGrid-drain before each PerfEnd stamp (ON/OFF)")
if(NOT ECHO_PERF_DRAIN MATCHES "^(ON|OFF)$")
    message(FATAL_ERROR "ECHO_PERF_DRAIN 只能为 ON/OFF")
endif()
if(ECHO_PERF_DRAIN STREQUAL "ON" AND NOT ECHO_PERF_STEP)
    message(FATAL_ERROR "ECHO_PERF_DRAIN=ON 需要 ECHO_PERF_STEP=ON")
endif()
if(ECHO_PERF_DRAIN STREQUAL "ON")
    list(APPEND ECHO_FLAGS -DECHO_PERF_DRAIN)
endif()
# [v2.3-prof 2026-10-21] ECHO_PERF_CLS_SUB=ON (需配 ECHO_PERF_STEP=ON): ClassifyEvict
#   内视图子槽打点 —— OpClassifyEvictRow 10 个边界截点的 t0 绝对戳写入主打点区
#   之后的独立追加区 (bn*ECHO_PERF_CLS_SUB_N; 主 27 槽系统零改动), reader =
#   debug_cls_sub.py。仅 kernel 侧需要该宏 (plugin 的 EchoWorkspaceElements 刻意
#   不感知本区: compare.py 的 workspace 上界余量覆盖, 见 kernel Init 注释), 正式
#   构建 (OFF) 编译选项零变化; build.sh 将其产物导向 build_v2dbg/。kernel 侧
#   另有 #error 兜底 "CLS_SUB 无 STEP" 的手工编译。
set(ECHO_PERF_CLS_SUB "OFF" CACHE STRING "echo_lru perf: ClassifyEvict sub-slot stamps (ON/OFF)")
if(NOT ECHO_PERF_CLS_SUB MATCHES "^(ON|OFF)$")
    message(FATAL_ERROR "ECHO_PERF_CLS_SUB 只能为 ON/OFF")
endif()
if(ECHO_PERF_CLS_SUB STREQUAL "ON" AND NOT ECHO_PERF_STEP)
    message(FATAL_ERROR "ECHO_PERF_CLS_SUB=ON 需要 ECHO_PERF_STEP=ON")
endif()
if(ECHO_PERF_CLS_SUB STREQUAL "ON")
    list(APPEND ECHO_FLAGS -DECHO_PERF_CLS_SUB)
endif()
# [v2 debug] ECHO_V2_DEBUG_CUTOFF=N: Process 在第 N 阶段后提前 return (仅 kernel 侧,
#   用于二分定位设备侧 trap; 产物目录 build_v2dbg/, 不覆盖正式构建)。
#   阶段: 1=prologue 2=Step0 3=Step1 4=Step2 5=Step3 6=Step4 7/0=全程。
set(ECHO_V2_DEBUG_CUTOFF "0" CACHE STRING "echo_lru v2 debug: early-return after stage N (0=off)")
if(NOT ECHO_V2_DEBUG_CUTOFF STREQUAL "0")
    list(APPEND ECHO_FLAGS -DECHO_V2_DEBUG_CUTOFF=${ECHO_V2_DEBUG_CUTOFF})
endif()
# [v2.1 2026-10-20] ECHO_V2_SKIP_REBUILD 与 9 个 ECHO_V2_RB_* 旋钮已删: 它们服务
#   旧 LruRebuild 的栈溢出排查 (§9.18), 重建路径已随单趟分类重构消失。旋钮结论
#   本就不跨二进制 (每个旋钮=不同栈帧形态), 旧实验记录见 git 历史与 deep-dive。

# [v2 debug] Echo kernel 的 bisheng 优化级别 (默认 -O3)。v2 trap 排查: 同源码不同
#   优化级别 = 零语义改动的 codegen 判别实验 (§7.9 先例: 本栈存在编译单元整体
#   属性触发的设备 fault)。
set(ECHO_KERNEL_OPT_LEVEL "-O3" CACHE STRING "bisheng optimization level for echo kernel (-O0/-O1/-O2/-O3)")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(KERNEL_OPT_FLAGS ${ECHO_KERNEL_OPT_LEVEL})
else()
    set(KERNEL_OPT_FLAGS ${ECHO_KERNEL_OPT_LEVEL})
endif()
set(OP_INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/simt" "${CMAKE_CURRENT_SOURCE_DIR}/csrc/echo")
set(KERNEL_INCLUDE_ARGS "")
foreach(_dir IN LISTS CANN_INCLUDE_DIRS OP_INCLUDE_DIRS)
    list(APPEND KERNEL_INCLUDE_ARGS "-I${_dir}")
endforeach()
file(GLOB KERNEL_HEADERS CONFIGURE_DEPENDS "csrc/simt/*.h" "csrc/echo/*.h")
set(KERNEL_OBJECTS "")
foreach(_name IN ITEMS simt echo echo_v2_kernel2 echo_v2_sort_tu)
    if(_name STREQUAL "simt")
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/simt/sparse_kv_plan_kernel.cpp")
        set(_flags ${SIMT_FLAGS})
    elseif(_name STREQUAL "echo_v2_sort_tu")
        # [v3.1 sortjoin 独立 TU 2026-11-12] k0 (排序预 kernel) = echo_v2_sort_tu.cpp
        #   —— 拆自 echo_v2_kernel2.cpp 的独立编译单元, 诊断期二分产物; 坑手册
        #   #17 (向量壳层裸 __gm__ 标量写地址损坏, main 3492328, 分支合流时入列)
        #   定案后定版为永久形态: sortedOcc 写走 VF 帧 (writeSortedOccFrame,
        #   asc_vf_call 发射) + 管线 CopyOut 走 MTE ⟹ **需要 simt_api 头族**
        #   (asc_vf_call/dim3/threadIdx, include simt_api/asc_simt.h —— k2 同款
        #   通道, CANN include 路径, 见 TU 头注释 include 面论证)。SIMT_FLAGS 组
        #   (与 echo_v2_kernel2 同款 —— mixed 外壳形态; ECHO_FLAGS 侧旋钮不适用)。
        #   产物 kernel_echo_v2_sort_tu.o 经 KERNEL_OBJECTS 自动入 simt_vs_echo_ops
        #   (.so 名与加载点零变化); 头依赖由 KERNEL_HEADERS GLOB (csrc/echo/*.h)
        #   覆盖新头 echo_v2_sort_tu_launch.h。
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/echo/echo_v2_sort_tu.cpp")
        set(_flags ${SIMT_FLAGS})
    elseif(_name STREQUAL "echo_v2_kernel2")
        # [v2.9 环二 2026-10-31] kernel-2 (echo_v2_kernel2, 混合基座: 壳 compress
        #   + VF 簿记, 规格 docs/echo_v29_conversion_spec.md §2): SIMT_FLAGS 组
        #   (mixed 外壳形态 —— v2.8 echo_compress item 的同款落点形态; echo TU
        #   本体的 ECHO_FLAGS/ECHO_COMPILE_MODE 旋钮不适用于本 TU, 恒 SIMT_FLAGS)。
        #   产物 kernel_echo_v2_kernel2.o 经 KERNEL_OBJECTS 自动入 simt_vs_echo_ops
        #   (.so 名与 compare.py 加载点零变化; 双模式同 .so 先例 = 现 simt+echo
        #   双 TU + v2.8 的 echo_compress 三 TU)。头依赖由 KERNEL_HEADERS GLOB
        #   (csrc/echo/*.h) 覆盖新头 echo_v2_kernel2_launch.h。⚠ ECHO_PERF_STEP/
        #   CUTOFF 等 ECHO_FLAGS 侧旋钮刻意不进本 TU (kernel-2 侧打点 = 环三
        #   工具链; 首轮交付 = 机制落地, 编译面最小)。
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/echo/echo_v2_kernel2.cpp")
        set(_flags ${SIMT_FLAGS})
        # [44 线 2026-11-16] ECHO_V2_ABLATE 消融宏直通本 TU（收集器见上方
        #   ECHO_V2_DIAG_FLAGS 声明处——通道断裂教训的复发防线：本 TU 恒消费
        #   SIMT_FLAGS，ECHO_FLAGS 通道无效；三链 grep 闭环的第三链 = 本处
        #   _flags 拼接）。
        list(APPEND _flags ${ECHO_V2_DIAG_FLAGS})
    else()
        # [v3.2 k1-ws 2026-11-13] echo TU（echo_lru_launch.cpp → echo_lru_kernel.h
        #   = k1-ws UB 工作集版）整体转**混合形态**（壳 + asc_vf_call 帧 +
        #   __simt_callee__：TPipe/TBuf/MrgSort/事件对需要 kernel_operator.h 的
        #   向量 API 面 —— 坑手册 #12 分层墙；csrc/simt / echo_v2_kernel2 /
        #   echo_v2_sort_tu 同款 SIMT_FLAGS 组）。ECHO_FLAGS 的纯 SIMT 基组
        #   （--enable-simt）随 v3.1 文体退役。THREAD_NUM_OVERRIDE 追加保留
        #   （本 TU 无消费者 = 惰性；plugin 侧定义照旧）。
        # ⚠ 旋钮退役登记（k2 先例：混合 TU 零打点）：ECHO_PERF_STEP /
        #   ECHO_PERF_DRAIN / ECHO_PERF_CLS_SUB / ECHO_V2_DEBUG_CUTOFF 对本 TU
        #   全部失效（宏不进本 TU——plugin 侧的 workspace 容量校验仍感知
        #   ECHO_PERF_STEP，无害；A 侧分步观测移交 profile_kernel 的 k1 分项
        #   P50，echo_perf_step.py 的 k1 戳退役 = 工具链登记项）。
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/echo/echo_lru_launch.cpp")
        set(_flags ${SIMT_FLAGS})
        list(APPEND _flags -DECHO_LRU_THREAD_NUM_OVERRIDE=${ECHO_LRU_THREADS})
        # [2026-11-16 消融通道断裂修复] ECHO_WS_* 诊断宏直通本 TU（收集器见上
        #   方 ECHO_WS_DIAG_FLAGS 声明处的断裂定案）。
        list(APPEND _flags ${ECHO_WS_DIAG_FLAGS})
    endif()
    set(_object "${CMAKE_CURRENT_BINARY_DIR}/kernel_${_name}.o")
    add_custom_command(OUTPUT "${_object}"
        COMMAND "${BISHENG_CXX}" --npu-arch=dav-3510 -xasc -std=c++17 -fPIC
                ${KERNEL_OPT_FLAGS} ${_flags} ${KERNEL_INCLUDE_ARGS}
                -c "${_source}" -o "${_object}"
        DEPENDS "${_source}" ${KERNEL_HEADERS}
        COMMENT "bisheng 编译 ${_name} kernel" VERBATIM)
    list(APPEND KERNEL_OBJECTS "${_object}")
endforeach()
set_source_files_properties(${KERNEL_OBJECTS} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)

# 4. 系统 C++ 编译两个 plugin，合并 kernel object，得到可被 torch.ops 加载的库。
# TORCH_LIBRARY 的静态初始化已负责注册，不需要 Python 包/pybind 入口。
add_library(simt_vs_echo_ops SHARED
    csrc/simt/sparse_kv_plan_plugin.cpp
    csrc/echo/echo_lru_plugin.cpp
    ${KERNEL_OBJECTS})
separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(simt_vs_echo_ops PRIVATE ${TORCH_CXX_FLAGS_LIST})
target_include_directories(simt_vs_echo_ops SYSTEM PRIVATE
    ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_DIR}/include"
    ${CANN_INCLUDE_DIRS} ${Python3_INCLUDE_DIRS} ${OP_INCLUDE_DIRS})
target_link_directories(simt_vs_echo_ops PRIVATE
    ${TORCH_LIB_DIR} ${TORCH_NPU_LIB_DIR} ${CANN_LIB_DIR} ${CANN_RUNTIME_LIB_DIR})
# 保留 main 已上机验证的库列表，尤其 platform / tiling_api / runtime。
target_link_libraries(simt_vs_echo_ops PRIVATE
    torch torch_cpu torch_python c10 torch_npu ascendcl tiling_api platform
    "${ASCENDC_RUNTIME_LIBRARY}")
if(ECHO_PERF_STEP)
    target_compile_definitions(simt_vs_echo_ops PRIVATE ECHO_PERF_STEP)
endif()
# 与 ECHO_FLAGS 里 kernel 侧的 -DECHO_LRU_THREAD_NUM_OVERRIDE 必须同值：
# plugin 用 ECHO_LRU_THREAD_NUM 做 <<<>>> 的 blockDim（echo_lru_launch.cpp）。
target_compile_definitions(simt_vs_echo_ops PRIVATE ECHO_LRU_THREAD_NUM_OVERRIDE=${ECHO_LRU_THREADS})
set_target_properties(simt_vs_echo_ops PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
