#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# 只做两件事：CMake 配置 → 编译本目录两个算子的共享库，不依赖原工程。
# ECHO_PERF_STEP=ON（或 --perf-step）构建带分步打点的 Echo kernel 到 build_perf/，
# 供 echo_perf_step.py 使用；普通构建（compare.py 用）不受影响，产物在 build/。
# ECHO_PERF_DRAIN=ON（[v2.1-prof 2026-10-20]，需配 ECHO_PERF_STEP=ON）：打点构建的
# 扰动测量模式——PerfEnd 读 clock 前先 SyncGrid 排空写缓冲，量"真实边界 vs 记账
# 边界"差；每标记 +一道栅栏价，强扰动、结论仅本二进制有效，产物进 build_v2dbg/。
# ECHO_PERF_CLS_SUB=ON（[v2.3-prof 2026-10-21]，需配 ECHO_PERF_STEP=ON）：
# ClassifyEvict 内视图子槽打点——OpClassifyMaskEmit [v2.9] 7 个边界截点（chunk 域
# 相位序）+ 6 个 wrapper 戳（needFree/入口/序言/avail/调用/返回，分解主槽−子槽
# per-block 恒定差）的 t0 绝对戳写入主打点区之后的独立追加区（主 24 槽系统零
# 改动；region 容量 16 槽 = Op 内 7 + 保留 3 + wrapper 6），reader =
# debug_cls_sub.py；诊断旋钮（每行 ~13 次 t0 写，强扰动、结论仅本二进制有效），
# 产物进 build_v2dbg/。⚠ 旋钮已挂起（354 第七例，§9.30 二轮）——形态保真保留。
# --threads=N（或环境变量 ECHO_LRU_THREADS，默认 1024）覆盖 Echo 每核线程数，
# 透传 -DECHO_LRU_THREADS=N 给 CMake；N != 1024 时产物改放 build_t{N} /
# build_perf_t{N}，避免不同线程数配置互相覆盖构建产物。
# ECHO_MODE=mixed（[v2.8-P0 2026-10-29] 可行性实验，默认 pure）：echo TU 的编译
# 基组翻成 csrc/simt 同款 SIMT_FLAGS（mixed 外壳+VF）——验证现有纯 SIMT 代码
# 在 mixed 编译模式下编译/golden/量级三问，决定 v2.8 向量代码进 kernel 形态
# （方案 A 单 kernel 翻模式 vs 方案 B 拆 kernel，docs/ascend_hybrid_paradigm.md
# §6.4）。产物进 build_v2dbg/（正式构建零变化）；⚠ 旋钮 = 不同二进制，结论仅
# 本二进制有效（stack-overflow 文档 §5）。
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BUILD_PYTHON="${PYTHON:-python3}"
BUILD_JOBS="${JOBS:-4}"
SOC_VERSION="ascend950"
PERF_STEP="${ECHO_PERF_STEP:-OFF}"
PERF_DRAIN="${ECHO_PERF_DRAIN:-OFF}"
PERF_CLS_SUB="${ECHO_PERF_CLS_SUB:-OFF}"
WS_PHASE="${ECHO_WS_PHASE:-OFF}"
ECHO_THREADS="${ECHO_LRU_THREADS:-1024}"
V2_CUTOFF="${ECHO_V2_DEBUG_CUTOFF:-0}"
# [v2.1 2026-10-20] ECHO_V2_SKIP_REBUILD 与 9 个 ECHO_V2_RB_* 旋钮已删: 它们服务
#   旧 LruRebuild 的栈溢出排查 (§9.18), 重建路径已随单趟分类重构消失。旋钮结论
#   本就不跨二进制 (每个旋钮=不同栈帧形态), 旧实验记录见 git 历史与 deep-dive。
V2_KOPT="${ECHO_V2_KOPT:--O3}"
ECHO_MODE_V="${ECHO_MODE:-mixed}"   # [v3.2] echo TU 恒混合形态（pure 随 k1-ws 退役）
for arg in "$@"; do
    case "$arg" in
        --soc=*) SOC_VERSION="${arg#*=}" ;;
        --perf-step) PERF_STEP=ON ;;
        --threads=*) ECHO_THREADS="${arg#*=}" ;;
        --help|-h)
            echo "用法: PYTHON=python3 JOBS=4 bash build.sh --soc=ascend950 [--perf-step] [--threads=N]"
            echo "或:   ECHO_PERF_STEP=ON bash build.sh      # 分步打点构建, 产物在 build_perf/"
            echo "或:   ECHO_PERF_STEP=ON ECHO_PERF_DRAIN=ON bash build.sh  # 打点+每标记排空(扰动测量), 产物在 build_v2dbg/"
            echo "或:   ECHO_PERF_STEP=ON ECHO_PERF_CLS_SUB=ON bash build.sh  # 打点+ClassifyEvict子槽打点, 产物在 build_v2dbg/"
            echo "      [v3.2] ECHO_MODE=pure 已退役 (echo TU 恒 mixed; k1-ws 混合形态)"
            echo "或:   ECHO_LRU_THREADS=512 bash build.sh   # 等价 --threads=512, 产物在 build_t512/"
            echo "--threads=N / 环境变量 ECHO_LRU_THREADS: Echo 每核线程数 (32 的倍数, [64,1024], 默认 1024);"
            echo "  N != 1024 时构建目录为 build_t{N} (打点构建为 build_perf_t{N}), 与默认产物互不覆盖。"
            echo "ECHO_PERF_DRAIN=ON: PerfEnd 读 clock 前先 SyncGrid 排空写缓冲 (量'真实边界 vs 记账边界'),"
            echo "  需配 ECHO_PERF_STEP=ON; 强扰动(每标记 +一道栅栏价), 结论仅本二进制内有效, 产物进 build_v2dbg/。"
            echo "ECHO_PERF_CLS_SUB=ON: ClassifyEvict 内视图子槽打点 ([v2.9] 容量 16 槽 = Op 内 7 + 保留 3 + wrapper 6, reader=debug_cls_sub.py; 旋钮已挂起——354 第七例),"
            echo "  需配 ECHO_PERF_STEP=ON; 诊断旋钮(每行 ~13 次 t0 写), 结论仅本二进制内有效, 产物进 build_v2dbg/。"
            echo "可覆盖: ASCEND_CANN_PACKAGE_HOME, BISHENG_CXX, ASCENDC_RUNTIME_LIBRARY"
            exit 0 ;;
        *) echo "未知参数: $arg" >&2; exit 2 ;;
    esac
done
if [[ "$SOC_VERSION" != "ascend950" ]]; then
    echo "仅支持 --soc=ascend950" >&2
    exit 2
fi
if [[ "$PERF_STEP" != "ON" && "$PERF_STEP" != "OFF" ]]; then
    echo "ECHO_PERF_STEP 只能为 ON/OFF" >&2
    exit 2
fi
if [[ "$PERF_DRAIN" != "ON" && "$PERF_DRAIN" != "OFF" ]]; then
    echo "ECHO_PERF_DRAIN 只能为 ON/OFF" >&2
    exit 2
fi
if [[ "$PERF_DRAIN" == "ON" && "$PERF_STEP" != "ON" ]]; then
    # 排空语义依附于打点 (PerfEnd), 打点不开则旋钮无从生效 —— 显式拒绝而非静默忽略,
    #   防止"以为在测排空边界, 实际是普通构建"的错位结论 (测量工具最忌静默失效)。
    echo "ECHO_PERF_DRAIN=ON 需要 ECHO_PERF_STEP=ON (打点不开则排空无从谈起)" >&2
    exit 2
fi
if [[ "$PERF_CLS_SUB" != "ON" && "$PERF_CLS_SUB" != "OFF" ]]; then
    echo "ECHO_PERF_CLS_SUB 只能为 ON/OFF" >&2
    exit 2
fi
if [[ "$PERF_CLS_SUB" == "ON" && "$PERF_STEP" != "ON" ]]; then
    # 子槽区布局依附主打点区 (kernel Init 在主区 elemOff 推进后追加, 主区推进被
    #   #ifdef ECHO_PERF_STEP 门控) —— 只开 CLS_SUB 时子槽区会叠在主区上, 与 DRAIN
    #   同型显式拒绝; kernel 侧另有 #error 兜底手工编译。
    echo "ECHO_PERF_CLS_SUB=ON 需要 ECHO_PERF_STEP=ON (子槽区布局依附主打点区)" >&2
    exit 2
fi
if ! [[ "$ECHO_THREADS" =~ ^[0-9]+$ ]] || (( ECHO_THREADS % 32 != 0 || ECHO_THREADS < 64 || ECHO_THREADS > 1024 )); then
    echo "--threads / ECHO_LRU_THREADS 必须是 32 的倍数且在 [64,1024]: $ECHO_THREADS" >&2
    exit 2
fi
if ! [[ "$V2_KOPT" =~ ^-O[0123]$ ]]; then
    echo "ECHO_V2_KOPT 必须是 -O0/-O1/-O2/-O3: $V2_KOPT" >&2
    exit 2
fi
if [[ "$ECHO_MODE_V" != "pure" && "$ECHO_MODE_V" != "mixed" ]]; then
    echo "ECHO_MODE 只能为 pure/mixed: $ECHO_MODE_V" >&2
    exit 2
fi
# [v3.2 k1-ws] pure 模式随 echo TU 混合化退役（TPipe/MrgSort 需向量 API 面）——
# 响亮拒绝历史调用方，防"以为在跑纯 SIMT 基线"的错位结论。
if [[ "$ECHO_MODE_V" == "pure" ]]; then
    echo "ECHO_MODE=pure 已随 v3.2 k1-ws 退役 (echo TU = 混合形态壳+帧); 请移除该调用" >&2
    exit 2
fi
if ! [[ "$V2_CUTOFF" =~ ^[0-5]$ ]]; then
    # [v2.9] 阶梯收窄: 环一 kernel-1 只剩 A 侧 1..5 检查点 (后半随 kernel-2 拆分
    #   退役)。显式拒绝 6..8 而非静默全跑 (v2.7 旧位) —— cutoff 的全部价值 =
    #   "截断 → golden 挂" 的二分信号, 一个不截任何东西的 cutoff 会污染二分链
    #   (与 ECHO_PERF_DRAIN/CLS_SUB 的显式拒绝同型纪律)。
    echo "ECHO_V2_DEBUG_CUTOFF 必须是 0..5 (0=正式构建产物build/; 1..5=调试构建产物build_v2dbg/, [v2.9] A 侧阶段: 1=prologue 2=Step0 3=StepF后[cold 快路径止于此] 4=Step1后 5=掩码发射后[=A 末,kernel-2 照常跑]); 6..8 是 v2.7 旧位, v2.9 已无对应检查点: $V2_CUTOFF" >&2
    exit 2
fi
# 使用激活环境中的确切解释器，也让 CMake 使用同一个解释器。
BUILD_PYTHON="$(command -v -- "$BUILD_PYTHON")"
BUILD_DIR="$SCRIPT_DIR/build"
if [[ "$PERF_STEP" == "ON" ]]; then
    BUILD_DIR="$SCRIPT_DIR/build_perf"
fi
if [[ "$V2_CUTOFF" != "0" || "$V2_KOPT" != "-O3" || "$PERF_DRAIN" == "ON" || "$PERF_CLS_SUB" == "ON" || "$WS_PHASE" == "ON" ]]; then
    # v2 调试构建 (阶段截断/优化档/打点排空扰动模式/ClassifyEvict 子槽打点/编译
    #   模式可行性实验) 使用独立目录, 不覆盖正式产物。
    BUILD_DIR="$SCRIPT_DIR/build_v2dbg"
fi
if [[ "$ECHO_THREADS" != "1024" ]]; then
    # 线程数消融配置使用独立构建目录, 避免覆盖默认 1024 线程的产物。
    if [[ "$PERF_STEP" == "ON" ]]; then
        BUILD_DIR="$SCRIPT_DIR/build_perf_t${ECHO_THREADS}"
    else
        BUILD_DIR="$SCRIPT_DIR/build_t${ECHO_THREADS}"
    fi
fi
# [v3.2.1 消融诊断 2026-11-16] ECHO_WS_ABLATE=build/scan（单选）——kernel.h 旁
#   路宏（MrgSort 本体 / 驻留扫描），perf-only（golden 必挂=预期）；产物进
#   build_v2dbg/ 不覆盖正式 build/；结论仅本二进制内有效（旋钮纪律）。
WS_ABLATE="${ECHO_WS_ABLATE:-none}"
if ! [[ "$WS_ABLATE" =~ ^(none|build|scan|mask|front|dedup|finalize|pack|noop)$ ]]; then
    echo "ECHO_WS_ABLATE 只能为 none/build/scan/mask/front/dedup/finalize/pack/noop（消融单选）: $WS_ABLATE" >&2
    echo "  build=MrgSort | scan=驻留扫描 | mask=掩码发射 | front=前相 | dedup=去重 | finalize=终结 | pack=输入搬运 | noop=prologue 地板（轮5终极判别）" >&2
    echo "  none = 正常构建（默认）" >&2
    exit 2
fi
# [v3.2.1 轮4] 帧线程数对照（非 512 = 诊断轮，同导向 build_v2dbg/）
WS_THREADS="${ECHO_WS_THREADS:-512}"
if ! [[ "$WS_THREADS" =~ ^(128|256|512|1024)$ ]]; then
    echo "ECHO_WS_THREADS 只能为 128/256/512/1024: $WS_THREADS" >&2
    exit 2
fi
if [[ "$WS_ABLATE" != "none" ]]; then
    BUILD_DIR="$SCRIPT_DIR/build_v2dbg"
    echo "⚠ 消融诊断构建（ECHO_WS_ABLATE=$WS_ABLATE）——golden 必挂（预期，perf-only 轮），产物在 $BUILD_DIR（勿用于正式验证）" >&2
fi
if [[ "$WS_THREADS" != "512" ]]; then
    BUILD_DIR="$SCRIPT_DIR/build_v2dbg"
    echo "⚠ 帧线程对照构建（ECHO_WS_THREADS=$WS_THREADS）——栅栏份额判别轮（golden 可过但口径特殊），产物在 $BUILD_DIR" >&2
fi
# [44 线 2026-11-16] ECHO_V2_ABLATE（k2 消融旋钮——echo_v2_kernel2.cpp 调用点
#   旁路宏，k1 侧 ECHO_WS_ABLATE 同款模式）：任务 = mtp=3 full_75 的 k2
#   26.27 μs 构成分解（44 线主攻第一步）。值语义/毒化面/判定门/owner 命令单
#   = csrc/echo/echo_v2_kernel2.cpp 头部 [44 线 k2 消融旋钮] 块；perf-only
#   （golden 必挂=预期）；产物进 build_v2dbg/ 不覆盖正式 build/；结论仅本
#   二进制内有效（旋钮纪律）。
V2_ABLATE="${ECHO_V2_ABLATE:-none}"
if ! [[ "$V2_ABLATE" =~ ^(none|noop|emit|scatter|freep|merge|tail|alloc|sync)$ ]]; then
    echo "ECHO_V2_ABLATE 只能为 none/noop/emit/scatter/freep/merge/tail/alloc/sync（消融单选）: $V2_ABLATE" >&2
    echo "  noop=k2 全跳(prologue 地板) | emit=壳 compress 段 | scatter=lru K/H 重建 | freep=受害清理+推栈" >&2
    echo "  merge=miss 准入链 | tail=compact 尾填+freed-unused | alloc=A 段+尾零+折叠 | sync=行末栅栏(dcci)" >&2
    echo "  none = 正常构建（默认）" >&2
    exit 2
fi
if [[ "$WS_ABLATE" != "none" && "$V2_ABLATE" != "none" ]]; then
    # 同开 = k1/k2 同时带旁路 ⟹ 消融差无法归因到哪个 kernel（混淆归因防线；
    #   CMake 侧同款 FATAL = 双侧拒绝——单独直接 cmake 调用也拦得住）。
    echo "ECHO_WS_ABLATE(k1)=$WS_ABLATE 与 ECHO_V2_ABLATE(k2)=$V2_ABLATE 不可同开——逐个开（混淆归因防线）" >&2
    exit 2
fi
if [[ "$V2_ABLATE" != "none" ]]; then
    BUILD_DIR="$SCRIPT_DIR/build_v2dbg"
    echo "⚠ k2 消融诊断构建（ECHO_V2_ABLATE=$V2_ABLATE）——golden 必挂（预期，perf-only 轮），产物在 $BUILD_DIR（勿用于正式验证）" >&2
fi
CMAKE_ARGS=(
    -S "$SCRIPT_DIR" -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release -DNPU_ARCH="$SOC_VERSION"
    -DECHO_PERF_STEP="$PERF_STEP" -DECHO_PERF_DRAIN="$PERF_DRAIN" -DECHO_PERF_CLS_SUB="$PERF_CLS_SUB" -DECHO_LRU_THREADS="$ECHO_THREADS" -DECHO_V2_DEBUG_CUTOFF="$V2_CUTOFF"
    -DECHO_COMPILE_MODE="$ECHO_MODE_V"
    -DECHO_KERNEL_OPT_LEVEL="$V2_KOPT"
    -DECHO_WS_ABLATE="$WS_ABLATE"
    -DECHO_WS_THREADS="$WS_THREADS"
    -DECHO_WS_PHASE="$WS_PHASE"
    -DECHO_V2_ABLATE="$V2_ABLATE"
    -DPython3_EXECUTABLE="$BUILD_PYTHON")
for name in ASCEND_CANN_PACKAGE_HOME BISHENG_CXX ASCENDC_RUNTIME_LIBRARY; do
    if [[ -n "${!name:-}" ]]; then
        CMAKE_ARGS+=("-D$name=${!name}")
    fi
done
# [2026-11-12 owner 指令] 每次构建前完全清空产物目录——增量构建的依赖跟踪
#   不可信（自定义编译命令缺 depfile 时改 .cpp 不触发重编，诊断轮次可能全程
#   跑在陈旧 .so 上——六轮标记试验"全部无效"与之自洽）。代价 = 每次全量
#   重编（分钟级），换取二进制身份确定性。
rm -rf "$BUILD_DIR"
cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" --target simt_vs_echo_ops --parallel "$BUILD_JOBS"
echo "已构建: $BUILD_DIR/libsimt_vs_echo_ops.so"
if [[ "$V2_ABLATE" != "none" ]]; then
    # [44 线 k2 消融] 消融构建的正式验证不可跑（golden 必挂 = 预期）——下一步
    #   一律带病采集（--skip-verify + --library 本目录）；k2 分项 P50 判读,
    #   判定门 = kernel2.cpp 头部 [44 线 k2 消融旋钮] 块。
    echo "下一步: bash profile_kernel.sh --device <空卡> --library $BUILD_DIR/libsimt_vs_echo_ops.so --skip-verify --mtp 3 --scenario full_cache_75pct  # k2 消融轮 (k1/k2 分项 P50 判读)"
elif [[ "$PERF_STEP" == "ON" ]]; then
    if [[ "$PERF_CLS_SUB" == "ON" ]]; then
        echo "下一步: $BUILD_PYTHON $SCRIPT_DIR/debug_cls_sub.py --device 1"
    else
        echo "下一步: $BUILD_PYTHON $SCRIPT_DIR/echo_perf_step.py --device 1"
    fi
else
    echo "下一步: $BUILD_PYTHON $SCRIPT_DIR/compare.py --device 1 --warmup 2 --repeat 4 --verify-each-sample"
fi
