// echo_lru 纯 SIMT 版本 — tiling 结构 (Path A: 每核连续行段, 无跨核同步).
//
// [v2 维护序 2026-10-19] 淘汰路径状态从 pri 时间戳换成 lru 顺序数组
//   (秩→槽位); kernel 详见 echo_lru_kernel.h 头注释与 deep_dive §9.17.
//   排布不变: Path A 每核处理自己连续行段, 步间块内栅栏 (无 grid_group).
//
// 历史包袱: 下方头注释曾描述 "Plan B / grid_group::sync" 时代排布, 已废止 ——
//   以 kernel 实际代码 (Path A) 为准.

#ifndef ECHO_LRU_TILING_H
#define ECHO_LRU_TILING_H

#include <cstdint>

namespace ascend_kernel {

// 纯 SIMT 每核启动线程数上限. __launch_bounds__ 与 host <<<grid, block, dynUB, stream>>>
// 的 block 维同源. kernel 内部全部 blockDim.x 自适应, 改此值即改每核线程数上限.
// [线程数消融] 可用 CMake 缓存变量 ECHO_LRU_THREADS 覆盖 (build.sh --threads=N 或
//   环境变量 ECHO_LRU_THREADS), CMake 经 -DECHO_LRU_THREAD_NUM_OVERRIDE=N 同时注入
//   kernel 与 plugin 两处 (必须同值: plugin 用该常量做 <<<>>> 的 blockDim clamp).
//   约束: 32 的倍数 (warp 大小, 见下方 static_assert)、>= 64 (plugin 自适应 blockDim
//   的下界)、<= 1024 (AIV launch 上限).
//   用法: bash build.sh --threads=512 → 产物在 build_t512/ (默认 1024 在 build/).
//   [性能对比] 默认设 1024; 消融矩阵见 README "线程数 / blockNum / batch 消融".
#ifdef ECHO_LRU_THREAD_NUM_OVERRIDE
constexpr uint32_t ECHO_LRU_THREAD_NUM = ECHO_LRU_THREAD_NUM_OVERRIDE;
#else
constexpr uint32_t ECHO_LRU_THREAD_NUM = 1024;
#endif
static_assert(ECHO_LRU_THREAD_NUM % 32u == 0u, "ECHO_LRU_THREAD_NUM must be a multiple of warp size 32");
static_assert(ECHO_LRU_THREAD_NUM >= 64u, "ECHO_LRU_THREAD_NUM must cover plugin blockDim floor");
static_assert(ECHO_LRU_THREAD_NUM <= 1024u, "ECHO_LRU_THREAD_NUM exceeds AIV launch bounds");

// ---- 缓冲上界 (host/device 共享) ----
// [v2] 基数选择已删除: ARGTOPK_UB_ELEMS 转为通用 UB 池容量 (scanScratch/flags/
//   aAt/lru/hExcl/aExcl/freeIdx 分段, 见 EchoLruKernel::Init; 基准形态峰值
//   128 + 5*(B+1) + rowsPerCore*topkDim ≈ 22.6K)。ARGTOPK_B_MAX 仍为 plugin
//   侧 B 上界 CHECK; 其余 ARGTOPK_* 常量为遗留无引用 (保留防外部引用断裂)。
constexpr uint32_t ARGTOPK_B_MAX = 16384;         // B 上界 (per-request KV block 数 / buffer 容量; plugin CHECK)
                                                  // [2026-11-18 owner 需求] 4096→8192→16384：
                                                  //   最终算子 capacity = P·topk（P=1/4/8 →
                                                  //   2048/8192/16384）。16384 档的预算前提 =
                                                  //   k1 lru staging 退役（P_chunk=4 时
                                                  //   164.75KiB）+ k2 surv/hit 共享区
                                                  //   （150.5KiB）；两刀已落地并实测。
                                                  //   ⚠ P=8 的形状门仍为 {1,2,4}（2×4 分块
                                                  //   未实施）；B=16384 目前 K2-C 只支持
                                                  //   rpc=1（生产 rows=32/blocks=32 满足）。
constexpr uint32_t ARGTOPK_NPAD_MAX = 128;        // [v2 遗留] 基数选择时代的占位常量, 无引用
constexpr uint32_t ARGTOPK_GM_NPAD_MAX = 8192;    // [v2 遗留] GM 调试 dump 区容量 (dump 区已随基数选择删除), 无引用
constexpr uint32_t ARGTOPK_UB_NPAD_MAX = 8192;    // = next_pow2(ARGTOPK_B_MAX+1), UB 池分段基准
constexpr uint32_t ARGTOPK_UB_ELEMS = 4u * ARGTOPK_UB_NPAD_MAX;  // 单大 __ubuf__ 数组总元素 (v2: 通用 UB 池)
constexpr uint32_t ARGTOPK_GROUP_THREADS = 64;    // [v2 遗留] 基数选择直方图线程数, 无引用

// ---- [v2.9.3 2026-11-02] lru 张量行距 (词) = B + ECHO_LRU_ROW_PAD (生产 B=4096 → 4104) ----
// 为什么改: 旧行距 B+1 (4097) 使每行基址仅 4B 对齐 (4097×4=16388B, %32=4) ——
//   kernel-2 壳 compress 的 CopyIn 只能读 workspace 里的 w 对齐拷贝段 (kernel-1
//   MaskEmit 的两循环整行搬运, 刀③ 的消除对象)。垫 8 词后行距 4104×4=16416B
//   恰为 32 的倍数 ⟹ lru 每行基址 32B 对齐 (张量基址对齐 + 行距 32B 倍数的
//   既有 idiom), 壳可 MTE 直读 lru 行 [0,B), w 拷贝与 w scratch 段整体退役。
// 为什么是 8 不是 1..7: 8 词 = 32B 的最小整垫 (对齐要求); 4 是不够的
//   (B+4=4100 → 16400B, %32=16)。一般 B 形态: pitch = B+8 保持 B 的 mod-8
//   残差 —— B 为 8 的倍数 (含生产 4096) 时行距恒 32B 对齐; 其余 B 的对齐性
//   退化为 B 自身 (masks 行距 "一般形态为防御面" 的同款注记, kernel.h Init)。
// 前置核查结论 (判定 pitch 取值, 2026-11-02 全量 grep):
//   lru 的 index B 被 OpResetDthLru 写 (写宽 [0,B+1), decode anyReset 路径与
//   init 入口同经此 Op) + kernel-2 OpAllocAppend2 的 spec 尾零循环写 p<=B;
//   若 pitch=B 则该写越行 (row r 的 B 位 = row r+1 的 0 位)。⟹ pitch = B+8。
//   (ClassifyMaskEmit 读 [0,occ) / scatter 写 [0,B) / FreshDispatch 写
//   [0,effTopk) 均不触 B —— 但 reset/init 写宽已是决定性的。)
// pad 语义 (死垫区 [B, B+8), 数据路径零读写):
//   - 初始零 (compare.py make_echo_initial) + 参考零 (reference 的尾零/复位
//     清零写满全行, 值恒 0) —— golden 全张量逐位比对含垫区, 两侧恒等;
//   - reset 覆盖: OpResetDthLru 的 lru 清零写宽扩到 [0,PITCH) —— compare.py
//     init-golden 的 -777 整张量污染由它洗掉 (污染哨兵强度不降); 正常链路的
//     簿记 (MaskEmit/scatter/AllocAppend/FreshDispatch) 永不读写垫区;
//   - dth 不动: 行距仍 B+1 (其 [0,B] 槽位被 flags clamp 的 sv<=B 路径读取)。
// 宏而非常量的原因: pitch 依赖运行时 B (tiling.topkBufferB), 编译期只能给
//   垫宽常量; 宏文本展开跨三域 (k1 纯 SIMT TU / k2 混合 TU 的 __simt_callee__
//   (不可调普通函数) / host g++) 全部安全 —— ECHO_V2_UB_HIT_OFF 同款纪律。
// 使用方: kernel.h (OpResetDthLru/FreshDispatch/ClassifyMaskEmitAllRows)、
//   echo_v2_kernel2.cpp (OpClassifyScatter2/OpAllocAppend2/壳 CopyIn)、
//   plugin Check/InitCheck (lru 张量形状 [rows, capacity+PAD])、checks 检查
//   harness (本地副本 + 顶部防漂移断言)、compare.py (Python 镜像, 数值 8 +
//   注释指回本处)。
constexpr uint32_t ECHO_LRU_ROW_PAD = 8;
#define ECHO_LRU_ROW_PITCH(B_) ((B_) + (ascend_kernel::ECHO_LRU_ROW_PAD))  // [构建修] 宏体全限定 — 常量在 ascend_kernel 命名空间内, 裸展开在 TU 命名空间外 (k2 编译错误实锤)

// ---- [Perf 分步打点] ECHO_PERF_STEP 编译宏打开时, 每核把 Process 各标记点的 t0
//   clock() 绝对时间戳 (低 32 位, int32) 写入 workspace 尾部
//   stepAbs[blockIdx.x * ECHO_PERF_NUM_STEPS + slotIdx].
//   [v2] 曾为 18 个非 spec 步的 t0 差值 (spec 构建 26 步);
//   [v2.1-prof 2026-10-20] 改为绝对时间戳 + entry/prologue 纳入;
//   [v2.2 2026-10-20 flags 世代号化] prologue 两槽 (OpZeroFlags/SyncGrid) 删除
//   (槽位 29→27, 历史);
//   [v2.5 2026-10-22 Step5 簇融合] OpMissCumsum + SyncGrid + OpSetUpdate 三槽合一
//   为 OpMissScanUpdate (同线程寄存器直通, 栅栏删除, deep-dive §9.27) → 27→25;
//   同日 free 两 Op (OpFreeRelease+OpFreePush) 合一为 OpFreePersist → 25→24;
//   [v2.6 2026-10-23 cold 方案] 增 StepF 一槽 (freshScan + allFresh 首步装载
//   快路径, §9.28) → 24→25; [v2.7 2026-10-23] Step4 两槽合一 (OpAllocAppendFifo
//   = 原 AllocAppend + FifoAvail, §9.29) → 25→24;
//   [v2.9 2026-10-31 两 kernel 拆分] A 侧口径沿用 v2.8 重排: Step0×5/StepF 无戳化
//   (Step0 在 v2.6+ 口径下恒空转、StepF 的 cold 观测移交 profile_kernel 的 P50),
//   Step2 后半/Step3/4/5 随 kernel-2 拆分退役 (环二 TU **零打点**) → A 侧实写
//   **3 戳**: slot 0 = ProcessA 进入 (PerfEntry 写, Init/kernel 进出开销在其外),
//   slot 1 = Step1 (OpHitMiss + 尾 SyncGrid 合一槽), slot 2 = Step2' 掩码发射线
//   (= **A 末**, 其后 k1 只剩出口 handoff 写); slot 3..23 = 保留列 (kernel-2
//   零打点恒哨兵; 若未来 kernel-2 共享本 24 槽区, 其戳基址接续 A 末 = slot 3,
//   名表与 reader 届时同步重排).
//   ⚠ [v2.9] cold 快路径 (allFresh) 只写 **1 槽** (entry) —— StepF 无戳化后
//   FreshDispatch 装载路径的 A 侧唯一戳, k1 内部区间不可测 (观测移交 profile
//   P50); 写入槽数 shape 依赖 (非 spec 正常路径 3 戳 / 快路径 1 戳), reader
//   (echo_perf_step.py) 按连续前缀长度识别路径.
//   ⚠ spec 构建下 8 个 spec 戳按现行约定 (v2 起) 插在 StepF 之后 ——
//   顺序计数器语义下实际落在 slot 1..8, Step1→9 / MaskEmit→10 (前缀 11);
//   非 spec 构建 (本基准 spec_enabled=False) 该 8 槽恒为哨兵, reader 检测到
//   spec 构建直接报错.
//   步耗时 = t[slot+1] - t[slot] (host 侧 uint32 回绕差分; 单次 invocation 跨度
//   ~160K cyc @1.585GHz ≪ 2^31, 回绕安全), 步间间隙自然归属到下一步.
//   步名对照见 echo_perf_step.py 的 ECHO_PERF_STEP_NAMES.
constexpr uint32_t ECHO_PERF_NUM_STEPS = 24;

// [CLS-SUB 2026-10-21] ClassifyEvict 内视图子槽打点 (旋钮 ECHO_PERF_CLS_SUB, 需配
//   ECHO_PERF_STEP=ON, build.sh: ECHO_PERF_STEP=ON ECHO_PERF_CLS_SUB=ON, 产物
//   build_v2dbg/): 16 个 t0 clock() 绝对戳 (低 32 位, 语义同主区), 落在主打点区
//   **之后的独立追加区** clsSub[blockIdx.x * 本值 + slot] —— 主 24 槽系统
//   (槽数/名表/PerfEnd) 零改动。
//   [v2.9.4 2026-11-02 段表同步 (kernel.h OpClassifyMaskEmit 的 7 戳实况; ② 刀
//   ballot-native 相位重解)]:
//   槽 0..6 = Op 内部 **7 戳** (执行序; [v2.8 354 裁戳] 原 10 戳在 MaskEmit 帧上
//   触发 354 第七例 → 裁成 7 戳连续序, 清零/B0/spec 并入 [1→2] 段):
//     0 op-entry / 1 lru staging 后 / 2 hit 标记后 (段含 flagsUb 现清 + B0 +
//     spec 标记 + hit 标记; B1 在下一段内) / 3 E1 计数扫后 (段含 B1 + 谓词
//     打包 + warp 归约尾巴 + rbScan 逐 warp 写) / 4 B2'+基座后 (段含 B2' 栅栏
//     + baseC/grand 折算) / 5 E2 发射扫后 (ballot + firstKSetBits + 三路写;
//     [v2.9.3] 原 w 拷贝零宽段语义更新) / 6 op-end (段含 counts/rbBase 写 +
//     B3)。
//   相邻戳差 = 6 段: staging / clear+B0+spec+hit / B1+E1-count / B2'+base /
//   E2-emit / counts+B3。occ==0 快路径行只写 0 与 6 两戳 (1..5 留哨兵,
//   reader 按哨兵识别); **[v2.9] cold 快路径 (FreshDispatch) 整条掩码发射线
//   不跑 ⟹ 本区全哨兵 (合法), reader (debug_cls_sub.py) 按主区形态跳过该场景**。
//   槽 7..9 = 保留未用 (10 戳时代的容量遗产, 两形态恒哨兵, region 容量仍 16)。
//   槽 10..15 = wrapper 6 戳 (2026-10-21 增): 分解主槽[Step2]与子槽跨度的
//   per-block 恒定差 (v2.7 轮上板定案 ~12.8K 真实成本, 两交叉验证已排除子戳
//   自身开销与通用 noinline 调用戳税)。全部在 OpClassifyMaskEmit 调用**外侧**
//   (正常路径行恒写; occ==0 Op 内快路径行的早退 return 在 sub6 之后同样有效):
//   10 W0 = ProcessA 的 needFree 读后 / ClassifyMaskEmitAllRows() 调用前;
//   11 W1 = ClassifyMaskEmitAllRows 入口 (tiling_ 成员读前);
//   12 W2 = 行循环内 fs 读后 / avail 读前;
//   13 W3 = avail 读后 / Op 调用前;
//   14 W4 = Op 调用返回后 (行循环内);
//   15 W5 = ClassifyMaskEmitAllRows 函数尾 (行循环后)。
//   **执行序 = t7(主区槽1) → W0(10) → W1(11) → W2(12) → W3(13) → sub0..sub6
//   (槽 0..6) → W4(14) → W5(15) → t8(主区槽2) —— 槽位序 ≠ 执行序** (wrapper 戳
//   在数组尾部, 执行上夹在 sub0/sub6 两侧), reader 按显式索引差分; 该链构成
//   望远镜恒等式 逐块 Σ(wrapper 8 段) + 子槽跨度 == 主槽差分 (对账用)。
//   host 侧 reader = debug_cls_sub.py, 从本文件解析此常量 (与 echo_perf_step.py
//   解析 ECHO_PERF_NUM_STEPS 同一防漂移机制); 仅旋钮构建分配 (kernel Init 在
//   主区后追加 bn*本值, EchoWorkspaceElements 不感知 —— compare.py 的 workspace
//   上界余量覆盖, 见 Init 注释)。
//   ⚠ 旋钮本身已挂起 (354 第七例, §9.30 二轮) —— 本段表随形态演进做保真同步
//   ([v2.9.4] ② 刀轮已同步; 主会话审查环职责), 重启时按 7 戳序核对。
constexpr uint32_t ECHO_PERF_CLS_SUB_N = 16;

// [v2 debug] ECHO_V2_DEBUG_CUTOFF=N: ProcessA 在第 N 阶段后提前 return (0=关闭)。
//   仅用于二分定位设备侧 trap: 截断后状态不完整, golden 必挂 (Assertion) ——
//   "trap(RuntimeError 507035)" vs "Assertion/比对失败" 就是二分信号。
//   阶段 ([v2.9 环一阶梯收窄] A 侧 1..5, kernel-2 侧阶梯 = 环二 TU 自定——本
//   阶梯只作用于 kernel-1 的 ProcessA; 6..8 是 v2.7 旧位已无对应检查点,
//   build.sh 已同步收窄校验拒绝):
//   1=prologue 后 (v2.2 起 prologue 仅剩 spec OpFillZero, 非 spec 构建该段为空)
//   2=Step0 3=StepF 后 ([v2.6] cold 快路径止于此——快/正常两处检查点同位)
//   4=Step1 5=掩码发射后 (= **A 末**, 数据完备点 —— kernel-2 照常 launch:
//   壳的 counts 钳位 + 冷门控非 0 早退兜住毒化; 截断 A(<5) 时 handoff 未写
//   (毒化) → kernel-2 冷门控整体早退, golden 挂 = 截断的正确二分信号而非
//   对侧越界写崩设备)。
#ifdef ECHO_V2_DEBUG_CUTOFF
constexpr uint32_t ECHO_V2_DEBUG_CUTOFF_V = ECHO_V2_DEBUG_CUTOFF;
#else
constexpr uint32_t ECHO_V2_DEBUG_CUTOFF_V = 0;
#endif
struct EchoLruTiling {
    // ---- 排布 ----
    uint32_t blockNum;        // ≤ AIV 物理核数 (grid_group::sync 硬约束, 否则卡死)
    uint32_t rowsPerCore;     // 按行子步: 每 core 处理的 row 数 ([v3.0] row = request, 行段按 request 域分块)
    uint32_t tailRows;        // 按行子步: 最后一个 core 的 row 数
    // [v3.0 环一 2026-11-02] R 语义拆分 (规格 docs/echo_mtp_form_spec.md §3/§5):
    //   旧 "本步活跃 row 数 R" 拆两域 —— numRequests = kernel 行域 (request 数:
    //   htd/dth/lru/free/avail/fifo/numMisses/masks/counts 状态面与 rowsPerCore/
    //   tailRows 行段分块的行基; 旧 R 的行域语义归此), numTokens = 张量域
    //   (token 行数 = requests × specPositions: pos/curSlots/miss 三件 GM 张量
    //   与 workspace flat 查询 scratch 段 (freeIdx/rawSlots/wsMissRank) 的行基)。
    //   host 派生规则 (plugin Check, 形状即契约载体 —— op schema 零变化):
    //   numTokens = pos.size(0), numRequests = htd.size(0), specPositions =
    //   numTokens / numRequests (整除断言)。P=1 时两域同值 = mtp=0 退化恒等
    //   (G0 雷区 A/B 门的数值保障)。
    uint32_t numRequests;     // [v3.0] kernel 行域: request 数 (= htd 行数; 旧 R 的行域语义归此)
    uint32_t numTokens;       // [v3.0] 张量域: token 行数 = numRequests × specPositions (= pos 行数)

    // ---- 形状参数 ----
    uint32_t topkBufferB;     // B
    uint32_t freeStackSize;   // B + min(topkDim,B) (free 栈余量 ≥ 最大 release 量 numMisses≤effTopk≤B)
    uint32_t maxModelLenP1;   // max_model_len + 1
    uint32_t topkDim;
    uint32_t effTopk;         // = min(topkDim, B) (kEff 的正确语义: 防 buffer 超订, 非硬编码 16)
    uint32_t specPositions;   // [v3.0] P = mtp+1: 每 request 的位置数 —— 查询流 = P×topk 展平
                              //   (flat j ∈ [0,P·topkDim), pos/curSlots 行距 P·topkDim; per-position
                              //   effTopk 前缀判别 = OpHitMiss/MaskEmit 的 (pPos,jj) 增量计数器)。
                              //   host 派生 = numTokens/numRequests; P=1 = mtp=0 退化 (现行全部
                              //   基准形态; init 侧无 pos 张量, 恒置 1 —— 两构造点都显式赋值)。
    uint32_t blockSize;
    uint32_t blockTableCols;
    uint32_t kDim;
    uint32_t vDim;
    uint32_t kvHeadNum;
    uint32_t specEnabled;     // 1=投机解码 (存在 spl<maxModelLenP1 的行, 跑 Step0.5 驱逐后缀);
                              // 0=非 spec (前缀全长 spl==maxModelLenP1, Step0.5 整段跳过).
                              // host/torch 侧按 min(spl)<maxModelLenP1 判定. 默认 0 (非 spec).
    uint32_t argtopkDebugRow; // [诊断3] 需 dump pass0 归并后直方图的行号; 0xFFFFFFFF=关闭.
    uint32_t argtopkGroupThreads;
};

}  // namespace ascend_kernel

#endif  // ECHO_LRU_TILING_H
