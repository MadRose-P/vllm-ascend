// [v3.1 sortjoin 2026-11-12→13] echo_v2_sort_tu —— k0（排序预 kernel）的
//   **独立编译单元（正式形态）**。背景: 本 TU 诞生于 k0 执行层异常（每轮
//   ~2/32 随机块 GM 写地址散落、值对、无报错）的独立 TU 二分试验; 十轮诊断
//   链（65d4ab1→f8fcfc8: 标记图/骨架二分/符号更名/dynUB 门槛/死代码禁编译/
//   独立 TU/单发切断/净构建自证）排除全部代码变量后, 根因定案 = 坑手册 #17
//   （main 3492328, 分支合流时入列; 规则一句话 = **向量壳层的所有标量 GM 写
//   必须走 VF 帧（asc_vf_call）或 MTE/DataCopy, 壳层禁止裸 __gm__ 标量写**）。
//   根因: 向量壳层（__global__ __aicore__ + SIMD flags 编译）直接裸 __gm__
//   标量写的地址生成代码在本机/工具链组合上**确定性损坏**（值寄存器正常、
//   写地址随机散落或消失、无设备错误）——定案实验 = 同型写搬进 __simt_vf__
//   LAUNCH_BOUND(512) 帧（asc_vf_call 发射）后全 32 行逐位精确落位, 壳层
//   同型写仍散落, 唯一变量 = 上下文。本 TU 对该规则的落法: sortedOcc 写 =
//   writeSortedOccFrame（VF 帧, 见下）; sortedTok/sortedSlot = 相位 C 的
//   DataCopyPad（MTE, 实证好通道）。档案链 = 坑手册 #17 + deep-dive §9.31 +
//   v31-sortjoin 诊断链 65d4ab1→f8fcfc8。
//
//   分层墙纪律（坑手册 §12）: 壳层不能直接调 __simt_callee__, 须经
//   asc_vf_call 发射 __simt_vf__ 帧 —— writeSortedOccFrame 即本 TU 内该
//   形态的唯一实例（发射点 = 行分区之后、管线循环之前, 见 kernel 体内）。
//
//   符号名 = echo_v2_sort_v2_kernel（诊断期更名**定版不回滚**: profile 侧
//   KERNEL_NAMES（profile_kernel.py "echo_k0"）与 eecb539 三元聚合已按此名
//   配套, 回滚 = profile 侧多改一处零收益）。
//
//   include 面: kernel_operator.h (向量 API + KERNEL_TASK_TYPE_DEFAULT/
//   InitSocState/GetBlockIdx) + echo_lru_tiling.h (纯 C++ POD, 双编译安全)
//   + echo_v2_sort_tu_launch.h (本 TU 的 launch 声明) + simt_api/asc_simt.h
//   (asc_vf_call/dim3/threadIdx —— VF 帧发射原语面)。诊断期曾随迁
//   simt_api/device_sync_functions.h, 已删: 本 TU 零消费者（asc_syncthreads/
//   asc_threadfence 族不用）, 且 asc_simt.h 经 device_functions.h 传递包含
//   它 —— 删除零符号可见性变化。管线向量 API (TPipe/Sort/MrgSort/Extract/
//   ArithProgression) 全在 kernel_operator.h (P8 探针同源)。

#include <cstdint>

#include "kernel_operator.h"
#include "echo_v2_sort_tu_launch.h"
#include "simt_api/asc_simt.h"          // asc_vf_call/dim3/threadIdx (VF 帧发射原语)
#include "echo_lru_tiling.h"   // 纯 C++ POD 结构 (双编译安全, 母本同款)

// 部分直调工具链不带任务类型注册宏 (同 sparse_kv_plan_kernel.cpp /
// echo_v2_kernel2.cpp 的兜底)。
#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(type)
#endif

namespace {

constexpr int32_t ECHO_V2_I32_MAX = 2147483647;   // kernel.h/echo_v2_kernel2.cpp I32_MAX 的本 TU 副本 (跨 TU 不引; 命名与死代码引用一致 —— 管线恢复时零改名)

}

// ===========================================================================
// [v3.1 sortjoin k0 2026-11-12] echo_v2_sort_kernel —— decode 三连发的第一发
//   (k0 → k1 → k2, plugin 同一 stream 顺序三调)。目的 = 为 k1' (chunk-merge
//   归并连接版 OpHitMiss) 提供 "按 token 升序的 (token, slot) 驻留对" 派生
//   视图: dth 仍是唯一真状态 (persistent), sortedTok/sortedSlot/sortedOcc 是
//   **每步派生的 workspace scratch** (无跨 invocation 读者) ⟹ reference/golden
//   零改动 = 本环设计基线 (β-1 契约表 A1-A5/C1-C5 的直系延续, v31-beta 分支
//   ecc94fe 提取表可对照)。方向母体 = v31_sprint_spec §7 轮 B 判读后的
//   查询驱动方向 (β-1 驻留驱动已判负: 32KB 查询搜索数组驻不进 B 机 L1)。
//
// 形态 = 混合 TU 纯向量壳 (P8 排序管线模板 probe_p8_sort_mrgsort; 排序 API
//   全 __global__ 壳域, 坑手册 §12; k2 壳模板同族。**唯一 VF 帧 =
//   writeSortedOccFrame** —— 坑 #17 真修, 见文件头):
//   per block 认领 rowsPerCore 连续行段 (k2 壳同款分区), 每行:
//     相位 A: 逐 tile (TILE=2048) 读 dth 行数据 [base, base+B) (slots 1..B
//             —— 槽 0 永不分配: free 栈初值域 {B..1}, β-1 契约表 C2) →
//             Cast i32→f32 → Sort (value=token, index=slot) 每 tile 全排序;
//     相位 B: 两路 MrgSort (tiles==2, validBit=0b0011; B≤2048 时 tiles==1
//             直通免归并);
//     相位 C: 逐 chunk Extract + Cast 回 i32 + CopyOut 到 sortedTok/sortedSlot
//             (整 chunk 写出 iff chunkEnd > B−occ —— 头部空槽 chunk 零写, 消费
//             者k1' 的搜索域是驻留尾区 [B−occ, B) 的反向视图)。
//   **[轮 C 修正 2026-11-12] 排序家族输出 = 降序**（proposal top-k 语义: 三源
//   证据 = api-mrgsort.md:110 官方例原句「输出：降序排列」+ CANN 自家 TopK
//   (topk_v220_impl.h) 取归并头部当 k 个最大值 + 轮 C warm_75 失效链算术闭合
//   ——初版误按升序假设 ⟹ 空槽头部被 k1' 当驻留前缀读, 全查询 miss ⟹ 2048
//   全量再准入, htd 槽级 mismatch/行 2048 处, 详 §9.31）。降序下的布局:
//   空槽 (f32 2^31, 恒大于一切真实 token <2^18) 沉数组**头部** [0, B−occ),
//   驻留按 token **降序**占**尾部** [B−occ, B)。空槽 Cast 回 i32 的超界行为
//   (饱和/回绕) 不进任何读者路径: k1' 以 sortedOcc (k0 写入的驻留数快照)
//   定尾区, 头部 [0, B−occ) 永不被读 —— 任务书 "I32_MAX→16777215 映射技巧"
//   的等价实现 (映射需要未验证的向量标量 min API; occ 门控零新 API 且语义
//   更强)。k1' 侧以反向视图 A[p] = sortedTok[B−1−p] 恢复 token 升序 = 两指针
//   归并的单调性正确域 (判别算式与升序形态逐字同式, 仅索引映射)。
//
// [dth 读 —— 整段直读（[轮 D 修复 2026-11-13], 原旋转形三件套已退役）]:
//   dth 行距 = B+1 (4097) —— 行数据首词 base = row·(B+1)+1 仅 4B 对齐。
//   旧设计 = "32B 对齐读 + 行首 k≤7 词标量旋转补丁 + idx 同旋转"（不赌
//   DataCopyPad GM 源非对齐）。轮 D 判读链实锤其致命伤: 旋转补丁与 idx 回绕
//   的 SetValue = **S 管道标量写**（__inout_pipe__(S), kernel_tensor.h:181），
//   而 VbitsortCal/Cast = V 管道读 —— **S→V 之间无跨管道事件同步**, k 词写
//   在与 V 读的竞态窗口内"部分生效"（B=2048 单 tile 对照轮: 缺失数完美 = k、
//   残留 pad 哨兵配 idxU 主段原值; k=0 行全对 = 无 SetValue 即无坑; MrgSort
//   2 路 0b0011 同时判无罪）。修法 = 整段直读: DataCopyPad 的 **GM 端非对齐
//   起点 = 文档支持域**（api-datacopy.md:24「非对齐或不确定对齐 → DataCopyPad
//   自动处理」; :106 blockLen 非对齐填充行为; 唯一硬约束 = UB 端起始 32B
//   对齐 —— 队列 tensor 基址恒满足）。值序 = 槽序 ⟹ 旋转补丁/idx 回绕/每行
//   idx 重建全部退役, 本 TU 的 SetValue 批次消失 = 根因消除; idx 序列与行
//   无关 (ArithProgression(1,1,·) 移出行循环一次生成, V 管道向量写与 V 读
//   同管道序天然安全)。判读链 = debug_sort_dump.py [6]/[7] + 单 tile 对照轮。
//
// [occ 快照 (sortedOcc 段) 的三个职责]:
//   ① k1' 驻留尾区定位 (B−occ = 尾区起点; 头部空槽区免读, 见上);
//   ② **reset 时序缝合**: k0 先于 k1 的 Step0 (in-kernel reset) 跑 —— reset
//      行 (resetMask≠0) 的 dth 将被清成 I32_MAX, 但 k0 读到的是 reset 前的
//      驻留 ⟹ reset 行强制 occ=0 (k1' 域空 = 全 miss = 旧机制 reset 后
//      htd 全空 → 全 miss 的逐位语义); avail 读取点是本 invocation 初值
//      (k2 AllocAppend 尾才更新) ⟹ occ = B − avail 恰为 k0 读时点的一致快照;
//   ③ spec 时序缝合: Step0.5 (在 k1 内、Step1 前) 会把 spec 槽 (tok ≥ spl)
//      从 dth/htd 清掉并推回 free 栈 (avail += pushCount) —— k0 的快照含
//      spec 驻留 ⟹ k1' 侧以查询级过滤 tokSafe ≥ splRow → miss 复刻
//      "htd 被清 → miss" 的旧语义 (OpInvalidateSpecSuffix 判据的同式);
//      sortedOcc 保留 k0 时点值 (含 spec 驻留数) 才能让合法大 token 驻留
//      不被误裁 —— 两者配合 = sortedBuffer 视图 ≡ Step0.5 之后的 htd 视图。
//
// [P8 FAIL 教训直接吸收 (阶段 0 诊断, 2026-11-12)]:
//   B 机 P9 表 P8 FAIL (sort 32req 20.23 μs / wall 37.84) = **golden 失败**
//   (probe_runner 无 P8 净门 —— FAIL 列 = full_ok = 值序∧置换∧配对∧diag;
//   时序数 (kernel < wall, 量级与 P8 预期相符) 说明管线跑完, 损坏在输出侧)。
//   静态根因判定 = P8 的 valOutQ/flatOutQ **VECOUT num=1 单缓冲**: phase C
//   逐 chunk Alloc→V 写→EnQue→DeQue→CopyOut(MTE3)→FreeTensor→下一 chunk
//   同 buffer Alloc→V 写 = "MTE3 在途读 vs 下一轮写" 的 WAW 竞争 —— P2 探针
//   实测同型 (probe_kernel.cpp :232-242 原文), 修法 = num=2 双缓冲 (k2 的
//   fullQ 正是此形态)。**本核两条 VECOUT 队列一律 num=2**; 次级嫌疑 (若
//   num=2 仍挂) = P8 缺失的 V→V 收口 (Sort→MrgSort 间) —— 本核在 MrgSort
//   后保留 PipeBarrier<PIPE_V> (P8 已有), Cast→Sort 间沿官方例不加。
// ===========================================================================
namespace {

// [k0] 排序 tile 宽 (元素): Sort/Extract 的 repeatTime = TILE/32 ≤ 255 约束内
//   (64 reps, P8 同源); B ≤ 4096 ⟹ tiles ∈ {1, 2}。
constexpr uint32_t ECHO_V2_SORT_TILE = 2048u;

// [k0] scratch (f32 词) 布局的段容量推导 —— 单一源义务: 本函数 ≡ 壳体内
//   InitBuffer 的 sortBuf 字节数 (TPipe 预算与 <<<>>> 第二实参必须同值,
//   echo_v2_ub_bytes 同款纪律)。布局 (相对 sortBuf 首, f32 词):
//   [0, tiles·TILE·2)           runs —— 每 tile 的有序 proposal (2 词/元素);
//   [valOff, +TILE)             valF32 —— Cast 目的 (相位 A 逐 tile 复用);
//   [tmpOff, +3·TILE)           tmp —— Sort tmp (impl 精确 2n + 50% 裕量, P8 账);
//   merged = valOff 起 (相位 B dst —— 覆盖 valF32+tmp, 彼时已死; 容量
//               B·2 ≤ 4·TILE = TILE+3·TILE 恰好容纳 B=4096);
//   extVal = tiles>1 ? runs 首段 : valF32 段 (相位 C dstValue —— tiles>1 时
//               runs 在 MrgSort 后死; tiles==1 时 valF32 在 Sort 后死, 且须
//               避开 Extract 源 run0)。idx 独立 TBuf (int 域, 不入本布局)。
// 生产口径 (B=4096, tiles=2): 本体 16384 词 (runs 8192 + valF32 2048 + tmp 6144)
//   = 64 KiB; 另 idx TBuf 4096 词 16 KiB + 三队列 40 KiB ⟹ TPipe 总 120 KiB
//   (echo_v2_sort_ub_bytes 单一源)。
inline uint32_t echo_v2_sort_scratch_words(uint32_t tiles) {
    return tiles * ECHO_V2_SORT_TILE * 2u    // runs
           + ECHO_V2_SORT_TILE               // valF32
           + 3u * ECHO_V2_SORT_TILE;         // tmp
}

}  // namespace

// ---- sortedOcc 写的 VF 帧（坑 #17 真修的正式通道）----
//   为什么必须是 VF 帧: 坑手册 #17（main 3492328, 分支合流时入列; 规则一句
//   话 = **向量壳层的所有标量 GM 写必须走 VF 帧（asc_vf_call）或 MTE/
//   DataCopy, 壳层禁止裸 __gm__ 标量写**）。根因: 向量壳（__global__
//   __aicore__ + SIMD flags 编译）层直接裸 __gm__ 标量写的地址生成代码在
//   本机/工具链组合上确定性损坏——值寄存器正常、写地址随机散落或消失、
//   无设备错误; 定案实验 = 同型写搬进本帧形态（__simt_vf__ LAUNCH_BOUND(512)
//   + asc_vf_call 发射）后全 32 行逐位精确落位, 壳层同型写仍散落, 唯一
//   变量 = 上下文（档案链 = 坑手册 #17 + deep-dive §9.31 + v31-sortjoin
//   诊断链 65d4ab1→f8fcfc8）。诊断期 skeletonWritesVfFrame 判别帧（带
//   marker 写）→ 本正式帧 = 删 marker, 帧体形态**原样保持**（__simt_vf__
//   LAUNCH_BOUND(512) + 帧内 threadIdx.x 分工行 + t >= rowCount 早退 ——
//   这正是定案实验实证精确落位的形态, 不加戏）。分层墙（坑手册 §12）:
//   壳经 asc_vf_call 发射本帧, 不直接调 callee。
//   ⚠ 同式纪律（必读）: 帧内 occ 公式与壳行循环的本地 occ 公式**逐字
//   同式**（reset ? 0 : B − avail, 钳 [0,B]; 钳位行的 cast 拼写差异纯因
//   形参类型 int32_t vs 壳侧 uint32_t, 语义同式）。本 kernel 内 occ 有
//   两份计算: 本帧（写 GM 的正式源）+ 行循环本地量（相位 C CopyOut 钳位
//   chunkEnd > B−occ 消费）——公式漂移 = GM 快照与钳位静默语义分叉,
//   只有设备 golden 能抓到; **两处必须同改**。
__simt_vf__ __aicore__ LAUNCH_BOUND(512u) inline void writeSortedOccFrame(
    __gm__ int32_t* sortedOccGm,
    __gm__ const uint8_t* resetMaskGm, __gm__ const int32_t* availScalar,
    uint32_t startRow, uint32_t rowCount, int32_t B) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    if (t >= rowCount) return;
    const uint32_t row = startRow + t;
    int32_t occ = (resetMaskGm[row] != 0u) ? 0
        : (static_cast<int32_t>(B) - availScalar[row]);
    if (occ < 0) occ = 0;
    if (occ > B) occ = B;
    sortedOccGm[row] = occ;
}

extern "C" __global__ __aicore__ void echo_v2_sort_v2_kernel(
    GM_ADDR dth, GM_ADDR resetMask, GM_ADDR avail, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    const uint32_t blockId = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
    const __gm__ ascend_kernel::EchoLruTiling* tilingGm =
        reinterpret_cast<const __gm__ ascend_kernel::EchoLruTiling*>(tiling);
    const uint32_t R = tilingGm->numRequests;
    const uint32_t numTokens = tilingGm->numTokens;
    const uint32_t B = tilingGm->topkBufferB;
    const uint32_t topkDim = tilingGm->topkDim;
    const uint32_t rowsPerCore = tilingGm->rowsPerCore;
    const uint32_t tailRows = tilingGm->tailRows;

    // ---- workspace 段推进 (kernel.h Init 的镜像 —— 第五副本: k0 只需要推进到
    //      sortedTok/sortedSlot/sortedOcc 三段, 段序/系数/对齐与 Init 逐字一致;
    //      三镜像同步义务见 kernel.h Init 注释, 本处新增段的登记副本) ----
    __gm__ int32_t* ws = reinterpret_cast<__gm__ int32_t*>(workspace);
    uint32_t o = 0;
    o += R * (B + 1u);                     // wsCumsum (推进照做, 本 kernel 不用)
    o += R;                                // pushCount
    o += R;                                // numHits
    o += R;                                // numMisses
    o += numTokens * topkDim;              // freeIdx
    o += R;                                // freeSize
    o += numTokens * topkDim;              // rawSlots
    o += numTokens * topkDim;              // wsMissRank
    o = (o + 7u) & ~7u;                    // 32B 段基址对齐 (masks)
    o += R * (3u * ((B + 31u) / 32u));     // masks
    o += R * 8u;                           // counts
    o += blockNum * 2u;                    // handoff (k2 壳的段推进止于此, 本环零触碰)
    o = (o + 7u) & ~7u;                    // 32B (sortedTok 段; CopyOut dst 对齐 idiom)
    __gm__ int32_t* sortedTokGm = ws + o; o += R * B;
    __gm__ int32_t* sortedSlotGm = ws + o; o += R * B;
    __gm__ int32_t* sortedOccGm = ws + o;  // o += R (推进完不再消费)

    const __gm__ uint8_t* resetMaskGm = reinterpret_cast<const __gm__ uint8_t*>(resetMask);
    const __gm__ int32_t* availScalar = reinterpret_cast<const __gm__ int32_t*>(avail);

    // ---- 行分区 (k2 壳同款: rowsPerCore 连续分段 + rowEnd clamp 到 R) ----
    const uint32_t startRow = blockId * rowsPerCore;
    const uint32_t rowCount = (blockId == blockNum - 1u) ? tailRows : rowsPerCore;
    uint32_t rowEnd = startRow + rowCount;
    if (rowEnd > R) rowEnd = R;

    // ---- sortedOcc 写: 一次 asc_vf_call 发射 VF 帧（512 线程、帧内按
    //      threadIdx 分工行; 发射条件 = rowEnd > startRow —— clamp 后本块
    //      仍有行才发射, 空块零发射）。为什么走 VF 帧而不在行循环内联裸写:
    //      坑手册 #17（main 3492328, 分支合流时入列; 规则 = 壳层所有标量
    //      GM 写必须走 VF 帧/MTE, 禁止裸 __gm__ 标量写）——壳层裸写的地址
    //      生成在本机/工具链组合上确定性损坏（值对地址散落、无设备错误;
    //      定案实验 = 同型写搬进 __simt_vf__ LAUNCH_BOUND(512) 帧后全 32
    //      行逐位精确落位, 唯一变量 = 上下文; 档案链 = 坑手册 #17 +
    //      deep-dive §9.31）。发射先于管线循环: 帧写 sortedOcc 段（[R] 独立
    //      段, 与管线 MTE3 写的 sortedTok/sortedSlot 段不相交 ⟹ 无 WAW）;
    //      帧读 resetMask/avail 与壳行循环读同地址（双读无恙 —— #17 只禁
    //      壳层裸写, 读不受限）。----
    if (rowEnd > startRow) {
        asc_vf_call<writeSortedOccFrame>(
            dim3(512u),
            sortedOccGm,
            reinterpret_cast<__gm__ const uint8_t*>(resetMaskGm),
            reinterpret_cast<__gm__ const int32_t*>(availScalar),
            startRow, rowEnd - startRow, static_cast<int32_t>(B));
    }

    // ---- TPipe / TQue / TBuf (P8 几何 + num=2 修正; 预算单一源 =
    //      echo_v2_sort_ub_bytes) ----
    const uint32_t tiles = (B + ECHO_V2_SORT_TILE - 1u) / ECHO_V2_SORT_TILE;   // B≤4096 ⟹ {1,2}
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> tokQ;     // dth tile 值入 (载入即消费, k2 wQ 同款 num=1)
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> valOutQ;   // sortedTok 值出 (num=2, P8 FAIL 教训)
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> flatOutQ;  // sortedSlot 槽位出 (num=2, 同上)
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;      // 槽号序 (int 域独立 TBuf)
    AscendC::TBuf<AscendC::TPosition::VECCALC> sortBuf;     // runs/valF32/tmp/merged/extVal 相位复用
    pipe.InitBuffer(tokQ, 1, ECHO_V2_SORT_TILE * sizeof(int32_t));
    pipe.InitBuffer(valOutQ, 2, ECHO_V2_SORT_TILE * sizeof(int32_t));
    pipe.InitBuffer(flatOutQ, 2, ECHO_V2_SORT_TILE * sizeof(uint32_t));
    pipe.InitBuffer(idxBuf, tiles * ECHO_V2_SORT_TILE * sizeof(int32_t));
    // [轮 C 构建修复 1] scratch 公式内联展开（= echo_v2_sort_scratch_words(tiles)
    //   = T*(2*tiles+4)）。混合 TU 约束：plain inline 函数在 aicore 编译域被判
    //   __host__ 不可调（owner 服务器实测报错），__aicore__ 函数则 host 侧
    //   （launch 的 echo_v2_sort_ub_bytes 单一源）不可调 ⟹ host/device 双写
    //   是本 TU 的结构性约束。**同步义务**：改公式必须两处同改（此处 +
    //   echo_v2_sort_scratch_words/echo_v2_sort_ub_bytes），恒等式 T*(2*tiles+4)。
    pipe.InitBuffer(sortBuf, (2u * tiles + 4u) * ECHO_V2_SORT_TILE * sizeof(float));

    AscendC::GlobalTensor<int32_t> dthGmT;
    dthGmT.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dth));
    AscendC::GlobalTensor<int32_t> sortedTokGmT;
    sortedTokGmT.SetGlobalBuffer(sortedTokGm);
    AscendC::GlobalTensor<uint32_t> sortedSlotGmT;
    sortedSlotGmT.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(sortedSlotGm));

    AscendC::LocalTensor<uint32_t> idxU = idxBuf.Get<uint32_t>();
    AscendC::LocalTensor<float> sortF = sortBuf.Get<float>();
    const uint32_t valOff = tiles * ECHO_V2_SORT_TILE * 2u;
    const uint32_t tmpOff = valOff + ECHO_V2_SORT_TILE;
    const uint32_t mergedOff = valOff;                 // 相位 B dst (tiles==2)
    const uint32_t extValOff = (tiles > 1u) ? 0u : valOff;   // 相位 C dstValue (相位错峰复用)

    // ---- idx 槽号序 (行无关, 一次生成): [1, 1+tiles·TILE) —— 值位 i ↔ 槽 i+1
    //      (整段直读后值序 = 槽序, 无旋转无回绕; idxN = tiles·TILE 恒 2048 倍数
    //      ⟹ ArithProgression 的 count 恒 8 词对齐)。[轮 D 修复] 旧行级旋转序
    //      (k+1 起点主段 + SetValue 回绕) 随 S 管道坑退役 (见头注释) ——
    //      ArithProgression = V 管道向量写, 与 VbitsortCal 读同管道序天然安全。----
    AscendC::ArithProgression<int32_t>(
        idxU.ReinterpretCast<int32_t>(), 1, 1,
        static_cast<int32_t>(tiles * ECHO_V2_SORT_TILE));

    // ---- 壳行循环: 每行 = 读快照 → 相位 A/B/C ----
    for (uint32_t r = 0; r < rowCount; ++r) {
        const uint32_t row = startRow + r;
        if (row >= R) break;
        // ---- occ 快照 (B − avail = 驻留数, MaskEmit 同式不变量; reset 行强制 0
        //      —— 头注释职责 ②; 毒化防御钳 [0,B])。GM 写已搬 VF 帧
        //      (writeSortedOccFrame, 坑 #17 —— 壳层裸 __gm__ 写禁用); 此处
        //      occ = **本地量**, 相位 C 的 CopyOut 钳位 (chunkEnd > B−occ)
        //      消费。⚠ 同式纪律: 公式与帧内逐字同式, 两处必须同改
        //      (公式漂移 = GM 快照与钳位静默语义分叉, 见帧头注释) ----
        int32_t occ = (resetMaskGm[row] != 0u) ? 0 : (static_cast<int32_t>(B) - availScalar[row]);
        if (occ < 0) occ = 0;
        if (occ > static_cast<int32_t>(B)) occ = static_cast<int32_t>(B);
        if (occ == 0) continue;   // 空驻留 (cold / reset / fresh 行): 无产出义务 (k1' 域空自洽)

        const uint32_t base = row * (B + 1u) + 1u;   // dth 行数据首词 (slot 1)

        // ---- 相位 A: 逐 tile 整段直读 + Cast + Sort ----
        for (uint32_t t = 0u; t < tiles; ++t) {
            const uint32_t tileLen = (B - t * ECHO_V2_SORT_TILE < ECHO_V2_SORT_TILE)
                                         ? (B - t * ECHO_V2_SORT_TILE) : ECHO_V2_SORT_TILE;
            // [轮 D 修复] 整段直读: GM 源起点 = base + t·TILE (dth 行内非 32B
            //   对齐起点的直读 —— DataCopyPad GM 端非对齐 = 文档支持域
            //   api-datacopy.md:24/:106; UB 端 tokT 起始 = 队列 tensor 基址恒
            //   32B 对齐)。读段 [base+t·TILE, +tileLen) 数学上永不越行末
            //   (tiles = ceil(B/TILE) ⟹ t·TILE + tileLen ≤ B)。替代旧"对齐读 +
            //   旋转补丁"的根因论证见头注释 (S 管道 SetValue → V 读无跨管道序)。
            const uint32_t readLen = tileLen;   // B ≡ 0 (mod TILE) 域内恒 = TILE
            const uint32_t srcIdx = base + t * ECHO_V2_SORT_TILE;
            AscendC::LocalTensor<int32_t> tokT = tokQ.AllocTensor<int32_t>();
            AscendC::DataCopyExtParams cpT{1, static_cast<uint32_t>(readLen * sizeof(int32_t)), 0, 0, 0};
            // [轮 C 构建修复 2] 显式 cast 消非常量收窄（P8/P3 同型先例：probe_
            //   kernel.cpp:329 注记"owner 服务器构建实测报错"——ExtParams 花括号
            //   初始化对 uint8_t 形参的运行时表达式必须显式 cast）。**域约束**：
            //   DataCopyPadExtParams.rightPad = uint8_t（上限 255 元素）——本设计
            //   生产域 readLen = TILE ⟹ rightPad = 0 恒不触发；B 非 TILE 整倍数
            //   的一般形状 pad 可超 255 ⟹ **支持域 = B ≡ 0 (mod ECHO_V2_SORT_
            //   TILE)**（与 mtp=8×topk4096 同款登记，域外未定义——热路径零分支
            //   不加守卫）。
            AscendC::DataCopyPadExtParams<int32_t> padT{true, 0,
                static_cast<uint8_t>(ECHO_V2_SORT_TILE - readLen), ECHO_V2_I32_MAX};
            AscendC::DataCopyPad(tokT, dthGmT[srcIdx], cpT, padT);
            tokQ.EnQue(tokT);
            tokT = tokQ.DeQue<int32_t>();   // MTE2→V 事件 (Cast 消费前提)
            AscendC::LocalTensor<float> valT = sortF[valOff];
            AscendC::Cast(valT, tokT, AscendC::RoundMode::CAST_NONE,
                          static_cast<int32_t>(ECHO_V2_SORT_TILE));
            // Sort (value=token, index=slot) —— 降序输出: 空槽 f32=2^31 沉头部、
            //   驻留 token 降序占尾区 (头注释 [轮 C 修正]);
            //   dst = runs 区第 t 段; srcIndex = 槽号序切片 (8 词对齐偏移)。
            AscendC::LocalTensor<float> dstRunT = sortF[t * (ECHO_V2_SORT_TILE * 2u)];
            AscendC::LocalTensor<float> tmpT = sortF[tmpOff];
            AscendC::Sort<float, true>(dstRunT, valT, idxU[t * ECHO_V2_SORT_TILE], tmpT,
                                       static_cast<int32_t>(ECHO_V2_SORT_TILE / 32u));
            tokQ.FreeTensor(tokT);
        }

        // ---- 相位 B: 两路归并 (tiles==2) / 直通 (tiles==1) ----
        //   counts 恒 TILE (部分 tile 的 pad 哨兵随归并沉尾, CopyOut 钳 occ 免写);
        //   2 路 validBit=0b0011 = api-mrgsort.md 文档形态 (MrgSortSrcList 后两
        //   路重复 src0 —— 无效路占位)。
        if (tiles > 1u) {
            AscendC::MrgSortSrcList<float> sortList(sortF[0], sortF[ECHO_V2_SORT_TILE * 2u],
                                                    sortF[0], sortF[0]);
            const uint16_t elementCountList[4] = {
                static_cast<uint16_t>(ECHO_V2_SORT_TILE),
                static_cast<uint16_t>(ECHO_V2_SORT_TILE), 0, 0};
            uint32_t sortedNum[4] = {0u, 0u, 0u, 0u};   // isExhaustedSuspension=false: 不消费
            AscendC::MrgSort<float, false>(sortF[mergedOff], sortList, elementCountList,
                                           sortedNum, 0b0011, 1);
        }
        // 单 tile (B≤2048): run0 即终序, Extract 直读 (merged 基址 = 0)。
        const uint32_t mergedSrc = (tiles > 1u) ? mergedOff : 0u;
        AscendC::LocalTensor<float> mergedT = sortF[mergedSrc];
        AscendC::PipeBarrier<PIPE_V>();   // 归并/Sort (V) → Extract (V) 收口 (P8 纪律)

        // ---- 相位 C: 逐 chunk Extract + Cast 回 + CopyOut (驻留尾区规则) ----
        // [轮 C 修正] 降序布局: 驻留占尾区 [B−occ, B)、空槽沉头部。CopyOut 规则
        //   从初版 "[0,occ) 逐行钳位" 换为 **整 chunk 写出 iff chunkEnd > B−occ**
        //   (头部空槽 chunk 只可能是 c 升序的前缀 ⟹ 逐个跳过到驻留 chunk); 块长 =
        //   min(TILE, B−c·TILE) (B 非 TILE 整倍数的一般形状不出行尾; 生产 B=4096
        //   恒整 TILE ⟹ 块长恒 TILE)。写出的 chunk 内含头部垃圾 (2^31 Cast 回
        //   值) 无害 —— k1' 只读尾区; 尾 chunk 的 [B, tiles·TILE) pad 哨兵区不
        //   写 (越行, 且无读者)。UB 侧起点恒 offset 0 (32B 对齐前提保持)。
        // [轮 D 修复 2026-11-13] 此处曾为 break —— 跳过头部空槽 chunk 后连
        //   驻留 chunk 一起跳掉 (warm_75 occ=1536: chunk0 [0,2048) ⊂ 空槽区
        //   [0,2560) 触发 break, chunk1 [2048,4096) 含全部驻留尾区永不写出
        //   ⟹ 尾区保持毒化 ⟹ k1' 读 I32_MAX 域全 miss ⟹ 2048/行重准入 = 轮 D
        //   golden 65526 与 dump [3] 全 I32_MAX 的根因; cold occ=0 零写出无
        //   读者 ⟹ 恒全绿 = 该 bug 的场景选择性)。break→continue 一行修复,
        //   debug_sort_dump.py 801e4a2→533356e 判读链定案。
        for (uint32_t c = 0u; c < tiles; ++c) {
            const uint32_t chunkEnd = (c + 1u) * ECHO_V2_SORT_TILE;
            if (chunkEnd <= B - static_cast<uint32_t>(occ)) continue;   // chunk 全在头部空槽区: 零产出义务
            const uint32_t chunkBase = c * ECHO_V2_SORT_TILE;
            const uint32_t outLen = (B - chunkBase < ECHO_V2_SORT_TILE)
                                        ? (B - chunkBase) : ECHO_V2_SORT_TILE;
            AscendC::LocalTensor<float> extValT = sortF[extValOff];
            AscendC::LocalTensor<uint32_t> flatOutT = flatOutQ.AllocTensor<uint32_t>();
            AscendC::Extract<float>(extValT, flatOutT, mergedT[c * (ECHO_V2_SORT_TILE * 2u)],
                                    static_cast<int32_t>(ECHO_V2_SORT_TILE / 32u));
            AscendC::LocalTensor<int32_t> valOutT = valOutQ.AllocTensor<int32_t>();
            AscendC::Cast(valOutT, extValT, AscendC::RoundMode::CAST_RINT,
                          static_cast<int32_t>(ECHO_V2_SORT_TILE));
            AscendC::DataCopyExtParams cpV{1, static_cast<uint32_t>(outLen * sizeof(int32_t)), 0, 0, 0};
            valOutQ.EnQue(valOutT);
            valOutT = valOutQ.DeQue<int32_t>();   // V→MTE3 事件
            AscendC::DataCopyPad(sortedTokGmT[row * B + chunkBase], valOutT, cpV);
            flatOutQ.EnQue(flatOutT);
            flatOutT = flatOutQ.DeQue<uint32_t>();   // V→MTE3 事件
            AscendC::DataCopyPad(sortedSlotGmT[row * B + chunkBase], flatOutT, cpV);
            valOutQ.FreeTensor(valOutT);
            flatOutQ.FreeTensor(flatOutT);
        }
    }
}
// ---------------------------------------------------------------------------
// 以下为 host 侧直调支持 (bisheng 编译, 与 kernel 同一目标文件) —— 形态照
//   echo_v2_kernel2.cpp 尾部 (母本链: 三参 <<<grid, dynUB, stream>>>)。
// ---------------------------------------------------------------------------
#include "platform/platform_ascendc.h"

namespace {


// [v3.1 sortjoin k0] echo_v2_sort_kernel 的动态 UB 预算 (字节) —— 单一源义务:
//   本函数 ≡ 壳体内 4 次 pipe.InitBuffer 的 num×字节之和 (echo_v2_ub_bytes
//   同款纪律; 两处漂移 = 设备错误级静默陷阱)。生产口径实算 (B=4096, tiles=2):
//   tokQ (num=1): 2048×4 = 8192
//   valOutQ (num=2): 2×8192 = 16384
//   flatOutQ (num=2): 2×8192 = 16384
//   idxBuf: 2·2048×4 = 16384
//   sortBuf: (2·2048·2 + 2048 + 3·2048) = 16384 词 ×4 = 65536
//   合计 = 122880 B = 120 KiB < 192 KiB 上限 (probe_ub_size 实测同域)。
//   B ≤ 2048 时 tiles=1 (idx/sortBuf 减半) —— 上界公式按 tiles=2 计, 恒安全。
inline uint32_t echo_v2_sort_ub_bytes(uint32_t B) {
    const uint32_t tiles = 2u;   // 上界 (B≤4096 的最大 tiles; 真值运行时算, 预算取上界恒安全)
    return static_cast<uint32_t>(
        1u * ECHO_V2_SORT_TILE * sizeof(int32_t)
        + 2u * ECHO_V2_SORT_TILE * sizeof(int32_t)
        + 2u * ECHO_V2_SORT_TILE * sizeof(uint32_t)
        + tiles * ECHO_V2_SORT_TILE * sizeof(int32_t)
        + echo_v2_sort_scratch_words(tiles) * sizeof(float));
}

}  // namespace


// [v3.1 sortjoin k0] 三连发的第一发直调 (k2 launch 同款三参形态: grid 由
//   plugin 按 tiling 传 blockNum, dynUB = echo_v2_sort_ub_bytes(B) —— 单一源
//   公式 120 KiB, 与 kernel-1 同 stream —— 顺序保序的唯一依据 (plugin 内
//   k0→k1→k2 三调)。形参面: dth/resetMask/avail = 状态张量 (k0 的读集),
//   workspace/tiling = k1/k2 共享的同一批 (sortedTok/sortedSlot/sortedOcc
//   段定位 = kernel 内单一源); B 仅供 dynUB (值与 kernel 从 tiling 读到
//   恒等)。
//   符号名 = echo_v2_sort_v2_kernel: 诊断期更名定版, 不回滚 —— profile 侧
//   KERNEL_NAMES (profile_kernel.py "echo_k0") 与 eecb539 三元聚合已按
//   此名配套, 回滚 = profile 侧多改一处零收益。
void launch_echo_v2_sort(GM_ADDR dth, GM_ADDR resetMask, GM_ADDR avail,
                         GM_ADDR workspace, GM_ADDR tiling,
                         uint32_t B, uint32_t blockNum, void* stream) {
    echo_v2_sort_v2_kernel<<<blockNum, echo_v2_sort_ub_bytes(B), stream>>>(
        dth, resetMask, avail, workspace, tiling);
}
