// [v2.9 2026-10-31] kernel-2 = echo_v2_kernel2 —— decode 主算子两连发的第二发
//   (规格 docs/echo_v29_conversion_spec.md §2 的混合基座形态; 环二施工,
//   环一 = kernel-1 纯 SIMT 前半 已合入 091abc8)。
//   [v2.9.3 2026-11-02] 刀③ (lru 行距对齐化) 落本 TU 的三处: 壳 CopyIn 的
//   w 源 → lru 直读 (MTE 整窗, 对齐论证见壳体 lruGmT 注释) + VF 帧的 wGm
//   形参删除 (27→26) + OpClassifyScatter2/OpAllocAppend2 的 lru 行距改
//   ECHO_LRU_ROW_PITCH (散射尾区源改 lru 原址直通)。
//
// [v3.0 环三 2026-11-03] **§4-v2 去重机制重写 (原子首现选举 + compact 输出契约)**
//   (规格 docs/echo_mtp_form_spec.md §4-v2 + 末节"判定门与契约修订", owner 双拍板;
//   环一合入 76a7272 / 环二 v1 合入 9114ce9 —— v1 的位置串行两遍式实现与论证
//   存档于 git 9114ce9, 上板 G2 未过 (127.63 vs 主门 ≤110): k2 的 2P=8 道
//   grid 栅栏 (23.8 μs) + 两遍处理 (23.0 μs) 是全部缺口。本块整体替换 v1 链)。
//   **[v3.1 β-2 期 1 墓碑 2026-11-13]**: 本块下方 ①-⑥ 六步机制 (Elect' 原子
//   选举 / B1 / Admit' / B2 / Patch')、marker 三值域互斥论证 (值域三域互斥
//   块) 与 "栅栏几何 5 道/行" 账已随 MergeAdmit' 五件置换**整体退役** (机制与
//   依据见上方 [v3.1 β-2 期 1] 块; 完整实现与论证存档 = 本 commit 的父链)。
//   本块继续服役的部分: compact 输出契约 (A7) / P=1 路径与串行回退处置 /
//   OpFreePersist2·OpFreeUnusedDth2 消费界语义 / 值域守卫 idiom。
//   - **机制 (§4-v2 六步, 每请求一次, VF 帧内, 无位置环)**:
//     ① Pass A (OpMissDedupElect2, 原子选举, 无栅栏): flat 全域 [0, P·topkDim)
//       的 miss 项 (curSlots==I32_MAX, k1 已定型) 对 htd[tok] 执行
//       asc_atomic_min(marker), marker = flat + (B+2)。同 token 至多 P 个并发
//       RMW (低竞争 —— 与"同地址 1024 线程 ~9K cyc"的坑场景不同型; 同事最强版
//       sparse_kv_plan 全量同款实证: CAS 占桶 + atomic_min 首现,
//       sparse_kv_plan_apt.cpp:218)。hit/padding 项零触碰 (miss 判据守卫)。
//     ② B1 (块级 SyncGridEntire2): 原子写 → 确认读的跨线程 GM 可见性 (坑手册
//       纪律; 同事 kernel 零 dcci 跑通是他们的 UB 原子场景, 我们 htd 在 GM,
//       保守按坑手册带 dcci)。
//     ③ Pass B (OpMissScanAdmit2 载入+扫描): 每 flat 条目读 htd[tok], 首现谓词
//       = 差值判别 d = hval − flat − (B+2) == 0 (bisheng §7.6.3 规避形态: 加载值
//       减派生量再比常量; d < 0 ⟹ hit槽位/更小marker 的重复, d > 0 ⟹ padding
//       读到别人 marker / I32_MAX 域 —— 谓词恒假, 详见 callee 注释)。谓词 →
//       PackedBlockScan2 (现行 12bit 打包机制的单值退化用法, 1 道内部栅栏)
//       → excl + grand → admissions = min(dedup, availEv) (溢出钳位政策不变,
//       reference ⑤ 同构)。
//     ④ 准入 (OpMissScanAdmit2 发射段): 首现 ∧ rank < admissions 并行发射 ——
//       S1 弹栈 (anchor = availEv − admissions, 扫描给出精确 dedup, 无需 v1.1
//       raw 上界技巧) + Emit 全语义 (htd[tok]=slot 覆写 marker、dth、
//       rawSlots[rank]、curSlots patch、**compact 输出写**)。rank ≥ admissions
//       的首现 = 溢出 (htd 留 marker, Pass C 洗)。**重复项零输出写** (compact +
//       去重的天然红利: 首现已写 compact, 重复项 curSlots 由 Pass C patch)。
//     ⑤ B2 (块级 SyncGridEntire2): 准入写 → Pass C patch 读。
//     ⑥ Pass C (OpMissPatch2): 每 miss 项 (curSlots==I32_MAX 守卫 —— 首现准入
//       项发射已写 curSlots, 天然免幂等重写) 读 htd[tok]: 值 ≤ B ⟹ 已准入槽位
//       → curSlots=值 (重复项 patch); 值 ∈ (B, I32_MAX) ⟹ marker (拒收首现或
//       其重复) → **顺手洗 htd[tok]=I32_MAX (同值幂等写, 终态干净)** —— golden
//       出现 (B, I32_MAX) 值 = 相位闭环破缺的诊断指纹 (v1 哨兵 −1 指纹的同位
//       替换)。hval == I32_MAX (Pass C 段内同 token 先洗后读可达) → 零动作
//       (curSlots 保持 k1 的 I32_MAX = 溢出标记)。
//   - **值域三域互斥论证 (marker 编码的正确性根基)**: htd 合法值域 = 槽位
//     [0,B] ∪ {I32_MAX}; 选举期第三域 marker ∈ [B+2, B+1+flatDim]
//     (flat ∈ [0, flatDim))。上界 B+1+flatDim: P·topkDim ≤ 9·2048 = 18432
//     (mtp=8) → 4096+1+18432 = 22529 << 2^31 ⟹ marker 与 I32_MAX 互斥;
//     B+1 空洞不使用 (防御槽位域与 marker 域的间隔)。miss 前提保证被选举地址
//     初值 = I32_MAX (读相判定 miss ⟹ htd 当时 I32_MAX; 本 kernel 写相先行者
//     FreePersist 的 htd[old_tok]=I32_MAX 且 old_tok ≠ 任何 miss token —— miss
//     token 读相时非驻留, old_tok 驻留中) ⟹ atomic_min 的最小者胜出 = flat 序
//     首现, 结果确定。
//   - **栅栏几何 (P 无关)**: B1 + Admit' 扫描内部 1 (纯 UB syncthreads,
//     warpTotals 单地址空间免 dcci) + B2 + 行末 SyncGrid' + [v3.1 刀 2']
//     Elect' 趟 ② 扫描内部 1 (纯 UB) = 5 道/行 (3 道 dcci_entire + 2 道
//     纯), **P 无关** —— vs v1 的 2P+1 道 (P=4 → 9 道, 实测 23.8 μs 的
//     8 道 dcci 全删)。**为什么块级够**: miss 链全部 per-request 状态
//     (htd/dth/curSlots/compact 的行域), 行段 rowsPerCore 分区下同 request 恰
//     一块处理 (帧行循环), 无跨块 RAW —— grid 同步从来就是过度设计 (v1 的
//     2P 道 = 位置间的行内序需求, 非跨块需求); 行末 SyncGrid' 职责清单核对后
//     **保级**: rawSlots 写 (发射线程各写 rank 槽) → AllocAppend' strided 读
//     的块内跨线程 GM RAW (坑手册 dcci 纪律域) + availOld 读 → t1 尾写 WAR 的
//     执行序收口 —— 两职责均为块内跨线程语义, dcci_entire 形态与 v2.9 行末
//     原样 (已上板验证路径不动, G0 稳定优先)。
//   - **P=1 路径 (G0 生命线)**: specPositions==1 走现行单遍路径 (OpMissScanUpdate2
//     P=1 专用化: 行内 topk 唯一性契约 ⟹ fresh 恒真、免原子免三 pass、帧面零
//     新栅栏) + 发射改写 compact 输出 (B 件, P=1 也要产 compact)。串行回退
//     OpMissScanSerial2 (P=1 域) 同步改 compact。双路并存 (门控 specPositions);
//     帧面"多路径并帧"风险登记 (v3.0 环二经验: VF 静态帧在 mtp=0 已含 P>1 代码
//     通过, 同类 envelope —— 本轮 P=1 侧删净 v1 的 P>1 分支, P=1 帧足迹只减
//     不增)。
//   - **compact 输出契约 (全 P 生效, 最强版对齐)**: miss 四件
//     (missHostPos/missAllocFlat/missMask) 退役, 换 missCount [requests] +
//     missTokens/missSlots [requests, flatDim] (固定宽度 + -1 尾填,
//     OpCompactTail2 全 P 共用; curSlots 位置视图保留不动)。compact 行基 =
//     row·flatDim 与 curSlots flat 行基同值 (curSlots 展平 [requests·P, topk]
//     的 request 段基 = row·flatDim) ⟹ 发射寻址零新偏移量。**记账语义**:
//     missCount = admissions; [0, admissions) = 准入 (token, slot) 对, 与
//     rawSlots/dedup rank 同序 (flat 序首现序 = reference i_admit 推进序);
//     溢出项不进 compact (无搬运任务, 在 curSlots=I32_MAX 上表达); 重复项零
//     输出写 (首现已记账)。-1 尾填每步全清 (compare.py audit 的 -777 输出
//     污染契约: 增量清会残留污染值挂 golden, 全清是硬要求; 写量账 =
//     (flatDim−admissions)×2 词/行, 诚实登记交 G3 实测)。
//   - **OpFreePersist2 消费界 fs→nv 与 OpFreeUnusedDth2 过淘汰 fixup**: v1 环二
//     的两件语义改动**原样保留** (对账点 b/c —— nv = counts[2] 实际淘汰数的
//     消费界、freed-unused 残段的 dth 补写)。P=1: nv==fs ⟹ 逐字恒等。**注意**:
//     v1 重复项的 Emit 幂等 dth 写 (OpFreePersist2 死写判别的 [v2.5-P3'] 依赖
//     面) 在 P>1 侧随重复项零发射消失 —— 被覆写集 = 准入项 aslot 集
//     (freed-unused 残段 [0, nv−admissions) 与 popped 段 [nv−admissions, nv)
//     的划分不变, OpFreeUnusedDth2 恰补残段) ⟹ 语义自洽不变。
//   - **串行回退处置**: OpMissScanSerial2 + OpAllocPop2 保留为 **P=1 域**
//     (topkDim>2048 的语义完备性路径); **P>1 × topkDim>4·VF_THREADS 出支持
//     域** (登记, golden 必挂 = 响亮失败): 生产 topk=2048 与 G1/G2 形状 (mtp=
//     0/1/3 全部 topk=2048) 均不触发。重启素材 = 本注释 + 规格 §4-v2。
//   - **354 帧账 (净变化)**: 删 = 位置环/预扫环的帧局部量 (pPos/cumBase/dedup
//     累计 + 预扫 callee OpMissDedupCount2 的 mSafe/hval×4 + 发射环 hval/
//     fresh/重复分支判别量 ×4 路径) + SyncGridEntire2 展开点 2P+1→3; 增 = 三
//     新 callee (Elect: j/tok/mSafe ~3; Admit: cnt/excl/grand/admissions/
//     anchor/run/rank/stackIndex/aslot/j/tok/hval/d ~13; Patch: j/tok/hval
//     ~3) —— 无新局部数组 (硬纪律); Admit 的 ~13 槽是最大项 (v3.1 刀 2'
//     后 ~15, 见下方 [v3.1] 块), 与 v1 发射环的
//     弹栈段 (~4) + 哨兵判定 (~8) 合计量级相当。上板若 354: 按链深模型表核帧,
//     首选刀 = Admit 拆相位 (v2.5.1 先例)。
//   - **[墓碑] v1 哨兵机制全删**: ECHO_V2_DEDUP_SENTIN (-1) 常量、OpMissDedupCount2
//     (预扫标记首现)、位置间轮间栅栏 ×2、发射环的哨兵/重复/拒收三分支 —— 完整
//     实现与论证存档 git 9114ce9 + 环二实施报告; 已排除路线 (规格 §4-v2 尾档案:
//     哨兵上提 k1 读相/幂等标记/min-写非原子/哈希去重/deferred-patch/k3 拆分)
//     勿走回头路。
//
// [v3.1 2026-11-04 §4-v2 补丁刀 1 + 刀 2' (纯 perf 零语义; 规格
//   echo_mtp_form_spec.md 末节 owner 双刀拍板; 实施报告 R1/R2 = 关键取舍)]:
//   - **刀 1a (B1/B2/行末 sync "grid→块级") = 零机制改动**: SyncGridEntire2
//     本体 (asc_syncthreads + t0 dcci_entire + asc_syncthreads) 自环三合入
//     起就是目标形态 —— "grid 级" 是名字误读, 证据链 (k1 同体注释 / grid.sync
//     trap 史 / asc_vf_call 块作用域) 见 SyncGridEntire2 头注释。规格的
//     ~−5 μs 预期不成立: 环三 G2 解剖的 "~14 μs 栅栏" = 3 道 dcci epoch 的
//     块级成本本体, 无处降级 (要省只有消栅栏本身 = 刀 1b 的早退面)。
//   - **刀 1b (零 miss 行早退)**: P>1 分支入口 nm==0 门 (nm = numMissesGm
//     [row], uniform 读) 跳整链, admissions = 0 与跑空链终态逐字恒等 (论证
//     见帧行三岔注释); CompactTail/FreeUnusedDth/行末/AllocAppend 恒跑;
//     nm 门 uniform ⟹ 块级栅栏全员同跳无发散。all-hit 场景 P>1 行整链省除。
//   - **刀 2' (Elect' 融合清单压实)**: Elect' 趟 ② 单值扫描 (谓词 = miss) +
//     趟 ③ 清单写 (wsMissRank 段复用, 与串行回退帧行三岔互斥; prefixIdx =
//     flat 序 miss 前缀); Admit'/Patch' 迭代域 8192 flat → nm 条清单 (三
//     pass 读量 3×8192 → 1×8192+2×nm, 趟 ③ 重读 curSlots 8192 L2 热)。
//     **语义不变性**: 清单序 = flat 序 ⟹ 扫描前缀/rank/dedup/写地址全恒等;
//     防御钳位 flat ∈ [0, flatDim) 两趟同谓词保秩一致。**栅栏账 +1 道纯
//     syncthreads/行 (Elect' 趟 ②)**: 规格 "其内部栅栏与 B1 合并" 的形态
//     需 excl/cnt 跨 callee 传递 (两值打包 = 支持域脆弱 / struct 返回 =
//     bisheng 未验形态) 或 Admit' 同线程段读 (同需两值) —— 均否决 (R2);
//     B1 的 dcci 三明治同时收口 原子→htd 读 与 清单写→清单读 两条 RAW
//     (清单写必须在 B1 前, 挪后则 Admit' 清单读要再等 B2)。
//   - P=1/串行 callee 零触碰 (G0 稳定); 帧行 nmS 三读并一 (读点前移,
//     OpFreePersist2 只读 numMisses 恒等值)。354 帧账: 净增 ~8 槽
//     (Elect' +3 / Admit' +2 / Patch' +2 / 帧 nmU +1), 无新局部数组;
//     帧参数预算 27 不变 (nm 帧内派生标量, wsMissRank 既有形参)。
//   - [§7.6.3 审计] 新增谓词全清单: flat<0 / flat≥flatDim (加载值关系,
//     常量与形参各一 —— 形参侧为关系谓词 = 文档安全形态) / q≥nm (循环界,
//     派生值 vs 形参关系) / nmRow<0 (加载值 vs 常量) —— 零 eq/ne vs 形参。
//   **[v3.1 β-2 期 1 墓碑 2026-11-13]**: 本块的 Elect'/Admit'/Patch' 清单
//   机制已随 MergeAdmit' 五件置换整体退役 (见上方 [v3.1 β-2 期 1] 块);
//   nm 三读并一/帧派生 idiom 随 MergeAdmit' 调用面延续。
//
// [v3.1 β-2 期 0 2026-11-13 (docs/v31_beta2_k2_spec.md §4 期 0; 纯前置 +
//   纯删除, 零机制改动)]:
//   a. **k2 契约提取表** = OpMissDedupElect2 (Pass A) 段前的 "[v3.1 β-2
//      期 0 前置]" 大注释块 —— β-1 方法论复用 (kernel.h OpHitMiss 契约表
//      的前置块形态, git ecc94fe) 的 k2 版: 壳段推进 / 帧 27 参 / 三岔
//      消费者 / 尾填契约 / 弹栈序逐字段提取 (A 输出面 / B 输入面 / C 等价
//      性不变量), 期 1 MergeAdmit' 五件置换 (Elect'/B1/Admit'/B2/Patch')
//      的命门前置。纯注释零代码, 0 风险。
//   b. **Scatter 尾段自拷贝退役** (OpClassifyScatter2 尾区 [rbBase,B) 的
//      读=写循环删除): [v2.9.3] w 源换 lru 直读后该段 = 同址自拷贝纯
//      no-op (lru 尾区终态从来由 "新尾 ⊆ 旧零尾" 数学冗余 + AllocAppend'
//      尾零门承担) ⟹ 删除 = 纯省冷读空转 (spec 估 ~1-2 μs/请求, 每行
//      B−rbBase 词 GM 读 + 同数 store 消失)。354 帧账净减 (tailSpan/q
//      两局部量 + 一个 strided 循环展开点消失, 零新增); 毒化防御/golden/
//      audit 零依赖 (任何 counts 值下该循环零效果 —— 见 Op 头注释删除
//      安全账)。checks 侧 scatterMock 的同型 no-op 自拷贝未随删 (规格未
//      点名 checks/ = 本轮零触碰边界; 残留死镜像, 期 1 轮登记清理)。
//
// [v3.1 β-2 期 1 2026-11-13 (docs/v31_beta2_k2_spec.md §2 处置表 + §4 期 1;
//   v3.2 spec docs/echo_v32_ub_workset_spec.md §11 期 2 的 k2 侧承接)]:
//   **MergeAdmit' 五件置换** —— OpMissMergeAdmit2 (单 callee) 整体替换
//   OpMissDedupElect2 (Elect') / B1 / OpMissScanAdmit2 (Admit') / B2 /
//   OpMissPatch2 (Patch') 五件 (三 callee 删除 + 帧级两道 dcci 栅栏删除)。
//   - **前置 = A 形态输入 (missPos 有序清单)** [B-接口假设, 接口对齐轮核对]:
//     k1-ws (v3.2 B1, 并行 agent 领域) 顺产 miss 的 flat 下标清单落
//     wsMissRank 段, 按 (token, flat) 字典序 (token 升序连续组段, 组内
//     stable), 长度 = nm = numMisses (fs 政策 v1 原始口径, 含全部重复出现
//     位 —— 重复项 curSlots patch 的数据源, spec §1 契约细则); 读者形状
//     零变 (A10)。**有序契约**: 无序输入 = 契约外, 结果未定义 (golden
//     P>1 路径唯一形态 = --sorted-topk)。
//   - **机制 (spec §4 期 1 原文形态)**: 趟① 顺序扫+组头计数+段界边界 UB 写
//     (bndUb[t] = 本窗末 token, 512 词) → 2 道纯栅栏 (段界边界 1 +
//     PackedBlockScan2 内部 1) → 趟② 重走发射+组内全出现位 curSlots 直写。
//     组 = 清单相邻同 token 段; 组头 = 段首 (差值判别 tok−prevTok, §7.6.3);
//     首现判定退役 (归并组头, 旧 htd 读回判重消失); Patch' 退役的根基 =
//     **组不跨线程段界** (段界边界判别 + 趟② 越窗延伸: 末组同 token 连续
//     段由组头线程延伸处理, 同 token 出现位 ≤ P ⟹ 延伸 ≤ P−1 条目) ⟹
//     组头与重复项同点发射, curSlots 直通写无跨线程 RAW。
//     **[v3.2.2 merge 面 v2 墓碑]**: 本 bullet 的 "段界边界 UB 写 + 2 道纯
//     栅栏 + 趟② 重走" 形态已换边界直读 + 单读化 (见下方 [v3.2.2] 块);
//     "组不跨线程段界" 论证本体不变 (判别值来源换 GM 前驱直读)。
//   - **发射序翻新 (spec §5 ④⑤⑥, 设备侧)**: rank = token 升序秩 (旧 =
//     flat 序首现秩) —— **golden 依赖 compare.py reference_echo_mtp ④⑤⑥
//     翻新 (k1-ws agent 领域, compare.py 零触碰边界) —— 两件合璧前 mtp>1
//     golden 必挂 (准入序/溢出集合差异), 判定门② 的 mtp=3 全过 = 合璧轮
//     门**。弹栈序/溢出钳位/Emit 五写/rawSlots 契约逐字段不变 (C1-C5)。
//   - **htd 面 (spec §2 处置表末行 + 契约表 A2/C5/C10)**: marker 值域三域
//     互斥论证作废归档 (本文件 [v3.0 环三] 块墓碑); k2 侧 htd 读者全消失
//     (Admit' hval / Patch' patch 读), Emit' 准入写保留 (golden 断言族
//     义务, v3.2 spec §7 案 a "期 1/2 强制"); 溢出项 htd 不写即终态
//     (I32_MAX 不变量: miss token 非驻留, 读相时 htd 恒 I32_MAX)。
//   - **栅栏账**: P>1 miss 链 5 道/行 (B1/B2/行末 dcci ×3 + Elect' 趟② /
//     Admit' 扫描纯 ×2) → **3 道/行** (MergeAdmit' 2 纯 + 行末 SyncGrid'
//     dcci 保留 —— rawSlots→AllocAppend'/availOld WAR 的 P=1 共路面职责,
//     G0 硬门, 期 2 结构刀再议)。B1/B2 退役的 RAW 账: 原子→htd 读 +
//     清单写→清单读 (写者换 k1', kernel 边界可见) + 准入写→patch 读
//     (Patch' 退役) 全消失。**[v3.2.2 merge 面 v2 墓碑]**: MergeAdmit' 2 纯
//     → 1 纯 (段界边界栅栏随 bndUb 退役), 三岔 = 2 道/行 (1 纯 + 行末
//     dcci) —— 见下方 [v3.2.2] 块。
//   - **UB 布局**: TBuf 头部段 128 → 640 词 (warpTotals [0,128) 不变 +
//     段界边界 [128,640) 新增) —— surv/hit 段基址右移 2048B, 单一源宏
//     ECHO_V2_UB_ELEMS 同步 (壳 InitBuffer / 帧切片 /
//     echo_v2_ub_bytes 三处共源自动); dynUB 67584 → 69632 B ≈ 68 KiB ≪
//     192 KiB。P=1/串行路径零行为变化 (纯容量增长, golden 逐字段恒等)。
//     **[v3.2.2 merge 面 v2 墓碑]**: bndUb 段 [128,640) 随边界直读退役,
//     TBuf 头部段 640 → 128 词 / dynUB −2048B (单一源宏自动, 见
//     ECHO_V2_SCAN_TOTAL 墓碑注释)。
//   - **354 帧账**: 删 = 三 callee 帧 (Elect ~6 / Admit ~15 / Patch ~5 槽)
//     + 帧级 2 个 SyncGridEntire2 展开点; 增 = MergeAdmit' ~15 槽 (Admit'
//     同量级, 无局部数组, 硬纪律照旧) —— 帧内联和净减 (spec §2 帧账)。
//     **[v3.2.2 merge 面 v2 墓碑]**: MergeAdmit' ~15 → ~25 槽 (跨栅栏驻留
//     +10, 见 callee 头注释 [354 帧账 v2])。
//   - 零触碰面: P=1 MissScan' / 串行回退 (G0 生命线) / Scatter' /
//     FreePersist' / CompactTail' / FreeUnusedDth' / AllocAppend' /
//     MissScanUpdateEmit2 (三路共源) / 帧 27 参 / plugin / launch / 壳段
//     推进 (wsMissRank 段大小不变)。
//
// [v3.2.2 merge 面 v2 2026-11-17] **OpMissMergeAdmit2 结构性收口** (44 线
//   k2 消融终局: merge 11.42 μs = k2 26.27 的唯一 ≥10 大头; 可优化面 ≈
//   4-5 μs = 栅栏 + 两遍扫指令开销 + 组头判别链, Emit 六写带宽本体 ~7 μs
//   为保底) —— 方向裁决: ① SIMD 帧化判负 (Emit 六写 = GM 随机地址, Reg API
//   全 UB 域【k1 finalize 刀查证定案死】+ 分层墙 #12: 帧行内不可 asc_vf_call
//   —— 壳侧 sandwich 形态的事件税 ~8-10【轮 I finalize 实测】恰抵全部可优
//   化面); ④ rank 域写流合并判缓 (missTokens/missSlots/rawSlots 三写为
//   rank 连续域, 但写者寄存器驻留 + 消费面在帧行内 ⟹ 需 UB staging + 壳
//   MTE 重构 = 结构级, 本刀不动)。**落刀 = ②+③ 混合**: 边界直读 (栅栏 2→1
//   + bndUb 段退役) + 清单单读化 (趟① 4 槽寄存器驻留, chunks==1 ⟹ 趟② 零
//   GM 重读; chunks>1 = 毒化/mtp=8 域保语义的 GM 重读, 判别等价性 = 同函
//   数同值序列)。机制/同步域/帧账/产出面自证/判定门 (k2 26.27 → ≤22,
//   merge 11.42 → ≤7) 全录 = OpMissMergeAdmit2 头注释; 发射体单源化 =
//   MergePopEmit2 (S1 弹栈 + Emit 提取, C1-C5 逐字)。零触碰面与 [β-2 期 1]
//   相同 (P=1/串行/Scatter'/FreePersist'/CompactTail'/FreeUnusedDth'/
//   AllocAppend'/Emit2/帧 27 参/plugin/launch); checks 4b 的签名断言
//   ('uint32_t OpMissMergeAdmit2(') 不变 (k2 侧不提取, 语义 = 设备 golden)。
//
// [44 线 k2 消融旋钮 2026-11-16] **ECHO_V2_ABLATE**（build.sh 同名环境变量 →
//   CMake 收集器 ECHO_V2_DIAG_FLAGS → 本 TU；k1 侧 ECHO_WS_ABLATE 的同款
//   模式）：任务 = mtp=3 full_75 的 **k2 26.27 μs 构成分解**（44 线主攻第一
//   步——k1 结构地板 ≈40 后 k2 是最大缺口），owner 跑一轮后按数据立项。
//   **只做工具不动刀**：全部旁路 = 调用点 #ifndef 包裹（**函数体不动**——
//   消融是临时诊断，与"退役保 body"不同物种）；正常构建 (none) 编译面零
//   变化。值清单（每值 = 一个语义内聚的执行面；旁路毒化全靠本 TU 既有毒化
//   防御钳位族兜底——counts/flat/slot/stackIndex/fi 全钳位 ⟹ 下游读垃圾不
//   越界、不崩设备【k1 洋葱教训的对照面：本 TU 结构性免洋葱——单面旁路即
//   可，无需下游连跳】；golden 必挂 = 预期二分信号，perf-only）:
//   noop    壳冷门控后整 kernel return（TPipe/compress/帧全跳）——读数 =
//           prologue 地板（InitSocState/tiling GM 读/段推进/冷门控），k1 noop
//           轮5 同款；26.27 − noop = k2 执行结构总份额。变体（二分 TPipe 机制）
//           = 本 return 挪 InitBuffer 后（k1 noop 先例注记同款）。
//   emit    壳 compress 行循环整段跳（CopyIn lru/masks MTE2×2 + counts 读 +
//           GatherMask×3 + freeIdx padding/尾零 + CopyOut MTE3）= k1 掩码发射
//           产物的消费/压缩面。帧全链照跑（读垃圾界内）⟹ 消融差 ≈ compress
//           本体（下游访存行为的二阶差异 = k1 轮同款判读近似）。毒化面:
//           surv/hit UB 未写（Scatter' 读垃圾写 lru K/H——counts 钳位界内）+
//           freeIdx GM 陈旧（free 链/弹栈读旧值——slot/stackIndex 钳位界内）。
//   scatter OpClassifyScatter2 跳——lru K/H 段重建散射（~totalK+totalHit 词
//           GM strided 写/行）。毒化面: lru K/H 残留旧值（本 kernel 内无读者
//           ——下一 invocation k1 staging 读 = golden 挂面）；AllocAppend' A 段
//           写与 K/H 段无重叠（base=rbBase 恰 K/H 段长）⟹ 无 WAW 越界面。
//   freep   OpFreePersist2 跳（needFree 门内）——受害槽清理（freeIdx 读 +
//           dth 旧 tok 读 + htd[old_tok] 失效 + free 推栈持久化）。毒化面:
//           free 栈新段不落盘（弹栈新段读 freeIdx——compress 产物与本件无关
//           ⟹ 弹栈不受毒）/ dth 弹出段残留（FreeUnusedDth' 残段补写仍跑）。
//   merge   miss 准入链跳——P>1 = OpMissMergeAdmit2（趟① chunk 驻留扫 + 块
//           扫描 + S1 弹栈 + Emit 六写 + 越窗延伸 + 1 纯栅栏【v3.2.2 merge
//           面 v2 起从 2 纯降为 1 纯——段界边界栅栏随 bndUb 退役】）、P=1 =
//           OpMissScanUpdate2（mtp=0 轮同旋钮可复用）；串行回退不在消融面
//           （生产 topk=2048 不触发，语义完备性路径零触碰）。**admissions 规
//           模保真**：P>1 = min(nm, availEv)（去重不可得时的钳位上界——恒等
//           式 rbBase+availEv=B 保证 AllocAppend' A 段写界内【A 段 base+j 无
//           钳位的信任前提】）、P=1 原式不动 ⟹ 下游三件（CompactTail/
//           FreeUnusedDth/AllocAppend）规模与正常轮同量级、差 = 准入链本体
//           （传 0 会把尾填上浮/A 段清零混进差值，弃）。毒化面: curSlots miss
//           位保持 k1 的 I32_MAX / htd·dth 准入写缺 / rawSlots 不写（A 段读
//           垃圾——ac 钳位界内）/ compact 数据段残留。
//   tail    OpCompactTail2 + OpFreeUnusedDth2 跳——compact -1 尾填
//           （(flatDim−admissions)×2 词/行 strided 写，A7"诚实登记交 G3 实测"
//           的未测面）+ missCount t0 写 + freed-unused dth 补写。毒化面:
//           compact 三件残留（audit -777 污染契约面）/ dth 残段不清。
//   alloc   OpAllocAppend2 跳——lru A 段追加 + 尾零 + fifo/avail 折叠。毒化
//           面: avail 不更新（下一 invocation availOld 读旧值——行级一致量的
//           值域合法旧值）/ fifo 不自增 / lru A 段残留。
//   sync    行末 SyncGridEntire2 跳（syncthreads×2 + t0 dcci_entire——
//           CLAUDE.md 点名的行末 dcci 消融面；栅栏/dcci 份额直读）。毒化面:
//           帧行内跨线程 GM RAW 裸奔（rawSlots 写→AllocAppend' A 段读 /
//           availOld 读→t1 尾写 WAR——值垃圾但地址全合法、无越界面；跨 kernel
//           可见性由 kernel 尾编译器默认 DCCI 收口【坑 #16 删选项后的默认形
//           态】）；scanUb 帧行复用的隔栅栏论证降级 0 道（MergeAdmit' 内部
//           现仅 1 道且在读侧之前——warpTotals 帧行竞态 = 值垃圾但下游全钳位
//           界内，毒化防御族兜底；[v3.2.2 merge 面 v2] 前是 "内部 2 道保
//           ≥1 道"，栅栏 1 退役后该旋钮轮 = 竞态域，判读仍 perf-only）。
//   判定门（预注册）: 读数 = profile_kernel.py 的 **k2 分项 P50**（k1/k2 分项
//   附带打印）；消融差 = 正常轮 k2 − 消融轮 k2 = 该面份额。口径 = --mtp 3
//   --scenario full_cache_75pct（26.27 锚点同旗同轮才可比——锚点轮若带
//   --sorted-topk 则消融轮同带）。单面 ≥3 μs = 立项候选（44 线需 k2 −4~−6）；
//   全零 ⟹ 排除法收敛到结构面（帧发射/prologue——noop 轮兜底，k1 八轮同款
//   收敛法）。⚠ 与 ECHO_WS_ABLATE 互斥（同开 = k1/k2 归因混淆——build.sh 与
//   CMake 双侧 FATAL）；golden 必挂（预期）；每轮 --library build_v2dbg +
//   --skip-verify；结论仅本二进制内有效（旋钮纪律）。
//   owner 命令单（B 机，逐值一轮；值域 = noop/emit/scatter/freep/merge/tail/
//   alloc/sync，先跑一轮正常构建对照锚点）:
//     cd <服务器侧仓库根>       # 主仓库同步根（v31-sortjoin 分支文件同步后）
//     export ASCENDC_RUNTIME_LIBRARY=/usr/local/Ascend/cann-9.1.0/x86_64-linux/lib64/libascendc_runtime.a
//     ECHO_V2_ABLATE=<值> bash build.sh
//     bash profile_kernel.sh --device <空卡> --library build_v2dbg/libsimt_vs_echo_ops.so \
//         --skip-verify --mtp 3 --scenario full_cache_75pct
//
// 结构 (规格 §2 定案):
//   壳 (__global__ __aicore__, 本 TU 合法层): tiling GM 直读 + workspace 段
//     推进 + 冷门控 (全部块 coldSkip 皆非 0 才整 kernel 早退) + TPipe/
//     TQue/TBuf + 行循环 compress (CopyIn lru 行/masks → counts GM 标量直读 + 毒化
//     钳位 → GatherMask×3 → freeIdx padding/零尾 → freeIdx CopyOut GM 终值;
//     surv/hit 写 TBuf UB **不入队不出队** —— P7-B 裸形态) → 一次 asc_vf_call;
//   VF 帧 (__simt_vf__ + LAUNCH_BOUND(512)): uniform 行循环 → 逐行调 callee 链
//     Scatter' → [needFree] FreePersist' → [v3.0 环三 §4-v2 / v3.1 β-2 期 1 /
//     v3.2.2 merge 面 v2]
//     miss 链三岔: P>1 = MergeAdmit' (单 callee: 边界直读 + 趟① 逐 chunk
//     4 槽驻留扫 + 1 纯栅栏 (块扫描) → 趟② 驻留发射 + 组内 curSlots 直写
//     (chunks==1 零 GM 重读); [B-接口假设] 输入 = k1-ws 顺产 missPos 有序
//     清单);
//     P=1 = MissScan' (单遍, G0 恒等路径); topkDim>4·线程数 = OpAllocPop2 +
//     OpMissScanSerial2 串行回退 (P=1 域) → 三岔汇合 → CompactTail' (全 P) →
//     过淘汰 fixup → 行末 SyncGrid' → AllocAppend'。
//
// 顺序保持证明 (与 v2.7 基线逐项同构, 环一 kernel.h ProcessA 头注释同源):
//   v2.9 = 掩码发射(k1) < [k2: 壳 compress < VF 散射 < FreePersist < AllocPop
//   < AllocAppend < MissScan] 与 v2.7 的 ClassifyAllRows < FreePersist <
//   AllocPop < AllocAppend 同构; 压缩是 v2.9 新插入的向量段, 掩码发射与散射
//   之间的产物 (surv/hit/freeIdx) 全在 kernel-2 内部消费; lru K/H 段在
//   invocation 内本无读者 (v2.7 Step2→Step4 间零读者注释)。
//
// 五 callee 源本 = git HEAD~1 csrc/echo/echo_lru_kernel.h (v2.7 基线的
//   OpFreePersist/OpAllocPop/OpAllocAppendFifo/OpMissScanUpdate/OpMissScanSerial
//   + SyncGridEntire/MissScanUpdateEmit) + c622344 的 OpClassifyScatter (v2.8
//   kernel-B 首步)。转换纪律 (任务环二清单 / 规格 §5 P0 四类手术):
//   ① annotation `__attribute__((noinline)) __aicore__ void` →
//     `__simt_callee__ __aicore__ inline void` (P7/同事形态; noinline 的帧
//     隔离职责由 VF 新上下文结构性承担 —— 规格 §6 "354 帧预算免疫"论证);
//   ② 裸 int32_t* → __gm__ int32_t* / __ubuf__ int32_t* 类型化形参 (坑⑤:
//     callee 间 __ubuf__ 指针传递 = P7 已验证通道);
//   ③ 行循环外提到帧 (任务指定形态 "uniform 行循环 → 逐行调 callee"): 源本
//     每 Op 自带 rowsPerCore 行循环, 本 TU 帧行循环统一分区后 callee 单行化
//     (形参 = row + 数据指针 + 标量); 体 = 源本行循环体平移 (行间零依赖 ⟹
//     行级流水与 Op 级流水终态一致, golden 全是 for row in range(R));
//   ④ freeIdxLocal 形参恒 false (v2.9 freeIdx 恒 GM 路 —— 环一 [P-C] 退役,
//     写者 = 本壳 compress 段; fiOff = row * topkDim 直接算);
//   ⑤ blockDim.x → ECHO_V2_VF_THREADS 编译期常量 (VF 上下文的 blockDim 概念
//     = asc_vf_call 的 dim3 值, P7 callee 刻意用常量的同款选择 —— LAUNCH_BOUND
//     与步长同源, 静态可核)。
//
// 同步域账 (帧内块内栅栏的合法性 + v2.7 栅栏语义的复刻):
//   - 帧行循环 uniform (rowStart/rowEnd/flags 全为帧形参标量, 全线程一致);
//     全部分支条件 (帧冷早退 / needFree / topkDim 分派 / [v3.1 刀 1] P>1 的
//     nm>0 门 —— nm 为行级一致量, 全线程同值) 均为 uniform →
//     asc_syncthreads 全员到达, 块内栅栏合法 (P7 callee 内 syncthreads +
//     同事 BlockExclusiveScan 同型);
//   - 行末 SyncGrid' (syncthreads + t0 dcci_entire + syncthreads, 源本
//     SyncGridEntire 平移) 复刻 v2.7 Step3 SyncGrid 的**剩余职责**: rawSlots
//     跨线程 RAW (AllocPop' 写 j=t 步进 → AllocAppend'/MissScan' Emit 按
//     rank 任意位置读)。v2.7 的另一职责 rbBase 可见性 (ClassifyEvict t0 写
//     → AllocAppend 读) 已由 kernel-1 → kernel-2 launch 边界承担 (v2.8 B 侧
//     同款论证); v2.7 的 "needFree && !freeIdxInUb_ → SyncGrid" (ClassifyEvict
//     GM 散射写 freeIdx → FreePersist 读) 在 v2.9 = 壳 MTE3 写 GM → VF 读 =
//     P7-A 零成本裸通 (v0 PASS, 含 MTE3 在途), 无需栅栏;
//   - FreePersist' → AllocPop' 之间无栅栏 (v2.7 同款: AllocPop 直读 freeIdx
//     不依赖 FreePersist 的 free 栈写入, [P4] 论证随迁);
//   - MissScan' 内部 B1 (双扫描单栅栏) 原样; scanUb 双/四缓冲按行奇偶轮转
//     (行 r 的本地序 = 帧内 r, 与源本本核行段行序同语义), 行 r+2 复用与行 r
//     的读之间隔着行 r+1 的行末 SyncGrid' + MissScan' B1 ≥ 2 道栅栏 (源本
//     论证只要求 ≥1 道, 更安全);
//   - 串行回退 OpMissScanSerial' 内部 SyncGridEntire' 原样 (真跨线程:
//     t0 扫描写 GM → 全员 Emit 读)。
//
// UB 布局 (单 TBuf 三段 [v3.2.2 merge 面 v2] 起 —— bnd 段退役, 帧内自 ubBase
//   指针算术切片 —— 同事 :419 scanWorkspace + PLAN_SCAN_STORAGE_ELEMENTS 的
//   帧内指针算术先例):
//   [0, 128)                scanUb —— MissScan' 的 warpTotals 双/四缓冲
//                           (源本 v2.5 布局: 2 元素 [0,64) / 4 元素 [0,128));
//   [128, 128+rowCount*B)   surv/hit 共享区 —— route1 压缩输出在行首
//                           [0,totalK)，route2 紧随 [+totalK,+totalHit)
//                           （互斥划分 ⟹ totalK+totalHit ≤ B；2026-11-18
//                           K2-C 起两路不再各开 B 词，见 ECHO_V2_UB_ELEMS）。
//   ([墓碑] [128,640) bndUb 段 = [v3.1 β-2 期 1] 的段界边界数组, 已随
//   OpMissMergeAdmit2 边界直读退役 —— ECHO_V2_SCAN_TOTAL 墓碑注释。)
//   ⚠ P7 round-2 教训 (坑手册 §11): 壳写的是每核私有 TBuf 张量的**本地行段**
//   [0, rowCount*B), VF callee 读必须用块本地索引 (帧传行切片指针 survRow/
//   hitRow, callee 内 [0,B) 本地索引) —— 全局索引会读到别的核的 UB。
//
// 帧参数预算 (27 ≤ 同事 SparseKvPlanRuntimeVf 27 / 任务口径 28;
//   [v2.9.3] wGm 删除后 27 → 26; [v3.0 环二] +specPositions (位置环界) → 27;
//   [v3.0 环三 §4-v2] miss 三件换名 missHostPos/missAllocFlat/missMask →
//   missCount/missTokens/missSlots (三换三, 预算不变; uint8 形参消失 →
//   18 GM 全 int32):
//   18 个 __gm__ 指针 + 1 个 __ubuf__ 指针 (ubBase 三段复用 [v3.2.2 merge
//   面 v2] 起 —— surv/hit/scan 共 1 形参; [β-2 期 1] bnd 段曾为第四段,
//   随边界直读退役) + 8 标量 (rowStart/rowEnd/B/topkDim/maxModelLenP1/
//   freeStackSize/specPositions/flags)。**派生量帧内算** (标量算术, 同事先例):
//   effTopk = min(topkDim, B) (= tiling.effTopk 纯函数同值);
//   flatDim = specPositions * topkDim (P=1 = topkDim);
//   rowCount = rowEnd - rowStart; r = row - rowStart;
//   flags 位域: bit0=needFree bit1=coldSkip bit2=specOn (壳读 handoff/
//   tiling 后打包 —— needFree/coldSkip 是 per-block GM 词, 壳读 = params 读
//   同型已验证形态; [v3.0 环二] 帧体 GM 读纪律的登记偏差 = 行读 avail/
//   counts[2]/(P=1 或串行) numMisses 三个行级一致量 —— 值源全部在 k1 的
//   kernel 边界写之后, uniform 无发散)。
//
// [毒化防御链 (debug cutoff 截断 kernel-1 时的完整安全账, 母本 compress
//   同款判读)]:
//   ① 截断 A (<5 阶段) → handoff 未写 (毒化 I32_MAX) → 壳冷门控全词非 0 →
//      整 kernel 早退 (golden 挂 = 截断的正确二分信号, 不越界写崩设备);
//   ② 截断 A (=5, 数据完备点) → kernel-2 照常跑 (counts 钳位护壳循环界);
//   ③ 混合态 (部分块冷): 冷块 handoff coldSkip=1 → flags bit1 → 帧整帧早退
//      (v2.8 B 侧 "非 0 即退" 块级语义 —— 冷行状态由 kernel-1 FreshDispatch
//      装载体全部直写, 后半链对冷行零操作才是正确语义); 暖行照跑满链 —— 壳
//      冷门控的 "全非 0 才退" 极性 (任务定案) 保暖行压缩不被跳过, 帧级门控
//      再按块跳过簿记, 两级门控职责互补;
//   ④ 正常冷 (cold_reset): A 冷出口 OpColdScratchZero 已零化 masks/counts
//      (零掩码 = compress 空转语义), 帧冷早退再省簿记空转。
//
// [354 帧风险账 (规格 §6 "结构性免疫")]: 本 TU 的 VF = 新上下文 (帧与 callee
//   的栈帧体系独立于 kernel-1 纯 SIMT 域; 同事 50μs 版壳+VF 基座结构性免疫
//   的论证 + P7 mech warm 多轮过)。[v3.0 环三 §4-v2] 帧内联和 = 帧局部量 +
//   全部 callee 的 inline 展开点 (Scatter' 1 + FreePersist' 1 + AllocPop' 1 +
//   AllocAppend' 1 + CompactTail' 1 + FreeUnusedDth' 1 + MissScan' 1 +
//   三岔并帧: 串行 = Serial' 1 + SyncGridEntire' 1 / P>1 = [v3.1 β-2 期 1]
//   MergeAdmit' 1 + [v3.2.2 merge 面 v2] MergePopEmit2 1 (发射体单源, 4 槽
//   展开共用) (旧 Elect'/Admit'/Patch' 3 + B1/B2 SyncGridEntire' 2 共
//   5 个展开点已随五件置换删除) / 行末 SyncGrid' 1)。最大项 =
//   MissScan' 的 Emit 展开 (4 元素路径 ×4) 与 MergeAdmit' (~25 局部槽
//   [v3.2.2 起含跨栅栏驻留 +10], 帧账见其头注释), 与源本 OpMissScanUpdate
//   帧同量级偏上 (v2.5.1 拆 Serial 后并行路径从未再越界)。上板若 354: 按
//   链深模型表核帧 (§9.28 第四轮), 首选刀 = MissScan'/MergeAdmit' 拆相位
//   (v2.5.1 修帧两刀的既定先例)。
//
// 母本对照链 (逐件):
//   壳 compress 段 = git c622344 csrc/echo/echo_compress_kernel.cpp (v2.8
//     上板形态, probe P6 生产化) —— 输出侧两改: surv/hit 不 CopyOut 到 GM
//     (TBuf UB 直写 + __ubuf__ 指针传帧, P7-B 零成本直读) + 行分区从
//     grid-stride 改 rowsPerCore 连续分段 (见壳体注释的论证);
//   帧/callee 形态 = probe_hybrid/probe_kernel.cpp P7 段 (pid 18, 上板全
//     PASS 的 __simt_vf__/__simt_callee__ 活模板);
//   壳+VF 两层 = csrc/simt/sparse_kv_plan_kernel.cpp (同事模板);
//   坑⑤ 纪律 = echo_compress_launch.h 头注释 (GM_ADDR + extern "C" + 双 TU
//     兜底)。

#include <cstdint>

#include "kernel_operator.h"
// mixed 形态下 VF (SIMT 段) 所需头树 —— 照 sparse_kv_plan_kernel.cpp /
// probe_kernel.cpp 的 include 集 (mixed 编译单元同时承载外壳向量指令与
// SIMT VF 的证明形态)。device_functions.h = asc_dcci_entire
// (SyncGridEntire'); device_warp_functions.h = asc_shfl_up (PackedBlockScan')。
// [v3.1 β-2 期 1 2026-11-13] device_atomic_functions.h (asc_atomic_min) 已随
//   OpMissDedupElect2 (原子首现选举) 整体退役删除 —— 本 TU 读者面零原子
//   (Elect' 是唯一用户); 有序 missPos 输入 (k1-ws 顺产) 下去重 = 相邻判等,
//   原子机制退役 (docs/v31_beta2_k2_spec.md §2 处置表首行)。重启原子机制
//   时再恢复本 include。
#include "simt_api/asc_simt.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_functions.h"
#include "echo_v2_kernel2_launch.h"
#include "echo_lru_tiling.h"   // 纯 C++ POD 结构 (双编译安全, 母本同款)

// 部分直调工具链不带任务类型注册宏 (同 sparse_kv_plan_kernel.cpp /
// probe_kernel.cpp 的兜底)。
#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(type)
#endif

namespace {

constexpr int32_t ECHO_V2_I32_MAX = 2147483647;   // kernel.h I32_MAX 的本 TU 副本 (跨 TU 不引 kernel.h —— 环一文件零触碰纪律)

// [v3.0 环三 墓碑] ECHO_V2_DEDUP_SENTIN (-1, v1 位置串行链的 htd 哨兵值) 已随
//   §4-v2 机制重写删除 —— 原子首现选举的 marker 值域 (B+2, B+2+flatDim) 取代
//   哨兵的两遍式标记 (完整实现与论证存档 git 9114ce9); 终态 htd 无 marker 残留
//   (准入覆写槽位 / 溢出 Pass C 洗回 I32_MAX), golden 出现 (B, I32_MAX) 值 =
//   相位闭环破缺的诊断指纹 (v1 哨兵 −1 指纹的同位替换)。

// [v2.9] VF 线程数 (帧 LAUNCH_BOUND 与全部 callee 步长的同源常量 —— P7
//   P7_THREADS 同型)。512 = t512 甜点 (CLAUDE.md 设备坑速查) 且与 kernel-1
//   生产 blockDim (topk=2048 自适应 512) 一致 —— 两 kernel 线程几何同基准。
//   ⚠ 与 v2.7 的差异: kernel-1 的 blockDim 运行时自适应 (ceil(topk/4)),
//   本 TU 帧固定 512 ⟹ topk=4096 时 4*512=2048 < 4096 走串行回退
//   (v2.7 在 blockDim=1024 下并行) —— 生产 topk=2048 锁定不受影响, 串行
//   路径保留语义完备性 (生产不触发, 分派条件照源本平移)。
constexpr uint32_t ECHO_V2_VF_THREADS = 512u;

// [v2.9] TBuf scan 区容量 (128 词 = 源本 v2.5 的 warpTotals 双缓冲 32×2 +
//   四缓冲 64×2 上界; kernel.h Init 的 scanScratch [0,128) 同容量同语义)。
constexpr uint32_t ECHO_V2_SCAN_ELEMS = 128u;

// [v3.2.2 merge 面 v2 2026-11-17 墓碑] ECHO_V2_BND_ELEMS (段界边界数组 512
//   词 = [v3.1 β-2 期 1] 的 bndUb 段) 已随 OpMissMergeAdmit2 边界直读改造
//   退役: 段界判别 ("本窗首条目 token ≠ 前窗末条目 token") 的信息源改为
//   本窗首条目的 GM 物理前驱 (qBase−1, k1 边界可见) **直读** —— 连续段映射
//   下该地址恒已知, 跨线程 UB 中转 (bndUb 写 → 纯栅栏 1 → 次线程读) 的通信
//   需求整体不存在 ⟹ 段 + 栅栏一起删 (OpMissMergeAdmit2 头注释 "边界直读"
//   段的论证)。TBuf 头部段总宽 640 → 128 词 (surv 段基左移 2048B) ——
//   单一源宏 ECHO_V2_SCAN_TOTAL / ECHO_V2_UB_ELEMS
//   三处共源自动 (壳 InitBuffer / 帧切片 / 文件尾 echo_v2_ub_bytes 无手改
//   点); P=1/串行路径的 scanUb 用法 [0,128) 零变化 (三岔互斥不变)。
constexpr uint32_t ECHO_V2_SCAN_TOTAL = ECHO_V2_SCAN_ELEMS;

// [v2.9] TBuf 三段布局 ([v3.2.2 merge 面 v2] 起; bnd 段退役) 的 hit 段偏移
//   (32B 对齐): 单一源义务 —— 壳的
//   InitBuffer 总容量与帧的 hitUb 切片共用本公式 (两处漂移 = VF 读错段,
//   静默数据损坏级)。surv 段从 scan 总区后直起 ([v3.2.2 merge 面 v2] 起
//   128 词 = 512B, 已 32B 对齐 ✓; [β-2 期 1] 曾为 640 词 = 2560B, bnd 段
//   退役后回收); hit 段基址再对齐到 8 词 (32B —— GatherMask dst
//   起址对齐的防御, 母本 maskT[nWords] 切片的 nWords*4B 对齐同型论证;
//   B=4096 时天然对齐, 一般 B 非倍数时由本公式兜底)。
// **为什么是宏而不是 inline 函数**: 分层墙 (坑手册 §12) —— __simt_vf__ 帧
//   只能调 __simt_callee__ 与 constexpr (probe 头注释 ② + simt-arch-guide
//   正式文档); 帧内切片需要本公式, 而壳 (__global__) 又不能调
//   __simt_callee__ ("simt_callee function can only be called by
//   simt_vf/simt_callee") ⟹ 三域 (帧/壳/host launch 的 dynUB) 共用的单一
//   源只能是文本展开。
// [2026-11-18 P=8/capacity=16384] surv/hit **共享一个 B 词区**（K2-C）：
//   route1 (surv) 与 route2 (hit) 是掩码三路的互斥划分 ⟹ 行内
//   totalK + totalHit ≤ rbBase ≤ B，无需各开 B 词。布局 = 每行
//   [SCAN_TOTAL + r*B, +totalK) surv，紧接 [+totalK, +totalK+totalHit) hit
//   （hit 基址 = surv 基址 + totalK，totalK 由 counts[4] 在壳/帧同源钳位）。
//   收益：ubBuf 从 scan + 2*rpc*B 降为 scan + rpc*B；B=16384/rpc=1 时
//   128 KiB → 64 KiB，k2 基座 214.5 → 150.5 KiB ≤ 192 KiB。
//   ⚠ B=16384 只支持 rpc=1（rpc=2 时 150.5+64=214.5 再越墙）——生产
//   rows=32/blocks=32 恒 rpc=1；形状门在 S1 落 plugin。
#define ECHO_V2_UB_ELEMS(rowCount_, B_) \
    (ECHO_V2_SCAN_TOTAL + (rowCount_) * (B_))

// ---------------------------------------------------------------------------
// [v3.2.1-d4 2026-11-17 rank 域写流合并] missTokens/missSlots 的 compact 写
//   = 帧内 UB staging + 行末壳 MTE 突发 (merge 面 v2 复盘的 ④ 号判缓结构级
//   候选, 本刀启动; WsFinalizeVf 的 "UB staging → 壳 MTE 突发" 母板移植)。
//   **段几何 (W = staging 数据宽, 词/行/数组; 0 = 整体旁路 = 本刀前行为)**:
//   [STG_OFF, +rc*W) stgTok | [+rc*W, +rc*W) stgSlot —— 行切片 r*W 基址
//   (surv/hit 行切片同族); STG_OFF = hit 段尾 8 词对齐 (r*W 8 词对齐 ⟹
//   MTE src 切片恒 32B 对齐, W 由 &~7 收尾保证)。
//   **三域单一源 (帧切片/壳 InitBuffer/launch dynUB —— ECHO_V2_UB_ELEMS 的
//   同款纪律, 宏体文本展开因分层墙 #12)**:
//   W = (specPositions>1 且 ECHO_V2_STG_ON) ? min(flatDim, CAP)&~7 : 0;
//   ECHO_V2_STG_ON = 基座 + staging 预算 ≤ 192 KiB (rpc 的 P 无关判别 ——
//   launch 侧无 specPositions 形参 (签名冻结), 预算判别只能用 (B, topkDim,
//   rowsPerCore) 三参; 壳/帧的运行时分配 (rowCount ≤ rowsPerCore, W ≤ CAP)
//   恒 ≤ reserve ⟹ 尾核/小核形态零溢出。**预算墙前移的零回退设计**: rpc ≥ 3
//   (B=4096) 判 OFF ⟹ W=0 ⟹ dynUB/InitBuffer/全部写路径 = 本刀前逐字节恒
//   (与既有 "rpc ≳ 5 dynUB 墙" 同族但更早触发; 生产 B 机 rpc=2 / A 机 rpc=1
//   均判 ON)。
//   CAP=4096 的取值账: 六场景 golden P>1 admissions 上界 2048 (full_75 mtp=3
//   nm=2048 / full_90 nm=820 / mtp=1 nm=1024) ⟹ CAP 2× 覆盖; 结构上界
//   admissions ≤ availEv ≤ freeStackSize = 6144 > CAP ⟹ rank ∈ [W, admissions)
//   走 GM 直写双路径 (支持域语义完备, 值等价 —— 双路径仅为落点选择); rpc=2
//   预算 165888 B ≤ 196608 (30 KiB 裕量, 零裕量设计被否决)。
// ---------------------------------------------------------------------------
constexpr uint32_t ECHO_V2_UB_LIMIT = 196608u;   // 192 KiB (probe_ub_size 实测同域)
constexpr uint32_t ECHO_V2_STG_CAP = 4096u;      // staging 数据宽上界 (词/行/数组)

// 基座字节 = 现 4 段 InitBuffer 之和 (wQ/maskQ/fullQ/ubBuf) —— echo_v2_ub_bytes
//   的 P 无关前缀, ECHO_V2_STG_ON 的判别输入。
#define ECHO_V2_UB_BASE_BYTES(B_, topkDim_, rowCount_) \
    ((B_) * 4u + 3u * (((B_) + 31u) / 32u) * 4u + 2u * (topkDim_) * 4u + \
     ECHO_V2_UB_ELEMS(rowCount_, B_) * 4u)
// staging 段基 (hit 段尾 8 词对齐; 帧切片/壳 InitBuffer/launch reserve 三处共源)。
#define ECHO_V2_STG_OFF(rowCount_, B_) \
    ((ECHO_V2_UB_ELEMS(rowCount_, B_) + 7u) & ~7u)
// staging 段 reserve (P 无关上界: 对齐垫 + 2*rc*CAP 词; 运行时实际 = 垫 + 2*rc*W
//   ≤ reserve 恒成立 —— W ≤ CAP ∧ rowCount ≤ rowsPerCore)。
#define ECHO_V2_STG_RESERVE_BYTES(rowCount_, B_) \
    ((ECHO_V2_STG_OFF(rowCount_, B_) - ECHO_V2_UB_ELEMS(rowCount_, B_) + \
      2u * (rowCount_) * ECHO_V2_STG_CAP) * 4u)
// staging 启用判别 (P 无关预算门; ⚠ 宏参数被多次求值 —— 只喂纯变量)。
#define ECHO_V2_STG_ON(B_, topkDim_, rowCount_) \
    (ECHO_V2_UB_LIMIT >= \
     ECHO_V2_UB_BASE_BYTES(B_, topkDim_, rowCount_) + \
     ECHO_V2_STG_RESERVE_BYTES(rowCount_, B_))

// ===========================================================================
// [P0/P1/P3 2026-10-13] warp/block 协作辅助 (两级结构对照 SIMT 基线
// BlockExclusiveScan)。源本 = kernel.h PackedBlockScan (v2.7 逐字), 转换 =
// annotation __simt_callee__ (帧可调) + warpTotals 形参 __ubuf__ 类型化。
// 同事的 BlockExclusiveScan (__simt_callee__ + asc_shfl_up + asc_syncthreads)
// = 本函数的已上板同类先例。
// 打包块内独占扫描 [Scan-v2]: value = 字段A | (字段B << shift), 两字段各自的
//   块内总和都必须小于 (1 << shift) (打包加法无跨字段进位, 由调用方保证)。
//   仅 1 次栅栏: warp shuffle 一级 + lane31 写 warpTotals → B1 → 每线程本地读
//   warpTotals[0..warp) 算自己 warp 的 base (确定性函数, 无需 t0 广播)。
//   返回 exclusive (同打包格式); grand total 由调用方返回后本地 Σ warpTotals
//   得到。⚠ 全部线程必须抵达 asc_syncthreads (源本纪律; 帧行循环 uniform ⟹
//   调用点无发散)。
// ⚠ 与源本的唯一形态差异: warpCount = blockDim.x >> 5 → 常量 16 (= 512/32,
//   ECHO_V2_VF_THREADS 派生; blockDim 概念见文件头注释 ⑤)。
__simt_callee__ __aicore__ inline int32_t PackedBlockScan2(int32_t packedValue,
                                                            __ubuf__ int32_t* warpTotals) {
    uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    uint32_t warp = static_cast<uint32_t>(threadIdx.x) >> 5;
    uint32_t warpCount = ECHO_V2_VF_THREADS >> 5;
    int32_t inclusive = packedValue;
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        int32_t prior = asc_shfl_up(inclusive, offset, 32u);
        if (lane >= offset) inclusive += prior;
    }
    if (lane == 31u) warpTotals[warp] = inclusive;
    asc_syncthreads();
    // [Scan-v2] B2 已删: base 是 warpTotals 的确定性函数, 每线程本地重算自己
    //   warp 的前缀即可 (W ≤ 32 次 UB 读), 无需 t0 广播 warpBases。
    int32_t base = 0;
    for (uint32_t w = 0; w < warp; ++w) base += warpTotals[w];
    return base + inclusive - packedValue;
}

// [v2.9] 步间全栅栏 (源本 = kernel.h SyncGridEntire, v2.7 逐字): **块内**
//   asc_syncthreads + t0 asc_dcci_entire + asc_syncthreads。**[v3.1 刀 1a
//   2026-11-04 发现]** 本体自 v2.9 合入起就是规格 §4-v2 补丁刀 1 的目标形态
//   "asc_syncthreads + dcci" (块级) —— "grid 级" 是对名字的误读: k1 的
//   SyncGrid 同体且其头注释明示 "步间块内栅栏…无需跨核 sync" (kernel.h
//   SyncGrid); 真 grid.sync 从未启用 (echo_lru 编译单元内 grid.sync 即
//   trap, GRID_GROUP_PITFALLS 未解项); VF 帧的 asc_vf_call(dim3) = 每壳块
//   一帧 512 线程 ⟹ 帧内 asc_syncthreads 天然块作用域。**刀 1a 因此零机制
//   改动** (名字保留 = 对已上板验证路径的零 churn; ~−5 μs 预期的重归因见
//   文件头 [v3.1] 块)。转换 = __simt_callee__ + wsBase 形参 __gm__ 类型化。
//   dcci 形参 = __gm__ void*
//   (mixed TU 的 device_functions.h 形态; wsBase 为 __gm__ int32_t* →
//   gm↔gm 异 pointee cast = 坑⑤ 白名单方向, P7 A-v1/dcci 的已上板同款)。
//   调用点: ①帧内行末 SyncGrid' (rawSites 可见性, 见文件头同步域账);
//   ②OpMissScanSerial' 内部 (t0 扫描写 GM → 全员 Emit 读的跨线程 RAW 收口,
//   源本职责随迁); ③[v3.0 环三] P>1 链 B1/B2 (职责见三岔注释)。
__simt_callee__ __aicore__ inline void SyncGridEntire2(__gm__ int32_t* wsBase) {
    asc_syncthreads();
    if (threadIdx.x == 0u) {
        asc_dcci_entire(reinterpret_cast<__gm__ void*>(wsBase));
    }
    asc_syncthreads();
}

// [v3.2.1-d4] MTE 中转事件对 (k1 WsVectorToMte3/WsMte3ToScalar 的本 TU 副本
//   —— 跨 TU 不引 kernel.h 的既定纪律; 形态逐字同源): #18 矩阵规范组合
//   "源 PIPE_V → 目的 PIPE_MTE3" = V_MTE3 (帧 staging 写 → 壳 MTE3 读的
//   排序; S 侧 wait 兼作 VF 帧 join —— 坑 #12 ②: asc_vf_call async 无 join,
//   壳读帧产物必须事件收口, WsFinalizeVf 的双中转同款四步) /
//   "源 PIPE_MTE3 → 目的 PIPE_S" = MTE3_S (突发在途 → 壳续行/收口)。
//   ⚠ 本刀的唯一新组合面: k1 的 V_MTE3 先例消费方是 __simd_vf__ 帧, 本处
//   join 的是 __simt_vf__ 帧 —— SIMT 帧在事件域归属 V 管道 (k1 全链以 V_S
//   join SIMT 帧的上板实证为据), V_MTE3 与 V_S 同源异宿 ⟹ 组合合法性从
//   属同一家族; 上板若 staging 读到未完成数据 (golden 大面错) = 本组合失效
//   的响亮信号, 回退刀 = V_MTE3 前加一道 V_S (k1 硬边界⑤' 同款, +1 事件)。
__aicore__ inline void EchoV2VectorToMte3(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(id);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(id);
}
// [2026-11-18 S2] 壳 compress 的 route0→GM 中转事件对：S→MTE3（标量
//   padding 收口）+ V→MTE3（GatherMask/Duplicate 收口）+ MTE3→V（回收
//   ubT 给 surv/hit 前等待 MTE3 读完）。CANN 9.2.1 事件族实测可用。
__aicore__ inline void EchoV2ScalarToMte3(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::S_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(id);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(id);
}
__aicore__ inline void EchoV2Mte3ToVector(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_V>(id);
}
__aicore__ inline void EchoV2Mte3ToScalar(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(id);
}

// [v2.5] 更新段的单位置发射 (源本 = kernel.h MissScanUpdateEmit, 平移; 转换 =
//   __simt_callee__ + GM 形参 __gm__ 类型化)。inline 展开 —— 与
//   PackedBlockScan2 同型并入宿主帧, 无调用开销; 调用点共用一份语义, 防多副本
//   漂移: **[v3.2.1-d4 起] OpMissScanUpdate2 (P=1 全 miss 准入) +
//   OpMissScanSerial2 (串行回退) 两点** (P>1 组头准入的原调用方 MergePopEmit2
//   已随 rank 域写流合并的发射体自持化退役 —— compact 双写换 staging 分流,
//   其 htd/dth/curSlots 三写 = 本件逐字副本)。**[五写同步义务]**: htd/dth/
//   curSlots 三写的钳位/无条件性在 MergePopEmit2 有一份逐字副本, 改本件任一
//   写语义 = 两处同步 (副本侧指针 = MergePopEmit2 头注释)。
//   flat/tok/aslot/rank 为扫描段的寄存器直通值
//   (串行回退路径由调用方从 GM 读出后喂入)。
// [v3.0 环三 §4-v2] 签名演化 (compact 输出契约, 语义面收窄为准入项发射):
//   ① (flat, jj, miss, ...) → (flat, rank, aslot, tok): 发射全路径只剩
//     **准入项** (P>1 首现 ∧ rank < admissions / P=1 miss 项 / 串行 miss 项)
//     —— hit/padding 位零写 (旧 Emit 的 missAllocFlat=0/missMask=0 全槽写随
//     miss 四件退役删除; 调用方的 miss 判据守卫兜住不进发射)。
//   ② 输出写 = compact 三件: missTokens[rowOff+rank] = tok / missSlots 同址
//     = aslot (compact 行基 = row·flatDim —— curSlots 展平 [requests·P, topk]
//     的 request 段基恰 = row·flatDim, **与 rowOff 同值**, 零新偏移量) + 旧
//     语义的 htd/dth/curSlots 写。**重复项不再有 Emit 调用点** (P>1 重复项
//     零输出写: 首现已记账 compact, 其 curSlots 由 [β-2 期 1] MergeAdmit'
//     的组内 curSlot 直通写承担 (旧 OpMissPatch2 patch 已退役); 旧契约
//     "位置内不重复"的防御面随之收窄为 "每 token 的发射者唯一" —— 有序清单
//     的同 token 相邻段组头恰为唯一赢家 + rank 单射, 机制内生保证)。
//   ③ dth 写保持无条件 ([v2.5-P3'] OpFreePersist 死写判别依赖"弹出段 dth 必
//     被准入覆写"; P>1 侧重复项的同值幂等写随零发射消失 —— 其 aslot = 首现
//     槽位已被首现写, freed-unused 残段由 OpFreeUnusedDth2 补写, 语义自洽)。
__simt_callee__ __aicore__ inline void MissScanUpdateEmit2(
    uint32_t flat, uint32_t rank, int32_t aslot, int32_t tok,
    uint32_t rowOff, uint32_t htdRowOff, uint32_t dthRowOff,
    uint32_t B, uint32_t maxModelLenP1,
    __gm__ int32_t* curSlotsGm, __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* htdGm, __gm__ int32_t* dthGm) {
    // 准入位 (调用方已判): SetUpdate 语义。地址唯一性 (并发写安全): htd 的
    //   写者 = 该 token 的唯一首现赢家 (原子选举 flat 序最小, 机制内生);
    //   dth[clamp(aslot)] 的写者 = 弹栈单射 (rank 单射 → stackIndex 单射 →
    //   aslot 槽互异); curSlots/compact 的写者 = flat/rank 各自单射。
    int32_t mposSafe = tok < 0 ? 0 : (tok > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : tok);
    htdGm[htdRowOff + mposSafe] = aslot;
    int32_t s = aslot < 0 ? 0 : (aslot > (int32_t)B ? (int32_t)B : aslot);
    // ⚠ [v2.5-P3'] OpFreePersist 的 dth 死写跳过依赖本行的无条件性 —— 每个准
    //   入必写 dth[clamp(aslot)] (推导见 OpFreePersist2 头注释, §9.27);
    //   [v3.0 环三] "每个 miss 必写"的集合在 P>1 收窄为"每个**准入**必写"
    //   (重复项零发射, 其槽位由首现写) —— 弹出段 [nv−admissions, nv) 的每个
    //   槽恰被一个首现准入项覆写, 残段补写见 OpFreeUnusedDth2。
    dthGm[dthRowOff + s] = tok;
    curSlotsGm[rowOff + flat] = aslot;   // [P2] 准入槽位顺手写回 (hit 位 k1 已正确, 免重 gather)
    // [v3.0 环三 compact] 准入记账: rank 与 rawSlots[rank] 同序 (flat 序首现秩
    //   = reference 的 i_admit 推进序); 溢出项/重复项不进 compact。
    missTokensGm[rowOff + rank] = tok;
    missSlotsGm[rowOff + rank] = aslot;
}

// ---- Step 2'' [v2.9]: lru 重建散射 (OpClassifyScatter2, 源本 = c622344
//      OpClassifyScatter (v2.8 kernel-B 首步, probe k3 平移) —— v2.9 两改:
//      surv/hit 读源 GM scratch → TBuf UB 本地段 (P7-B 壳写→VF 读零成本
//      直通, 规格 §2 的核心机制) + 行循环外提单行化; [v2.9.3] wGm 形参删除,
//      尾区源改 lru 直读) ----
// 语义 (源本头注释平移): K 段 [0,totalK) ← surv (幸存者旧序 —— 压缩输出序 =
//   route1 位序 = 位置序 ⇔ v2.7 幸存者散射 lru[runCand−fsClamp] 同序);
//   H 段 [totalK,rbBase) ← hit (旧位置序); 尾区 [rbBase,B) **零写** ([v3.1
//   β-2 期 0] 自拷贝退役, 论证见函数尾存档注释)。毒化防御核对 (删除安全
//   账): 自拷贝在任何 counts 值下零效果 (读=写同址; rbBase 毒化 I32_MAX →
//   钳 B → 空循环, 负毒化 → 钳 0 → 全行自拷贝仍 no-op) ⟹ golden/audit/
//   截断 cutoff 路径零依赖。index B 与死垫区 [B+1,B+8) 不写 —— 不变量保持
//   (pitch 语义见 tiling.h)。
// 防御性钳位 (源本逐字): counts 从 GM 读 —— 正常链路下 kernel-1 已写且
//   launch 边界可见, 但 debug cutoff 截断 A 时读到毒化值 (I32_MAX):
//   totalK/totalHit/rbBase 钳到 [0,B] 且三段恒为 [0,B) 的划分 → 循环界恒
//   安全 (golden 挂 = 截断的正确信号, 而非越界写崩设备)。
// 纯 GM↔GM 无 UB 竞争的源本论证更新: v2.9 的读 (surv/hit UB / lru/counts GM)
//   与写 (lru GM) 数组互不相交 —— 源本同数组竞争 (v2.7 phase C 的 staging
//   动机) 在 v2.9 天然不存在 (散射在压缩之后, 压缩已经消费掩码); [v2.9.3]
//   lru 行距 B+8 (对齐化) 与 surv/hit 行距 B 是两套行距 (probe 同款)。
//   survUb/hitUb = 帧传
//   本行切片指针 (P7 round-2: **块本地索引** —— 壳写每核私有 TBuf 的本地
//   行段, callee 用 [0,B) 本地索引读)。
// [v2.9 输入]: freeIdx 恒 GM 路 ([v2.9.3] w 对齐拷贝退役; [v3.1 β-2 期 0]
//   尾段删除后本函数零 lru 读 —— lru 行距垫 8 词对齐的 VF 直读合法性论证
//   随段退役存档, 本函数全部输入 = counts/surv/hit, launch 边界可见)。
__simt_callee__ __aicore__ inline void OpClassifyScatter2(
    uint32_t row, uint32_t B,
    __gm__ int32_t* lruGm, __ubuf__ int32_t* survHitUb,
    __gm__ int32_t* countsGm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t cntOff = row * 8u;
    int32_t totalK = countsGm[cntOff + 4];    // [4]=totalK (kernel-1 写, kernel 边界可见)
    int32_t totalHit = countsGm[cntOff + 1];  // [1]=totalHit
    int32_t rbBase = countsGm[cntOff + 3];    // [3]=rbBase
    // 防御性钳位: 三段恒为 [0,B) 的划分 (正常值零影响; 毒化/脏状态界安全)
    if (rbBase < 0) rbBase = 0;
    if (rbBase > (int32_t)B) rbBase = (int32_t)B;
    if (totalK < 0) totalK = 0;
    if (totalK > rbBase) totalK = rbBase;
    if (totalHit < 0) totalHit = 0;
    if (totalHit > rbBase - totalK) totalHit = rbBase - totalK;
    // [2026-11-18] surv/hit 共享区：H 段基址 = 行内 surv 基址 + totalK
    //   （totalK+totalHit ≤ rbBase ≤ B ⟹ 恒在行段内；毒化钳位后仍安全）。
    __ubuf__ int32_t* hitUb = survHitUb + (uint32_t)totalK;
    uint32_t lruRowOff = row * ECHO_LRU_ROW_PITCH(B);   // [v2.9.3] lru 行距 = B+8 (对齐化, 壳 CopyIn 同源)
    for (uint32_t j = t; j < (uint32_t)totalK; j += ECHO_V2_VF_THREADS) {
        lruGm[lruRowOff + j] = survHitUb[j];                 // K 段 (幸存者旧序) —— 共享区前段
    }
    for (uint32_t j = t; j < (uint32_t)totalHit; j += ECHO_V2_VF_THREADS) {
        lruGm[lruRowOff + (uint32_t)totalK + j] = hitUb[j];  // H 段 (旧位置序) —— hit UB 本地段
    }
    // [v3.1 β-2 期 0 2026-11-13] 尾段自拷贝循环已退役 (docs/v31_beta2_k2_spec.md
    //   §4 期 0b): [v2.9.3] w 源换 lru 直读后该段 = 读=写同址纯 no-op —— v2.8
    //   的 w 尾 = k1 拷贝的同一 lru 值, 信息流为零; lru 尾区终态从来由 "新尾 ⊆
    //   旧零尾" 数学冗余 (init/reset 全宽零基) + AllocAppend' 尾零门 (specOn ||
    //   nv>admissions) 承担, 本段零参与。删除 = 纯省冷读空转 (~1-2 μs/请求
    //   【spec 估】, 每行 B−rbBase 词 GM 读 + 同数 store 消失)。
}

// ---- Step 2 free 流水线 [v2.5]: 受害槽状态清理 + free 栈持久化 (源本 =
//      HEAD~1 OpFreePersist —— v2.7 逐字, 行循环外提单行化 +
//      freeIdxLocal 恒 false 内联) ----
// [v2.5] 合一依据 (源本头注释平移): ①输入相同 —— freeIdx 经壳 compress 的
//   MTE3 写 GM → VF 读 (P7-A 零成本裸通, 无需栅栏 —— 源本的 B3 栅栏/GM 回退
//   SyncGrid 职责已随 freeIdx 生产者换人消失), fs/nm 经 kernel-1 Step1 尾
//   SyncGrid 写 GM → launch 边界可见; ②写数组互不相交 (dth/htd vs free);
//   ③单循环读 freeIdx 一次。
// 单循环语义 (与旧两步序列逐位等价): 读 freeIdx[j] 一次 → dth 读旧 tok →
//   dth[clamp(slot)]=I32_MAX (弹出段内条件化, [v2.5-P3']) → tok≠I32_MAX 时
//   htd[clamp(tok)]=I32_MAX → free[clamp(avail+j)]=freeIdx[j]。全部防御性
//   钳位与源本逐条一致。fs=0 行循环体不执行 (帧级 needFree 门控 + j<fs 双保险)。
// [v2.5-P3'] dth 死写算术跳过 (源本逐字): OpAllocPop 弹出公式 readIdx =
//   avail+fs−nm+j, 从 freeIdx 新段弹出的下标集合恒为 [max(0,fs−nm), fs)
//   —— 该段每个条目的槽必被 MissScan 更新段 (Emit) 的 dth[clamp(aslot)]=
//   mpos 无条件覆写, 故弹出段内本函数的 I32_MAX 是死写, 跳过 (dth 读保留:
//   htd[old_tok] 失效仍需要)。⚠ 形态注意 (§7.6.3): 加载值×加载值之差与循环
//   变量的 < 比较, 非 "i32 加载值 vs 形参 eq/ne", 不触发后端坑。
//   [v3.0 环二] 判别界的 P=1/P>1 完备性账: fs ≤ nm 恒成立 (fs = max(nm−avail,0))
//   ⟹ 界 fs−nm ≤ 0 ⟹ 本函数的 dth I32_MAX 写在 P=1 恒不执行, 且恰完备 ——
//   P=1 弹栈数 = nm = 新段全量 (新段 [0,fs) 每条目都被 Emit 覆写)。P>1 去重
//   后弹栈数 = admissions < nv 时, 新段头部 [0, nv−admissions) = freed-unused
//   (弹栈未用, 槽已逐出但未再准入) —— 其 dth I32_MAX 由 OpFreeUnusedDth2
//   补写 (admissions 在位置环后才知道, 本函数先行于环无法取界; 保持判别式
//   逐字 = P=1 路径零漂移的取法)。htd[old_tok] 失效不受影响 (本函数对全部
//   j<nv 无条件做, freed-unused 的 old_tok 亦被失效 —— 早于环, 读 pre-emit
//   dth 取到正确旧 token)。
// [v2.9] freeIdxLocal 恒 false: fiOff = row * flatDim 直接算 (源本的
//   (row - startRow) UB 分支删除 —— 环一 [P-C] UB 快路退役, 写者 = 壳
//   compress 段)。nm 由 kernel-1 Step1 t0 写 GM、launch 边界可见 (GM 热读)。
// [v3.0 环二] 行距机械适配: fiOff = row * flatDim (freeIdx flat 查询窗行,
//   环一 Init 段布局; P=1 = row*topkDim 同值) + 循环界 topkDim → flatDim
//   (覆盖 fs ≤ nm ≤ P·effTopk ≤ flatDim 的展平域上界; P=1 同值)。本函数
//   结构/判别式/栅栏零改 (规格 §4 "free 流水线按 raw-fs 照旧")。
// [v3.0 环二 对账点 b] **消费界 fs → nv (counts[2] 实际淘汰数)**: mtp 溢出域
//   (cold mtp≥3: fs=4096 > victims=0) 下 j<fs 会读到壳 compress 的 padding 段
//   [victims, fsClamp) (B+1+(j−totalCand) 假槽值) → dth[B] 假写 + free 栈假槽
//   推送 = 状态毒化 (环三对账雷)。nv = 壳 route0 真段长 (= reference ③ 的
//   victims 切片长度, k1 MaskEmit 写 counts[2], kernel 边界可见) —— 消费
//   [0, nv) 真段后, 全链 (本函数/弹栈/fixup) 均不触 padding 段 ⟹ 该段成为
//   壳的死写 (登记为菜单清理项, 本轮不动壳)。P=1: fs ≤ 候选数不变量 ⟹
//   nv == fs ⟹ 逐字恒等。avail_ev = avail+nv 的栈顶记账由弹栈/AllocAppend
//   侧的 anchor 承担 (本函数的 avail 读仅余 writeIdx 推栈定位)。
__simt_callee__ __aicore__ inline void OpFreePersist2(
    uint32_t row, uint32_t flatDim, uint32_t B, uint32_t maxModelLenP1, uint32_t freeStackSize,
    __gm__ int32_t* freeIdxGm, __gm__ int32_t* freeSizeGm, __gm__ int32_t* numMissesGm,
    __gm__ int32_t* countsGm,
    __gm__ int32_t* availGm, __gm__ int32_t* dthGm, __gm__ int32_t* htdGm, __gm__ int32_t* freeGm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t cols = B + 1u;
    int32_t fs = freeSizeGm[row];       // kernel-1 Step1 t0 写, launch 边界可见
    int32_t nm = numMissesGm[row];      // [v2.5-P3'] 死写判别用, 同点可见 (热读)
    int32_t nv = countsGm[row * 8u + 2u];   // [v3.0 对账点 b] 实际淘汰数 (k1 MaskEmit 写 counts[2]; P=1 == fs)
    if (nv < 0) nv = 0;
    if (nv > (int32_t)flatDim) nv = (int32_t)flatDim;   // 毒化/脏状态防御钳位 (壳侧同款)
    int32_t avail = availGm[row];       // 初值 availOld (更新在 AllocAppend' 尾)
    uint32_t fiOff = row * flatDim;     // [v3.0] freeIdx flat 查询窗行 (P=1 = row*topkDim)
    uint32_t dthRowOff = row * cols;
    uint32_t htdRowOff = row * maxModelLenP1;
    uint32_t freeRowOff = row * freeStackSize;
    for (uint32_t j = t; j < flatDim; j += ECHO_V2_VF_THREADS) {
        if ((int32_t)j >= nv) continue;   // [v3.0 对账点 b] 消费界 nv (P=1 == fs 同值)
        int32_t slot = freeIdxGm[fiOff + j];   // 读一次 (原两 Op 各读一次)
        int32_t s = slot < 0 ? 0 : (slot > (int32_t)B ? (int32_t)B : slot);
        uint32_t off = dthRowOff + s;
        int32_t tok = dthGm[off];
        // [v2.1] pri=-1 写已删 (受害者在幸存者散射中天然不出现, 连 bit1 标记
        //   也不再需要 —— 源本注释平移)
        // [v2.5-P3'] 弹出段内 (j >= fs - nm, int32 算术) 的槽, 其 dth 必被
        //   MissScan 更新段的 dth[clamp(aslot)]=mpos 无条件覆写 —— I32_MAX
        //   是死写, 跳过 (dth 读保留: htd[old_tok] 失效仍需要)。
        if ((int32_t)j < fs - nm) dthGm[off] = ECHO_V2_I32_MAX;
        if (tok != ECHO_V2_I32_MAX) {
            int32_t tokSafe = tok < 0 ? 0 : (tok > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : tok);
            htdGm[htdRowOff + tokSafe] = ECHO_V2_I32_MAX;
        }
        int32_t writeIdx = avail + (int32_t)j;
        if (writeIdx < 0) writeIdx = 0;
        if (writeIdx >= (int32_t)freeStackSize) writeIdx = (int32_t)freeStackSize - 1;
        freeGm[freeRowOff + writeIdx] = slot;
    }
}

// ---- Step 3: alloc pop (源本 = HEAD~1 OpAllocPop —— v2.7 逐字, 行循环外提
//      单行化 + freeIdxLocal 恒 false 内联) ----
// [P4 2021-10-13] 直读 freeIdx (源本头注释平移): 旧版 avail 先 +=fs 再 -=nm
//   后从 free 栈弹出 free[availOld+fs-nm+j]; 而新压入段满足
//   free[availOld+k] == freeIdx[k] (k<fs), 故弹出等价拆分为: readIdx ≥
//   availOld → freeIdx[readIdx-availOld] (不依赖 OpFreePersist 对 free 栈
//   新段的写入), readIdx < availOld → 老栈 free[readIdx] (本 kernel 从未写
//   该区段) —— 与旧版逐值一致, 且 OpFreePersist 的 free 栈写入在本 kernel
//   内不再有读者 (仅持久化给下一次调用), FreePersist'→AllocPop' 间因此
//   无需栅栏 (源本同款)。avail 的两步更新合并为 AllocAppend' 尾的一次写;
//   本函数读到的 avail 恒为初值 availOld。
// [v2.7-P1] rawSlots 死写消除 (源本平移): 只写 j<nm —— rawSlots 的唯一读者
//   是 MissScan 的 Emit 段, 按 rank 索引且 rank < nm 恒成立 (exclusive 前缀
//   秩) → [nm, topkDim) 的写是死写。防御性说明: rawSlots 纯内部 workspace,
//   无任何跨 invocation 读者; audit 的 workspace 污染哨兵反而更严 —— 未写位
//   保持污染值, 若有人误读立即 golden 挂 (比补 0 的静默错误更强)。
// [v3.0 环二] **角色收窄 = 串行回退分支专用** (topkDim > 4·VF_THREADS 的 P=1
//   语义完备性路径): 并行路径的弹栈已融合进 OpMissScanUpdate2 的位置环
//   (S1 锚 stackIndex = availEv−admissions+globalFr; P=1 单批时与本函数
//   readIdx = avail+nv−nm+rank 逐位一致 —— 同一公式的两种分发)。
//   本函数保留整行 strided 弹形态 (串行路径的 Emit 读 rawSlots GM, 弹必须
//   预先落盘 + 经 OpMissScanSerial2 内部 SyncGridEntire 收口跨线程 RAW)。
//   行距机械适配: rowOff/fiOff = row*flatDim, 循环界 < flatDim (P=1 同值);
//   readIdx 的 availEv 记账 = avail+nv (nv = counts[2], 对账点 b —— 与并行
//   路径/FreePersist'/AllocAppend' 同源; P=1 nv==fs ⟹ = avail+fs−nm 逐字同
//   值, fs 读退役)。
__simt_callee__ __aicore__ inline void OpAllocPop2(
    uint32_t row, uint32_t flatDim, uint32_t freeStackSize,
    __gm__ int32_t* numMissesGm, __gm__ int32_t* countsGm, __gm__ int32_t* availGm,
    __gm__ int32_t* freeIdxGm, __gm__ int32_t* freeGm, __gm__ int32_t* rawSlotsGm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    int32_t nm = numMissesGm[row];
    int32_t avail = availGm[row];      // 初值 availOld (更新推迟到 AllocAppend' 尾)
    int32_t nv = countsGm[row * 8u + 2u];   // [v3.0] 实际淘汰数 (P=1 == fs)
    if (nv < 0) nv = 0;
    if (nv > (int32_t)flatDim) nv = (int32_t)flatDim;
    uint32_t rowOff = row * flatDim;                          // rawSlots (GM) flat 行 (P=1 = row*topkDim)
    uint32_t fiOff = row * flatDim;                           // freeIdx flat 查询窗行
    uint32_t freeRowOff = row * freeStackSize;
    // [v2.7-P1] 只写 j<nm (死写消除, 推导见头注释); j≥nm 位不触碰
    for (uint32_t j = t; j < (uint32_t)nm && j < flatDim; j += ECHO_V2_VF_THREADS) {
        int32_t readIdx = avail + nv - (int32_t)nm + (int32_t)j;   // [v3.0] availEv = avail+nv (P=1 同值)
        int32_t slot;
        if (readIdx >= avail) {
            int32_t fi = readIdx - avail;                 // ∈ [0, fs) ⊆ [0, flatDim) 行界内
            if (fi < 0) fi = 0;                           //   (本函数 P=1 域: flatDim==topkDim = 压缩写窗;
            if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;  // 域内 fs ≤ nm ≤ flatDim 钳位不触发)
            slot = freeIdxGm[fiOff + fi];
        } else {
            if (readIdx < 0) readIdx = 0;                 // 老栈区段, 本 kernel 未写
            if (readIdx >= (int32_t)freeStackSize) readIdx = (int32_t)freeStackSize - 1;
            slot = freeGm[freeRowOff + readIdx];
        }
        rawSlotsGm[rowOff + j] = slot;
    }
}

// ---- Step 4 [v2.7]: lru 尾段追加 + fifo/avail 折叠更新合一 (源本 = HEAD~1
//      OpAllocAppendFifo —— v2.7 逐字, 行循环外提单行化; 件尾 t0/t1 的
//      "全行段循环"随单行化变为每行 t0/t1 各写本行 —— 行间零依赖 ⟹ 语义
//      等价) ----
// [v2.7-P1] **为何不能与 AllocPop 真三合一** (源本依赖链分析平移): AllocAppend
//   需要 rbBase, 而 AllocPop 不需要; 若合并, rbBase 栅栏必须前移 → 一道变
//   两道。**正确形态 = 两件套 + 中间行末 SyncGrid'** (源本的 Step3 SyncGrid
//   语义, 位置不动, 栅栏数不变)。
// **零内部栅栏论证 (源本平移 + v2.9 更新)**: ①rbBase 可见性 = 源本靠 Step3
//   SyncGrid (t0 写 GM → 全员读); v2.9 读源 = counts[3] (kernel-1 MaskEmit
//   t0 写, kernel 边界可见 —— numHitsGm[row] 与 counts[row*8+3] 是同一值的
//   两个落点 (kernel.h :724/:731 同一 t0 双写), 读 counts[3] 与读 numHitsGm
//   语义恒等, 冷路径快路径两写点同值 (occ==0 快路径 countsOut[3]=0 =
//   rbBaseOut[0]=0) ⟹ 无需帧内栅栏; ②avail 的 WAR (FreePersist'/AllocPop'
//   全员读 availOld → 本件 t1 尾写) 被行末 SyncGrid' 排空 (帧内行序:
//   FreePersist'/AllocPop' → 行末栅栏 → 本件 t1 写); ③本件不读 avail。
//   - A 段追加 (源本论证平移): WAW —— A 段 [base, base+admissions) 与散射 K/H 段
//     [0, base) 不重叠 (base = rbBase = totalK+totalH 恰是 K/H 段写满的长度);
//     rawSlots 由位置环的弹栈写 (扫描线程各写本位置首现项的 globalFr 槽位 ——
//     S1 单射不相交)、经行末 SyncGrid' (dcci) 对全员可见;
//     散射→本件之间 lruGm 无读者 (FreePersist' 只碰 freeIdx/free/dth/htd,
//     位置环只碰 curSlots/pos/htd/dth/rawSlots/freeIdx/free)。
//   - [非 spec 尾零数学冗余, 源本平移]: A 段目标恒 < occNew; 尾区
//     [occNew, B] ⊆ 旧零尾 [occOld, B]。spec 路径例外保留尾零循环
//     (specOn 形参, spec 无基准覆盖, 语义按此维护)。
//   - fifo+=2 两次自增合并 / avail 终值恒 ≥ 0 ([v3.0] avail+nv−admissions:
//     admissions ≤ availEv = avail+nv 构造保证)。
// [v2.9 读源差异登记]: rbBase 源本读 rbBaseGm (= numHitsGm+row), 本件读
//   counts[row*8+3] —— 值恒等 (见上 ①), 动机 = 省帧形参 (numHits 段指针;
//   帧参数预算 27 ≤ 28 的必要刀之一; [v2.9.3] wGm 删除后预算 26, 该刀成为
//   余量而非必要)。
// [v3.0 环二] nm → **admissions (去重后实际准入数, ≤ dedup)**: A 段长/occNew/
//   avail 折叠三处全换 (P=1 契约: 全 fresh ⟹ admissions == nm ⟹ 数值恒等);
//   numMissesGm 形参退役 (读源消失 —— admissions 由帧传: 预扫定型的
//   min(dedup, availEv); P=1 = nm)。avail 终值 = availEv − admissions =
//   avail+nv−admissions (nv = counts[2], 对账点 b 的 nv 记账 —— reference ⑥
//   同式; P=1: nv==fs ⟹ = avail+fs−nm 逐字同值)。rawRowOff = row*flatDim
//   (rawSlots flat 行, P=1 同值)。
// [v3.0 环二 对账点 c] **尾零门扩** specOn → specOn || nv>admissions: mtp 过
//   淘汰使 occ_new = base+admissions < occ_old (新尾低于旧零尾, "新尾 ⊆ 旧
//   零尾"数学冗余失效 —— reference ⑥ 全宽尾零的兑现); 钳位取 nv>admissions
//   (occ_new < occ ⟺ nv > admissions+hits 的保守超集: hits 摊薄时写 0 覆盖 0
//   无害)。P=1: nv ≤ fs ≤ nm = admissions ⟹ 门恒假 ⟹ 零行为。
__simt_callee__ __aicore__ inline void OpAllocAppend2(
    uint32_t row, uint32_t B, uint32_t flatDim, uint32_t specOn, uint32_t admissions,
    __gm__ int32_t* lruGm, __gm__ int32_t* rawSlotsGm, __gm__ int32_t* countsGm,
    __gm__ int32_t* fifoGm, __gm__ int32_t* availGm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t lruPitch = ECHO_LRU_ROW_PITCH(B);   // [v2.9.3] lru 行距对齐化 (原 priCols=B+1)
    uint32_t admU = admissions;                  // [v3.0] 实际准入数 (帧传; ≤ availEv 构造保证)
    int32_t nv = countsGm[row * 8u + 2u];        // [v3.0] 实际淘汰数 (avail 折叠 + 尾零门; P=1 == fs)
    uint32_t base = (uint32_t)countsGm[row * 8u + 3];   // rbBase (源本 t0 写经栅栏可见; v2.9 = counts[3], kernel 边界可见, 见头注释 ①)
    uint32_t lruRowOff = row * lruPitch;
    uint32_t rawRowOff = row * flatDim;                 // [v3.0] rawSlots flat 行距 (P=1 = row*topkDim)
    // A 段追加 (源本逐位): [base, base+admU) 与 K/H 段 [0, base) 不重叠;
    //   rawSlots 只读 [0, admU) (发射环只写准入项的 globalFr < admissions)。
    for (uint32_t j = t; j < admU; j += ECHO_V2_VF_THREADS) {
        int32_t a = rawSlotsGm[rawRowOff + j];
        int32_t ac = a < 0 ? 0 : (a > (int32_t)B ? (int32_t)B : a);   // padding 索引防御性钳位, 行为对齐旧 Rebuild
        lruGm[lruRowOff + base + j] = ac;
    }
    // 尾零 [occNew, B]: spec 路径 (avail 动态增 → 残留旧值) + [v3.0 对账点 c]
    //   过淘汰路径 (新尾低于旧零尾)。垫区 [B+1, B+8) 永不被数据路径写 (tiling.h
    //   ECHO_LRU_ROW_PAD 契约) ⟹ 恒 0, 与 reference 的全宽尾零逐位等值。
    if (specOn != 0u || nv > (int32_t)admissions) {
        uint32_t occNew = base + admU;
        for (uint32_t p = occNew + t; p <= B; p += ECHO_V2_VF_THREADS) lruGm[lruRowOff + p] = 0;
    }
    // 件尾 (源本 OpFifoAvailUpdate 逐位, 无栅栏——论证见头注释; 源本的
    //   "t0/t1 各扫全行段" 循环随单行化为每行各写本行):
    if (t == 0u) {
        fifoGm[row] = fifoGm[row] + 2;   // [v2] protect(f) 与 alloc(f+1) 两次自增合并
    } else if (t == 1u) {
        // [P4→v3.0] avail 终值 = availEv − admissions = avail+nv−admissions,
        //   恒 ≥ 0 (admissions ≤ availEv 构造保证); 过淘汰的 freed-unused 留在
        //   栈内 [avail, avail+nv−admissions) = "freed-unused 入 free 栈, 状态
        //   自洽" (规格 §4 / reference ③) 的兑现点。
        availGm[row] = availGm[row] + nv - (int32_t)admissions;
    }
}

// ---- [v3.0 环二] 过淘汰 freed-unused 的 dth 失效补写 (reference ③⑥ 对账点;
//      帧行序: 位置环之后、行末栅栏之前 —— admissions 此时已定型) ----
// 语义: nv−admissions > 0 的 freeIdx 真段条目 = freed-unused (逐出但未被
//   再准入, 留在 free 栈 [avail, avail+nv−admissions)) —— reference 对全部
//   victims 写 dth[slot]=I32_MAX, 其中被再准入的槽由发射环的 Emit
//   dth[clamp(aslot)]=mpos 覆写 (popped 真段 = [nv−admissions, nv)), 残段
//   [0, nv−admissions) 无人写 ⟹ 本件补 I32_MAX (状态自洽: 空闲槽 dth =
//   I32_MAX 不变量)。OpFreePersist2 的死写判别界 (fs−nm ≤ 0 恒不写) 不能
//   提前取 admissions (位置环未定型) ⟹ 保持判别式逐字 + 本件事后补 ——
//   P=1: nv ≤ fs ≤ nm = admissions ⟹ unused ≤ 0 恒早退, 零行为 (G0 逐字
//   恒等的取法)。
// htd[old_tok] 失效不受影响 (FreePersist 对 j<nv 无条件做, 先于发射环读
//   pre-emit dth 取正确旧 token)。读源 freeIdx = 壳 MTE3 写 (P7-A 裸通);
//   dth 写无 kernel 内后续读者。防御钳位: nv 毒化 (I32_MAX) 时壳侧同款
//   钳到 [0, flatDim]; slot 钳位照 OpFreePersist2 风格。
__simt_callee__ __aicore__ inline void OpFreeUnusedDth2(
    uint32_t row, uint32_t flatDim, uint32_t B, uint32_t admissions,
    __gm__ int32_t* freeIdxGm, __gm__ int32_t* countsGm, __gm__ int32_t* dthGm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    int32_t nv = countsGm[row * 8u + 2u];   // 实际淘汰数 (P=1 == fs)
    if (nv < 0) nv = 0;
    if (nv > (int32_t)flatDim) nv = (int32_t)flatDim;
    int32_t unused = nv - (int32_t)admissions;   // freed-unused 数 (P=1 恒 ≤ 0)
    if (unused <= 0) return;   // uniform 早退 (nv/admissions 皆行级一致量, 无发散)
    uint32_t fiOff = row * flatDim;
    uint32_t dthRowOff = row * (B + 1u);
    for (uint32_t j = t; j < (uint32_t)unused; j += ECHO_V2_VF_THREADS) {
        int32_t slot = freeIdxGm[fiOff + j];
        int32_t s = slot < 0 ? 0 : (slot > (int32_t)B ? (int32_t)B : slot);
        dthGm[dthRowOff + s] = ECHO_V2_I32_MAX;
    }
}

// ---------------------------------------------------------------------------
// [v3.1 β-2 期 0 前置 2026-11-13] **k2 输入/输出/不变量契约提取表 (逐字段)**
//   —— β-2 k2 手术 (docs/v31_beta2_k2_spec.md §4: 期 1 = MergeAdmit' 单
//   callee 替换 Elect'/B1/Admit'/B2/Patch' 五件 + compare.py reference ④⑤⑥
//   翻新) 的命门前置。形态 = β-1 方法论复用 (kernel.h OpHitMiss 契约表,
//   git ecc94fe 前置块): 新机制必须逐字段产出相同输出 (规格点名的翻新点
//   除外, 见 C 各条), 本表 = 期 1 施工判据 + plugin/launch/帧参数零触碰面
//   的单点依据 (无第二信息源)。提取 = 精读本 TU 全链 (壳段推进 / 帧 27 参
//   / 三岔 callee 链 / Emit·Patch·CompactTail·AllocAppend) 与 compare.py
//   golden 侧 (reference / audit / 输出键) 交叉核对。**规格点名的五个提取
//   面: 壳段推进 (B2) / 帧 27 参 (B5) / 三岔消费者 (C8) / 尾填契约 (A7) /
//   弹栈序 (C2)。**
//
// A. 输出面 (k2 全部写者; 逐字段: 写什么 / 值域 / 谁读):
//   A1. lruGm [row·(B+8) 行距, 数据区 +B): Scatter' K 段 [0,totalK) ←
//       survUB (幸存者旧序) + H 段 [totalK, rbBase) ← hitUB (旧位置序);
//       AllocAppend' A 段 [rbBase, rbBase+admissions) ← clamp(rawSlots[j])
//       + 尾零 [occNew, B] ← 0 (门 = specOn || nv>admissions, occNew =
//       rbBase+admissions)。尾区 [rbBase,B) 零写 (β-2 期 0b 自拷贝退役;
//       终态由不变量 C7 承担)。垫区 [B+1,B+8) 数据路径永不写 (仅
//       reset/init 全宽 [0,PITCH) 零覆盖)。读者: 本 kernel 壳 compress
//       CopyIn (MTE 全行, GatherMask src) / 下一 invocation k1 MaskEmit
//       phase A staging [0,occ) / golden 全宽逐位 (lru 全宽含尾零)。
//   A2. htdGm [row·maxModelLenP1 + clamp(tok)]: FreePersist' htd[old_tok]
//       = I32_MAX (j<nv, old_tok = pre-emit dth 读, miss token 不重叠);
//       Emit' htd[tok] = aslot (准入项)。**[v3.1 β-2 期 1 落地] Patch'
//       marker 洗写退役; k2 侧 htd 读者全消失 (Admit' hval/Patch' patch 读
//       随五件置换删除) ⟹ 本 TU 对 htd = 纯写者 (维护写义务 = golden 断言
//       族, v3.2 spec §7 案 a "期 1/2 强制保留写"; 退役/物化 fork = 期 3
//       裁决, ECHO_V2_WS_NO_HTD A/B 旋钮预注册)**。溢出 miss token 零写
//       (读相时 htd 恒 I32_MAX 的不变量 ⟹ 不写即终态, C5)。终态值域 =
//       槽位 [0,B] ∪ {I32_MAX} (marker 域退役, C10 期 1 形态)。读者 =
//       golden 断言 (双向编址) + 下一 invocation 的设备外消费者 (未定)。
//   A3. dthGm [row·(B+1) + clamp(aslot)]: Emit' = tok (**准入无条件写**,
//       [v2.5-P3'] FreePersist' 死写判别的依赖); FreeUnusedDth' =
//       I32_MAX (freed-unused 残段 freeIdx[0, nv−admissions));
//       FreePersist' 的 I32_MAX 死写分支 (j < fs−nm) fs≤nm 恒不执行
//       (判别式逐字保留)。读者: k0 (sortedBuffer 视图源, dth = 唯一真
//       状态) / k1 MaskEmit spec 槽判据 / golden。
//   A4. freeGm [row·freeStackSize + clamp(availOld+j)] = freeIdx[j]
//       (j<nv, FreePersist' 推栈持久化): 读者 = 本帧弹栈老栈段 (Admit'/
//       AllocPop'/MissScan' 的 readIdx<availOld 分支 —— 本 kernel 不写
//       [0,availOld), 无 RAW) + 下一 invocation。
//   A5. availGm[row] = availOld+nv−admissions (AllocAppend' t1, 恒 ≥0:
//       admissions ≤ availEv 构造保证; freed-unused 留栈 [availOld,
//       availEv−admissions)) / fifoGm[row] += 2 (t0, protect+alloc 两次
//       自增合并)。读者: golden + 下一 invocation (fs 计算的 avail 读)。
//   A6. curSlotsGm [row·flatDim + flat]: Emit' = aslot (准入位) / Patch'
//       = hval≤B 的首现槽位 (**重复项 patch = 各位置同槽输出契约**)。
//       溢出位保持 k1 的 I32_MAX (溢出语义的载体)。读者: golden 逐位
//       (current_slots 输出键)。
//   A7. **compact 三件 (输出键, 尾填契约)**: missCountGm[row] =
//       admissions (CompactTail' t0); missTokens/missSlotsGm [row·flatDim
//       + rank] = (tok, aslot), rank ∈ [0, admissions) = 准入项 —— **与
//       rawSlots/dedup rank 同序 = flat 序首现秩 = reference i_admit 推进
//       序** (期 1 A 形态换 token 升序秩 ⟹ reference ④ 同步翻新, 字段/
//       值域不变); [admissions, flatDim) **每步全清 -1** (compare.py audit
//       的 -777 输出污染契约 —— 增量清残留污染值挂 golden, 全清是硬要求;
//       写量 = (flatDim−admissions)×2 词/行, 诚实登记交 G3)。compact 行基
//       = row·flatDim (与 curSlots 展平 [requests·P, topk] 的 request 段基
//       同值, 发射寻址零新偏移)。
//   A8. rawSlotsGm [row·flatDim + rank] = aslot (发射线程各写本项, rank <
//       admissions): 读者 = AllocAppend' A 段 strided 读 (行末 SyncGrid'
//       收口跨线程 GM RAW, C9)。[admissions, flatDim) 不写 (v2.7-P1 死写
//       消除 + workspace 污染哨兵保留)。
//   A9. freeIdxGm [row·flatDim, +topkDim): 壳 compress MTE3 终值写
//       (route0 victim 压缩 + [victims,fsClamp) padding B+1+(j−totalCand)
//       + [fsClamp,topkDim) 尾零); 行尾 [topkDim,flatDim) 残留旧值 (全链
//       消费者只读 [0,nv) ⊆ [0,topkDim), 对账点 b 后不触 padding/尾段)。
//       读者: FreePersist' / FreeUnusedDth' / Admit' / AllocPop' /
//       MissScan' (弹栈新段 + 失效链)。
//   A10. wsMissRankGm [row·flatDim + q]: 写者 = **[v3.1 β-2 期 1 落地]
//        k1-ws 顺产的 missPos 有序清单** [B-接口假设: q ∈ [0,nm) = 本行
//        全部 miss 出现位 flat, (token,flat) 字典序, **含重复出现位** (重复
//        项 curSlots patch 的数据源) —— 接口对齐轮核对, 完整定义以 k1-ws
//        agent 产出为准 (echo_lru_kernel.h 侧, 本轮零触碰); Elect' 趟③
//        写者已退役] / 串行回退 t0 (rank 用, P=1 域) —— **帧行三岔互斥**
//        (同一行永不双路) + 跨 invocation 无读者依赖 (每行先写后读, k1 边界
//        可见)。读者 = MergeAdmit' 趟①/趟② (清单) / 串行发射段。段与四镜像
//        义务零新增 (A10 契约点: spec §1 A 行 "载体复用 wsMissRank 段,
//        读者形状不变")。
//   A11. UB 三段 ([v3.2.2 merge 面 v2] 起: ubBase = scan [0,128) / surv /
//        hit; 帧私有, 不落 GM): 壳 GatherMask 写 surv/hit → Scatter' 读
//        (P7-B 裸形态, 不入队不出队); scanUb = warpTotals 中转 (MergeAdmit'
//        扫描 / P=1 MissScan' 双·四缓冲 (r&1) 轮转; 同行复用隔 ≥1 道栅栏,
//        帧行隔 ≥1 道 = 行末 SyncGrid' 【v3.2.2 起恰为 1 道, 源本论证下
//        界精确满足】)。**[墓碑]** bnd [128,640) 段已随边界直读退役
//        (段界边界中转的通信需求消失, 布局见 ECHO_V2_SCAN_TOTAL 墓碑)。
//   不写面 (期 1 须保持零写): tiling / masks / counts / handoff /
//   numMisses / freeSize / pos (全 k1 写 k2 只读) / fresh (k1 专属) /
//   wsCumsum·pushCount·numHits 段 (推进照做, 值不读不写)。
//
// B. 输入面 (逐字段: 值源 / 可见性):
//   B1. tiling (壳 GM 直读, 与 k1 同缓冲值恒等): R=numRequests / numTokens
//       / B=topkBufferB / topkDim / maxModelLenP1 / freeStackSize /
//       rowsPerCore / tailRows / specEnabled / specPositions (flatDim 与
//       帧 bit2 的源)。
//   B2. **壳段推进** (o 累计, 逐字镜像 kernel.h Init —— **四镜像同步义务:
//       kernel.h Init / launch.h workspace 布局 / compare.py / 本壳**,
//       改任一段 = 四处同步): wsCumsum R·(B+1) / pushCount R / numHits R /
//       numMisses R / freeIdx numTokens·topkDim / freeSize R / rawSlots
//       numTokens·topkDim / wsMissRank numTokens·topkDim / (32B 对齐后)
//       masks R·3·ceil(B/32) / counts R·8 / handoff blockNum·2 (末段不
//       推进; [ECHO_PERF_STEP] 打点区本 TU 零打点不推进)。
//   B3. k1 边界可见的行级一致量 (帧体 GM 读 —— "帧体零 GM 读"纪律的登记
//       偏差, 全 uniform 无发散): availGm[row] (availOld, 写点 =
//       AllocAppend' t1 在行末栅栏后) / counts[row·8+2] (nv, 帧钳
//       [0,flatDim]) / numMissesGm[row] (nm, 帧钳 ≥0; P>1 missPos 清单长度
//       [B-接口假设: k1-ws 契约 nm = 原始 miss 计数 = 清单条目数]) /
//       freeSizeGm[row] (fs, FreePersist' 读)。
//       帧内派生: availEv = availOld+nv (淘汰推栈后栈顶, reference ③)。
//   B4. 数据输入: posGm (tok: MergeAdmit' 趟①/趟② / Serial') / wsMissRankGm
//       (missPos 有序清单, k1 边界可见 [B-接口假设]) / curSlotsGm
//       (**[v3.1 β-2 期 1] P>1 链读者退役** —— miss 信息已在清单里, spec §1
//       "A 形态下 k2 趟①连 curSlots 都不读"; P=1/串行路径的 miss 判据读
//       不变) / htdGm (**P>1 链零读者** —— Admit' hval/Patch' patch 读
//       退役, A2) / dthGm
//       (FreePersist' old_tok) / freeGm (老栈弹段) / masks + counts (壳
//       compress 标量读 [0]/[1]/[2]/[4]/[5] + 毒化钳位) / handoff (壳
//       flags 打包 + 全冷门控) / lru 行 (壳 CopyIn MTE 直读 —— 期 0b 后
//       k2 内 lru 的唯一读者; 行距 B+8 对齐 = MTE 整窗合法前提)。
//   B5. **帧 27 参** (预算 27 ≤ 同事先例 27 / 任务口径 28): 18 __gm__ 指针
//       (lru/dth/htd/free/avail/fifo/pos/curSlots/missCount/missTokens/
//       missSlots/numMisses/freeSize/freeIdx/rawSlots/wsMissRank/counts/
//       wsBase=ws 基址, SyncGridEntire2 的 dcci 实参) + 1 __ubuf__ 指针
//       (ubBase 三段复用 [v3.2.2 merge 面 v2] 起: scan/surv/hit; bnd 段
//       已随边界直读退役) + 8 标量 (rowStart/rowEnd/B/topkDim/
//       maxModelLenP1/freeStackSize/specPositions/flags)。flags 位域:
//       bit0=needFree (handoff) / bit1=coldSkip (帧整帧早退) / bit2=specOn
//       (tiling)。帧内派生: effTopk=min(topkDim,B) / flatDim=P·topkDim /
//       rowCount / r。**期 1 A 形态零新增形参 (missPos 复用 wsMissRank
//       段 ⟹ plugin/launch 零触碰)。**
//
// C. 等价性不变量 (期 1 MergeAdmit' 的正确性根基; 逐条引规格 §2 处置行):
//   C1. admissions = min(dedup, availEv) (溢出钳位, reference ⑤; 期 1
//       "先到先得" → "最小 token 先得" = reference ⑤ 翻新点, 设备侧公式
//       不变)。
//   C2. **弹栈序不可改** (规格 §2: S1 低位前向弹栈公式不变, 不可改栈顶
//       下探序): stackIndex = anchor+rank, anchor = availEv−admissions;
//       stackIndex ≥ availOld → freeIdx[stackIndex−availOld] (新段 ∈
//       [nv−admissions, nv)), else → free[stackIndex] (老栈); rank 单射
//       ⟹ stackIndex 单射 ⟹ aslot 槽互异 (发射写并发安全)。P=1/串行 =
//       同一公式的两种分发 (MissScan'/AllocPop')。
//   C3. Emit 五写 + rawSlots 写 (每准入项, 发射线程): htd[tok]=aslot /
//       dth[clamp(aslot)]=tok (无条件) / curSlots[flat]=aslot /
//       missTokens[rank]=tok / missSlots[rank]=aslot / rawSlots[rank]=
//       aslot。
//   C4. 重复项: curSlots patch 指首现槽位 (A6 契约); compact/rawSlots/dth
//       零写 (首现已记账, 其槽位由首现 Emit 写)。
//   C5. 溢出首现 (rank ≥ admissions): 输出零写, curSlots 保持 I32_MAX;
//       现行 = htd 留 marker 由 Patch' 洗回 I32_MAX; **[v3.1 β-2 期 1 已
//       落地] htd 不写即终态** (marker 域退役; 溢出域 = cold mtp≥3, golden
//       差异面随 reference ⑤ 对齐)。
//   C6. dth 覆写完备性 (C3 无条件写的集合论证): popped 段 freeIdx
//       [nv−admissions, nv) 每槽恰被一个准入 Emit 覆写; freed-unused 残段
//       [0, nv−admissions) 由 FreeUnusedDth' 补 I32_MAX (空闲槽 dth =
//       I32_MAX 不变量); FreePersist' 的 htd[old_tok] 失效对 j<nv 无条件
//       (先于发射, 读 pre-emit dth 取正确旧 token)。
//   C7. lru 终态序 = K + H + A + 尾零 (C1-C6 的聚合); 非门路径 (非 spec 且
//       nv≤admissions) 新尾 ⊆ 旧零尾数学冗余 (init/reset 全宽零基 ——
//       尾区零写的根基)。
//   C8. **三岔消费者** (分派条件全 uniform, 帧行循环无发散): topkDim >
//       4·VF_THREADS → 串行回退 (AllocPop' + Serial', P=1 域; P>1×此形状
//       = 出支持域响亮失败); else specPositions>1 → P>1 链 (nmU>0 门:
//       nm==0 跳整链 = 空链终态恒等; **[v3.1 β-2 期 1 已落地] MergeAdmit'
//       (单 callee, 返回 admissions)**); else → P=1 MissScan' (G0 恒等
//       路径)。三岔汇合 =
//       CompactTail' → FreeUnusedDth' → 行末 SyncGrid' → AllocAppend'。
//       **P=1 + 串行 = G0 生命线, 期 1 零触碰** (mtp=0 golden 逐字段恒等
//       的自证锚)。
//   C9. 栅栏几何: P>1 = 5 道/行 (B1/B2/行末 dcci ×3 + Elect' 趟② / Admit'
//       扫描纯 ×2 —— 旧链形态, 已退役); [v3.1 β-2 期 1 已落地] 3 道/行
//       (MergeAdmit' 2 纯 + 行末 dcci, 规格 §2 栅栏账); **[v3.2.2 merge 面
//       v2 已落地] 2 道/行 = MergeAdmit' 1 纯 (扫描; 段界边界栅栏随 bndUb
//       退役) + 行末 dcci**;
//       P=1 = 2 道 (MissScan' 扫描 1 纯 + 行末 dcci); 串行 = 2 道 dcci
//       (Serial' 内部 + 行末)。**行末 SyncGrid' 职责 = rawSlots 写 →
//       AllocAppend' 读 (块内跨线程 GM RAW) + availOld 读 → t1 写 (WAR),
//       P=1 共路面 ⟹ 期 1 保级** (退役 = 期 2 结构级刀, G0 A/B 硬门)。
//   C10. htd 值域 (marker 时代): 槽位 [0,B] / marker = flat+(B+2) (flat ∈
//        [0,flatDim)) / I32_MAX 三域互斥 (B+1 空洞防御间隔) —— **[已落地]
//        marker 域退役后 = 槽位 ∪ {I32_MAX}**。
//   C11. numMisses = 原始 miss 计数 (跨位置不去重, fs 政策 v1 口径,
//        reference ②) —— 期 1 A 形态语义不变 (清单长度)。
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// [v3.2.2 merge 面 v2 2026-11-17 / v3.2.1-d4 rank 域写流合并 2026-11-17] 组头
//   准入弹栈+发射单槽件 (MergePopEmit2) —— OpMissMergeAdmit2 趟② 的公共发射
//   体: 4 槽手工展开 (槽值寄存器驻留的载体, 无局部数组硬纪律) 共享一份
//   pop/Emit 语义, 防多副本漂移 (MissScan' 4 元素路径的 p0..p3 重复发射块
//   是 P=1 零触碰域的既有形态, 不动它; 本件 = merge 侧的单源化)。逻辑 =
//   [β-2 期 1] OpMissMergeAdmit2 趟② 内联段逐字提取 (S1 弹栈 + rawSlots +
//   MissScanUpdateEmit2), 产出面契约 C1-C5 逐字段不变; 返回 aslot 供调用方
//   组内重复项直通写 (curSlot 链)。
// [v3.2.1-d4 发射体自持化]: compact 双写 (missTokens/missSlots) 从 GM 逐词
//   标量写 → **rank < W = UB staging 写** (行末壳 MTE 突发的数据源; rank ≥ W
//   = GM 直写双路径 —— 支持域 admissions 可越 CAP (≤ freeStackSize=6144 >
//   4096), 双路径值等价, golden 域 (admissions ≤ 2048) 恒走 staging)。⟹ 本件
//   不再调 MissScanUpdateEmit2 (其 GM compact 写与本件 staging 路径分流;
//   MissScanUpdateEmit2 保持 P=1/串行侧单源零触碰)。**五写同步义务**: htd/
//   dth/curSlots 三写的钳位与无条件性 = MissScanUpdateEmit2 逐字复制
//   ([v2.5-P3'] OpFreePersist2 死写判别依赖 dth 无条件性; 两份必须同步改
//   —— 本件头注释 + MissScanUpdateEmit2 头注释双向指针)。W=0 (staging 旁
//   路: P=1 域 / rpc 预算 OFF) ⟹ rank < 0 恒假 ⟹ 全走 GM 直写 = 本刀前
//   逐字恒等。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline int32_t MergePopEmit2(
    int32_t flat, int32_t tok, int32_t rank, int32_t anchor, int32_t availOld,
    uint32_t flatDim, uint32_t freeStackSize, uint32_t B, uint32_t maxModelLenP1,
    uint32_t rowOff, uint32_t fiOff, uint32_t rawRowOff, uint32_t freeRowOff,
    uint32_t htdRowOff, uint32_t dthRowOff,
    __gm__ int32_t* curSlotsGm, __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* rawSlotsGm, __gm__ int32_t* htdGm, __gm__ int32_t* dthGm,
    __gm__ int32_t* freeIdxGm, __gm__ int32_t* freeGm,
    __ubuf__ int32_t* stgTokRow, __ubuf__ int32_t* stgSlotRow, uint32_t W) {
    // 准入: S1 弹栈 (stackIndex 单射 → aslot 槽互异) + rawSlots + Emit 全语义
    //   (防御性钳位照源本 S1/OpAllocPop2 逐字 —— 毒化/脏状态下界内)。
    int32_t stackIndex = anchor + rank;
    int32_t aslot;
    if (stackIndex >= availOld) {
        int32_t fi = stackIndex - availOld;    // ∈ [nv−admissions, nv) 域内
        if (fi < 0) fi = 0;
        if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
        aslot = freeIdxGm[fiOff + fi];
    } else {
        if (stackIndex < 0) stackIndex = 0;    // 老栈区段, 本 kernel 未写
        if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
        aslot = freeGm[freeRowOff + stackIndex];
    }
    rawSlotsGm[rawRowOff + (uint32_t)rank] = aslot;
    // ---- Emit 三写 (htd/dth/curSlots) = MissScanUpdateEmit2 逐字 (五写同步
    //      义务, 见头注释; 地址唯一性论证 = MissScanUpdateEmit2 同注释) ----
    int32_t mposSafe = tok < 0 ? 0 : (tok > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : tok);
    htdGm[htdRowOff + mposSafe] = aslot;
    int32_t s = aslot < 0 ? 0 : (aslot > (int32_t)B ? (int32_t)B : aslot);
    // ⚠ [v2.5-P3'] OpFreePersist 的 dth 死写跳过依赖本行的无条件性 (推导 =
    //   OpFreePersist2 头注释; 每准入必写 dth[clamp(aslot)] —— 溢出组不进
    //   本函数, 残段由 OpFreeUnusedDth2 补写)。
    dthGm[dthRowOff + s] = tok;
    curSlotsGm[rowOff + (uint32_t)flat] = aslot;   // [P2] 准入槽位顺手写回
    // ---- compact 双写: rank 域分流 (rank < W = staging【壳 MTE 突发源】/
    //      rank ≥ W = GM 直写【双路径, 值等价】; rank 序 = token 升序秩,
    //      C3 不变) ----
    if ((uint32_t)rank < W) {
        stgTokRow[rank] = tok;
        stgSlotRow[rank] = aslot;
    } else {
        missTokensGm[rowOff + (uint32_t)rank] = tok;
        missSlotsGm[rowOff + (uint32_t)rank] = aslot;
    }
    return aslot;
}

// ---- [v3.1 β-2 期 1 2026-11-13 / v3.2.2 merge 面 v2 2026-11-17] miss 链
//      五件合一 (OpMissMergeAdmit2 = MergeAdmit', 每请求一次, **missPos 清单
//      域 [0, nm)**; 整体替换 Elect'/B1/Admit'/B2/Patch' 五件 —— docs/
//      v31_beta2_k2_spec.md §2 处置表 + §4 期 1, v3.2 spec docs/
//      echo_v32_ub_workset_spec.md §11 期 2 承接; 旧三 callee (原子选举/扫描
//      准入/patch 洗 marker) 的实现与论证存档 = 本 commit 的父链;
//      **[v3.2.2 merge 面 v2] = 44 线 k2 消融终局的 merge 11.42 μs 唯一 ≥10
//      大头收口: 栅栏 2→1 + 清单单读化 (趟② GM 重走整体退役) —— [β-2 期 1]
//      的 bndUb 中转 + 两遍重走形态存档 = 本 commit 的父链**) ----
// [输入契约 (A 形态, [B-接口假设] —— 接口对齐轮核对, 完整定义以 k1-ws
//   agent 产出为准)]: wsMissRankGm[rowOff + q], q ∈ [0, nm) = 本行**全部**
//   miss 出现位的 flat 下标, 按 (token, flat) 字典序 —— token 升序的连续
//   组段 (组 = 同 token 相邻段, spec §6.3), 组内 flat 升序 stable (组内次序
//   无消费者, spec §1 契约细则); nm = numMissesGm[row] (fs 政策 v1 原始
//   口径, A10/C11 —— 清单**含重复出现位**, 是重复项 curSlots patch 的数据
//   源)。写者 = k1-ws (v3.2 B1 的 missPos 顺产, kernel 边界可见)。
//   **有序输入契约** (β-1 C5 同款声明句式): 无序输入 = 契约外, 结果未定义
//   (golden P>1 路径唯一形态 = --sorted-topk, owner 拍板项)。
// 机制 v2 (v3.2.2 merge 面 v2; [β-2 期 1] 原文形态 "趟① 顺序扫+组头计数+
//   段界边界 UB 写 → 2 纯栅栏 → 趟② 重走发射" 的 bndUb 中转 + 两遍重走
//   已被本刀替换 —— 形态存档 = 本 commit 父链):
//   边界直读 (栅栏 1 + bndUb 退役的根基): 本窗首条目的组头性 = "tok ≠ 前窗
//     末条目 tok" —— 连续段映射下前窗末条目 = 物理地址 qBase−1 (本窗首条
//     目的 GM 前驱, k1 边界可见) ⟹ **直接 GM 读**取代 bndUb UB 中转 + 纯
//     syncthreads (段界信息本就在已知地址上, 跨线程 UB RAW 通信需求不存
//     在)。代价 = 每非空窗线程 ≤2 次 L2 热读 (前窗末条目与 t−1 窗共享
//     cache 行) vs 一道全块栅栏 + 512 词 UB 写 + 512 词 UB 读 —— O2 栅栏
//     经济学 (t512 每道千 cyc 级, 且栅栏等最慢线程的等待不可消) 联合判读
//     为净省; t==0 ⟹ 清单位 0 恒组头 (旧版 db=1 哨兵的等价面); 毒化边界
//     条目非参与 ⟹ bndHave=0 ⟹ 首参与条目按组头 (确定性 + 界内, 见防御
//     钳位域)。**组跨段界的全部语义不变** (spec §6.3): 有序契约下同 token
//     恒连续段 ⟹ 值相等当且仅当跨段界同组 —— 只是判别值的来源从 UB 中转
//     换成 GM 前驱直读。
//   趟① (逐 chunk 4 槽): 线程 t 认领清单**连续段** [t·W2, wEnd) (连续段
//     映射 —— 旧 Admit' 同款, (线程, 段内) 字典序 = 清单序 = token 升序 ⟹
//     块扫描前缀 = 组头序) 守卫加载 (q < wEnd + flat ∈ [0, flatDim) 毒化
//     钳位, 与趟② 同谓词) + 组头链计数 (d = tok − prevTok ≠ 0, §7.6.3 差值
//     形态本体; 链种子 = 边界直读) + **槽值 (flat, tok) 寄存器驻留**。
//     chunks = ceil(W2/4): chunks == 1 (W2 ≤ 4 ⟺ nm ≤ 2048 = 六场景 golden
//     全域 —— full_75/warm_75 mtp=3 nm=2048 恰 4 槽、full_90 nm=820 = 2
//     槽、mtp=1 nm=1024 = 2 槽; mtp=0 走 MissScan' 三岔不进本函数) ⟹ 驻留
//     跨栅栏存活; chunks > 1 (nm > 2048: 毒化钳位域/mtp=8 未来域, golden
//     不达) ⟹ 驻留逐 chunk 覆写 (趟② 逐 chunk GM 重读)。
//   栅栏 (本函数**唯一**, PackedBlockScan2 内部纯): cnt (本窗组头数, 含首
//     条目组头性) → excl (本窗前全部组头数) + grand = **dedup** (= unique
//     miss token 数, reference np.unique 口径); admissions = min(dedup,
//     availEv) (溢出钳位 C1, reference ⑤); anchor = availEv − admissions
//     (S1 弹栈段基, C2 不可改栈顶下探序)。
//   趟② (发射, 与趟① 同构的 chunk 循环): chunks == 1 ⟹ 槽值全部来自驻留
//     寄存器, **零 GM 重读** (旧版趟② 的整遍清单+pos 重走【~2 μs/
//     invocation 估】与第二条组头判别链消失); chunks > 1 ⟹ 逐 chunk GM
//     重读 + 判别链重算 (谓词重算免寄存器保存 —— 旧 Admit' 发射趟同款取
//     舍)。逐槽: 组头 ⟹ rank = excl + run (**token 升序秩** = 翻新后
//     reference i_admit 推进序, spec §5 ④; 旧链 = flat 序首现秩 —— golden
//     合璧依赖 compare.py reference_echo_mtp ④⑤⑥ 翻新, k1-ws agent 领域,
//     本 TU compare 零触碰), rank < admissions ⟹ MergePopEmit2 (S1 弹栈 +
//     Emit 全语义: MissScanUpdateEmit2 三路共源 htd/dth/curSlots[flat]/
//     compact/rawSlots, C3 逐字段) + curSlot = aslot; 溢出组 (rank ≥
//     admissions): curSlot = I32_MAX 哨兵 ⟹ 重复项直写守卫假 = 输出零写
//     (C5; curSlots 保持 k1 的 I32_MAX; htd 不写即终态, A2/C10)。
//     **组内全出现位 curSlots 直通写** (curSlot 寄存器): 组头后同 token 重
//     复项 (含越窗延伸段) 由**同线程**写 curSlots[flat] = curSlot —— 组头
//     与重复项同点发射, 跨线程 GM RAW 不存在 ⟹ Patch'/B2 整体退役 (spec
//     §2 处置表)。**seenHead 前的重复项零写** = 旧版 "趟② 从 h 起步" 的
//     等价面: 前置重复项 = 前窗末组的延续, 归前窗线程的越窗延伸 (写者唯一
//     性保持)。
//   越窗延伸: 逐字随迁 ([wEnd, nm) 同 token 直写, d = tok − curTok ≠ 0 即
//     停; 次组头归次线程的判别链, 无重叠无缝隙: 组尾 = 清单下一组头位 =
//     次线程的首组头或更后); 同 token 出现位 ≤ P (行内 token 互异数据契约
//     ⟹ 每 token 至多 P 个出现位) ⟹ 延伸 ≤ P−1 条目。溢出末组跳过延伸
//     (延伸项保持 I32_MAX = 溢出语义, 免空走读); seenHead == 0 (本窗无组
//     头, 旧版 h == nm 哨兵) ⟹ 无末组 ⟹ 无延伸 (本窗整体延续归前窗线程的
//     延伸)。
//   [趟② 判别等价性 (rank 一致性的根基)]: 趟② 的组头判别 = 与趟① 计数
//     **同一函数作用于同一值序列** (prevTok 链从边界直读种子重启; GM 值跨
//     两趟稳定 —— wsMissRank/pos 的写者全在 k1 侧, 本 kernel 零写) ⟹ 逐槽
//     组头判定逐位一致 ⟹ run 与 cnt 同源、rank = excl + run 与旧版 (excl +
//     重走 run) 严格同值; 组内 prevTok 链与 curTok 在首个组头后恒等 (归纳:
//     每参与槽要么 dup (prevTok = curTok) 要么 head (两者同置 tok)) ⟹
//     dup 判别与旧版 dq == 0 逐位等价。
// [读量账 v2 (vs [β-2 期 1] 版)]: 趟① nm×(清单+pos) **单读** + 边界直读 ≤
//   512×2 次 (L2 热, 与 t−1 窗末共享 cache 行) + 每线程 ≤2 词延伸探针 ——
//   旧版趟② 的整遍清单+pos 重走 (L2 热, ~2 μs/invocation 估) 与第二条组头
//   判别链消失 (chunks==1 = golden 全域零重读; chunks>1 = 毒化/未来域保语
//   义的 GM 重读)。vs 旧链三 pass 的 8192 次 curSlots 重读 + nm 次 htd 随机
//   读 + 2048 低竞争 atomic 全部消失 ([β-2 期 1] 对账件随迁)。
// [同步域账 v2] scanUb 复用 [0, warpCount) (warpTotals; PackedBlockScan2 的
//   全员抵达契约) —— bndUb 段 [128,640) 与纯栅栏 1 已随边界直读退役 (本
//   函数唯一栅栏 = PackedBlockScan2 内部, warpTotals 跨 warp 前缀 = 唯一跨
//   线程依赖)。warpTotals 帧行复用: 行 r 的 grand 读与行 r+1 的 lane31 写
//   之间隔行末 SyncGrid' **恰 1 道** (源本论证要求 ≥1 道 ✓ —— 旧版 "≥2
//   道" 的富余随栅栏 1 退役, 现在精确满足下界; sync 消融旋钮
//   (ECHO_V2_ABLATE=sync) 下该论证降级为 0 道 = warpTotals 帧行竞态, 值
//   垃圾但下游全钳位界内 = 毒化防御族兜底, 与该旋钮 "perf-only/golden 必
//   挂" 语义一致)。与 P=1 路径的 scanUb 双/四缓冲无竞争 (帧级三岔互斥,
//   同一行两路串行)。**本函数栅栏为纯 syncthreads (无 dcci)**: 函数内 GM
//   侧零跨线程读依赖 —— 写面 (curSlots/htd/dth/compact/rawSlots) 每地址
//   唯一写者 = 该组组头线程 (重复项同线程直写, 唯一写者保持), 读面 (清单/
//   pos/freeIdx/free) 全在 k1/kernel 边界可见或 S1 单射域 ([P4] 老栈区 =
//   本 kernel 未写域) ⟹ 旧 B1/B2 的 dcci epoch 职责 (原子→hval 读 / 清单
//   写→清单读 / 准入写→patch 读) 随原子/htd 读/Patch' 三读者全消失 (spec
//   §2 处置表 B1/B2 行 "无原子无清单跨线程 GM RAW"/"无第二消费者")。
// [354 帧账 v2] 跨栅栏驻留 = f0..f3/t0..t3 (8 槽) + bndTok/bndHave (2 槽)
//   ≈ 10 槽 —— 旧版跨栅栏零驻留 (谓词重算取向), **净增 ~10**; 峰值 ≈ 旧
//   ~15 + ~10 ≈ 25 槽 (旧版构成: W2/qBase/wEnd/cnt/prevTok/firstTok/
//   lastTok/firstHeadPos/h/excl/grand/dedup/admissions/anchor/run/curTok/
//   curSlot/stackIndex/aslot/rank), 无局部数组 (硬纪律保持); fast/slow
//   (chunks) 两态共享发射体 (MergePopEmit2 单源), 无第二发射副本展开点。
//   上板若 354: 按链深模型表核帧 (坑手册 #14), 首选刀 = 拆相位 (装载趟/
//   发射趟分离, bnd 对恢复 UB 中转 + 栅栏 1 = 本刀的回退形态; v2.5.1 先例)。
// [§7.6.3 审计 (新增谓词全清单, v3.1 刀 2' 先例形式)] 全部走差值/关系形态:
//   d = tok − prevTok ≠ 0 / d2 = tok − prevTok2 ≠ 0 / de = tok − curTok
//   ≠ 0 (寄存器×寄存器差值, 规避形态本体) / bf ≥ 0 · bf < flatDim ·
//   flat ≥ flatDim (加载值 vs 常量/形参**关系**谓词, 旧 Admit' 同款防御) /
//   f_i ≥ 0 (驻留值 vs 常量) / q0+i < wEnd · q < nm · qBase < nm ·
//   c < chunks · chunks > 1u (循环界/窗界, 派生值关系) / rank < admissions ·
//   stackIndex ≥ availOld (派生值 vs 派生值/形参关系) / havePrev == 0 ·
//   haveP2 == 0 · seenHead == 0 · curSlot != I32_MAX (寄存器 vs 常量) ——
//   零 "i32 GM/UB 加载值 vs 运行时形参 eq/ne" 形态。
// [坑 #13 审计] 全部循环条件式 (q < wEnd / c < chunks / q < nm); chunks =
//   (W2+3)>>2 无下溢面 (nm ≥ 1 由帧行 nmU>0 门保证 ⟹ W2 ≥ 1 ⟹ chunks ≥ 1)。
// [防御钳位域 (debug cutoff 毒化, 旧 Admit' 同款纪律)]: 清单 flat 越界 ⟹
//   槽驻留 f=-1 (趟①/趟② 同谓词保秩一致 —— 毒化 golden 挂 = 截断的正确
//   二分信号, 不越界写); 边界条目越界 (仅毒化域) ⟹ bndHave=0 ⟹ 首参与条
//   目按组头 (确定性 + 界内; 毒化域语义无定义, 与旧版 firstTok=0 初值同
//   域); nm 钳位 [0, flatDim] 在帧侧; 栈下标钳位照 S1 源本逐字; 越窗延伸
//   遇毒化条目即停 (组尾处理)。
// [产出面契约逐字段自证 (vs [β-2 期 1] 版 —— golden 三形状零退化门锚)]:
//   #1 curSlots: 组头位 = aslot (Emit 内) / 组内重复位 (含越窗延伸) =
//      curSlot 直通 / 溢出组位 = 保持 k1 的 I32_MAX —— 写位集合与每地址
//      唯一写者两版恒等 (窗内前置重复位两版同零写, 归前窗延伸)。
//   #2 htd: 准入组头 htd[clamp(tok)] = aslot, 溢出组头不写 (I32_MAX 终态,
//      A2/C10) —— Emit 内逐字。
//   #3 dth: 每准入必写 dth[clamp(aslot)] = tok (MissScanUpdateEmit2 无条件
//      性, [v2.5-P3'] OpFreePersist2 死写判别依赖保持)。
//   #4 compact 三件: missTokens/missSlots[rowOff+rank] = (tok, aslot),
//      rank 序 = token 升序秩 (excl+run 与旧版同函数: cnt 计数序 = 窗序 =
//      清单序不变) —— C3; 尾填/missCount = OpCompactTail2 (零触碰)。
//   #5 rawSlots[rank] = aslot (AllocAppend' A 段源, 行末 SyncGrid' 收口)。
//   #6 freeIdx/free 栈: 零写 (弹栈只读; FreePersist' 写域 [availOld,+nv)
//      与弹栈读域的 [P4] 不变式零交) —— 栈状态面零触碰。
//   #7 返回 admissions (uniform: grand 全员同值 + availEv 帧传) —— 帧
//      级寄存器传给 CompactTail'/FreeUnusedDth'/AllocAppend' (旧 Admit'
//      同款)。
// [判定门 (预注册; 44 线 k2 主攻 —— 消融终局 merge 11.42 = k2 26.27 的唯一
//   ≥10 大头)]: k2 (full_75 mtp=3) 26.27 → **≤22** (merge 11.42 → ≤7 含
//   Emit 六写带宽本体 ~7)。分档: merge ≤7 判进 / 7-9 复盘 (剩余面 = 趟①
//   GM 读 + 唯一栅栏 + 弹栈读 + Emit 写流; 下一候选 = rank 域三写流合并
//   【结构级: 帧行/壳 MTE 重构, 本刀不动】) / >9 或 golden 三形状 (mtp=0/
//   1/3) 任一退化 → 回退 (git 父链)。口径 = profile_kernel k2 分项 P50,
//   同旗同轮 (--mtp 3 --scenario full_cache_75pct)。
// ---------------------------------------------------------------------------
// [2026-11-18 P=8 2×4 分块] miss 清单**两 run 有序合并迭代器**
//   run0 = list[rowOff + 0, nm0)，run1 = list[rowOff + run1Off, +nm1)，
//   键 = (posGm[flat], flat) 字典序（同 token 时 chunk0 的 flat 更小 ⟹ 稳定
//   全序 = 参照的全局 (token, flat) 序）。P≤4（nm0==nm）走旧单 run 路径，
//   本组 helper 不调用 ⟹ 逐字不变。
//   Split = 合并路径二分：q 位置之前来自 run0 的元素数；Next = 取一个条目。
//   设备域：纯标量 + GM 读，无 64 位算术（坑 #6）。
__simt_callee__ __aicore__ inline void MissRunSplit(
    __gm__ int32_t* list, uint32_t rowOff, __gm__ int32_t* posGm,
    uint32_t nm0, uint32_t nm1, uint32_t run1Off, uint32_t q,
    uint32_t& iOut, uint32_t& jOut) {
    uint32_t lo = (q > nm1) ? (q - nm1) : 0u;
    uint32_t hi = (q < nm0) ? q : nm0;
    while (lo < hi) {
        uint32_t mid = (lo + hi + 1u) >> 1;
        uint32_t j = q - mid;
        bool ok;
        if (mid == 0u || j == nm1) {
            ok = true;
        } else {
            int32_t fa = list[rowOff + (mid - 1u)];
            int32_t fb = list[rowOff + run1Off + j];
            int32_t ta = posGm[rowOff + (uint32_t)fa];
            int32_t tb = posGm[rowOff + (uint32_t)fb];
            ok = (ta < tb) || (ta == tb && fa < fb);
        }
        if (ok) lo = mid; else hi = mid - 1u;
    }
    iOut = lo; jOut = q - lo;
}
__simt_callee__ __aicore__ inline int32_t MissRunNext(
    __gm__ int32_t* list, uint32_t rowOff, __gm__ int32_t* posGm,
    uint32_t nm0, uint32_t nm1, uint32_t run1Off, uint32_t& i, uint32_t& j) {
    if (i >= nm0) return list[rowOff + run1Off + (j++)];
    if (j >= nm1) return list[rowOff + (i++)];
    int32_t fa = list[rowOff + i];
    int32_t fb = list[rowOff + run1Off + j];
    int32_t ta = posGm[rowOff + (uint32_t)fa];
    int32_t tb = posGm[rowOff + (uint32_t)fb];
    if (ta < tb || (ta == tb && fa < fb)) { ++i; return fa; }
    ++j; return fb;
}

__simt_callee__ __aicore__ inline uint32_t OpMissMergeAdmit2(
    uint32_t row, uint32_t flatDim, uint32_t B, uint32_t maxModelLenP1,
    uint32_t freeStackSize, int32_t availOld, int32_t availEv, uint32_t nm,
    uint32_t nm0, uint32_t run1Off,
    __gm__ int32_t* posGm, __gm__ int32_t* curSlotsGm,
    __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* rawSlotsGm, __gm__ int32_t* htdGm, __gm__ int32_t* dthGm,
    __gm__ int32_t* freeIdxGm, __gm__ int32_t* freeGm,
    __gm__ int32_t* wsMissRankGm, __ubuf__ int32_t* scanUb,
    __ubuf__ int32_t* stgTokRow, __ubuf__ int32_t* stgSlotRow, uint32_t W) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t Bm = ECHO_V2_VF_THREADS;
    const uint32_t warpCount = Bm >> 5;
    // 连续段映射 (旧 Admit' 同款): 线程 t 认领清单连续段 [t·W2, wEnd);
    //   (线程, 段内) 字典序 = 清单序 = token 升序 ⟹ 块扫描前缀 = 组头序,
    //   rank/dedup 语义与清单序逐字对齐 (刀 2' 的语义不变性论证随迁)。
    //   nm 帧传 = k1 numMisses = 清单条目数 [B-接口假设]。
    const uint32_t W2 = (nm + Bm - 1u) / Bm;
    const uint32_t qBase = t * W2;
    // 窗上界 clamp (条件式循环界, 坑 #13 计数式下溢免疫); 窗序单调: 窗 t
    //   空 (qBase ≥ nm) ⟹ 窗 t+1 亦空 (空窗 = 全槽驻留 −1 + cnt=0, 趟② 空转)。
    const uint32_t wEnd = (qBase + W2 < nm) ? (qBase + W2) : nm;
    const uint32_t rowOff = row * flatDim;              // curSlots(Emit 写)/pos/compact/rawSlots/freeIdx/wsMissRank flat 行 (compact 行基同值, Emit2 注释)
    // [2026-11-18 P=8] 两 run 状态：nm0 = chunk0 条目数（k1 missRun0Gm），
    //   nm1 = nm−nm0；twoRuns=0（P≤4）⟹ 旧单 run 路径逐字保留。
    const uint32_t nm1 = (nm0 < nm) ? (nm - nm0) : 0u;
    const uint32_t twoRuns = (nm1 != 0u) ? 1u : 0u;
    uint32_t mi = 0u, mj = 0u, miBase = 0u, mjBase = 0u;
    if (twoRuns != 0u) {
        MissRunSplit(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, qBase, mi, mj);
        miBase = mi; mjBase = mj;
    }
    const uint32_t fiOff = row * flatDim;               // freeIdx flat 查询窗行
    const uint32_t rawRowOff = row * flatDim;           // rawSlots flat 行
    const uint32_t freeRowOff = row * freeStackSize;
    const uint32_t htdRowOff = row * maxModelLenP1;
    const uint32_t dthRowOff = row * (B + 1u);

    // ---- 边界直读 [v3.2.2 merge 面 v2]: 前窗末条目 qBase−1 的 token ----
    //   (t>0 且非空窗; GM 直读 = k1 边界可见, 无跨线程写读 ⟹ 免栅栏/免 UB
    //   中转 = bndUb + 纯栅栏 1 退役的根基, 头注释 "边界直读" 段的落点)。
    //   t==0: 清单位 0 恒组头 (bndHave = 0)。毒化边界 (非参与条目, 正常域
    //   恒参与): bndHave = 0 ⟹ 本窗首参与条目按组头 (确定性 + 界内)。
    int32_t bndTok = 0;    // 边界 token (趟①/趟② 判别链种子, 跨栅栏驻留)
    int32_t bndHave = 0;   // 边界种子有效性 (0 = 无种子 ⟹ 首参与槽恒组头)
    if (t > 0u && qBase < nm) {
        int32_t bf;
        if (twoRuns != 0u) {
            // 合并序前驱 = max(key(a[mi−1]), key(b[mj−1]))（mi+mj=qBase）
            if (mi == 0u) {
                bf = wsMissRankGm[rowOff + run1Off + (mj - 1u)];
            } else if (mj == 0u) {
                bf = wsMissRankGm[rowOff + (mi - 1u)];
            } else {
                int32_t fa = wsMissRankGm[rowOff + (mi - 1u)];
                int32_t fb = wsMissRankGm[rowOff + run1Off + (mj - 1u)];
                int32_t ta = posGm[rowOff + (uint32_t)fa];
                int32_t tb = posGm[rowOff + (uint32_t)fb];
                bf = ((ta > tb) || (ta == tb && fa > fb)) ? fa : fb;
            }
        } else {
            bf = wsMissRankGm[rowOff + (qBase - 1u)];       // 前窗末条目 (本窗首条目的 GM 前驱, L2 热)
        }
        if (bf >= 0 && bf < (int32_t)flatDim) {             // 毒化钳位 (加载值 vs 常量/形参关系)
            bndTok = posGm[rowOff + (uint32_t)bf];
            bndHave = 1;
        }
    }

    // ---- 趟①: 逐 chunk (4 槽) 守卫加载 + 组头链计数 + 槽值寄存器驻留 ----
    //   chunk = 4 槽手工展开: 槽值驻留的载体 (无局部数组硬纪律); 4 个 flat
    //   加载先行发出 ⟹ 4 个 tok 随机加载可并行在途 (scoreboard, O1 含义 1),
    //   组头链在寄存器域后置。chunks == 1 (nm ≤ 2048, golden 全域) ⟹ 驻留
    //   跨栅栏存活 ⟹ 趟② 零 GM 重读; chunks > 1 ⟹ 逐 chunk 覆写 (趟② 重读)。
    //   防御钳位 flat ∈ [0, flatDim) (毒化态槽驻留 −1, 两趟同谓词保秩一致)。
    const uint32_t chunks = (W2 + 3u) >> 2;
    int32_t f0 = -1, f1 = -1, f2 = -1, f3 = -1;   // chunk 槽 flat (-1 = 非参与/窗外)
    int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;       // chunk 槽 token (非参与槽 0, 无读者)
    int32_t cnt = 0;                               // 本窗组头数 (含首条目组头性)
    int32_t prevTok = bndTok;                      // 组头判别链 (跨 chunk 载带)
    int32_t havePrev = bndHave;
    for (uint32_t c = 0u; c < chunks; ++c) {
        const uint32_t q0 = qBase + 4u * c;
        f0 = -1; f1 = -1; f2 = -1; f3 = -1;
        t0 = 0;  t1 = 0;  t2 = 0;  t3 = 0;
        if (twoRuns != 0u) {
            // [P=8] 两 run 合并迭代（记录序 = 全局 (token,flat) 序）
            if (q0 < wEnd) {
                int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                if (fl >= 0 && fl < (int32_t)flatDim) { f0 = fl; t0 = posGm[rowOff + (uint32_t)fl]; }
            }
            if (q0 + 1u < wEnd) {
                int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                if (fl >= 0 && fl < (int32_t)flatDim) { f1 = fl; t1 = posGm[rowOff + (uint32_t)fl]; }
            }
            if (q0 + 2u < wEnd) {
                int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                if (fl >= 0 && fl < (int32_t)flatDim) { f2 = fl; t2 = posGm[rowOff + (uint32_t)fl]; }
            }
            if (q0 + 3u < wEnd) {
                int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                if (fl >= 0 && fl < (int32_t)flatDim) { f3 = fl; t3 = posGm[rowOff + (uint32_t)fl]; }
            }
        } else {
            if (q0 < wEnd) {
                int32_t fl = wsMissRankGm[rowOff + q0];            // 清单读 (k1 边界可见 [B-接口假设])
                if (fl >= 0 && fl < (int32_t)flatDim) { f0 = fl; t0 = posGm[rowOff + (uint32_t)fl]; }
            }
            if (q0 + 1u < wEnd) {
                int32_t fl = wsMissRankGm[rowOff + q0 + 1u];
                if (fl >= 0 && fl < (int32_t)flatDim) { f1 = fl; t1 = posGm[rowOff + (uint32_t)fl]; }
            }
            if (q0 + 2u < wEnd) {
                int32_t fl = wsMissRankGm[rowOff + q0 + 2u];
                if (fl >= 0 && fl < (int32_t)flatDim) { f2 = fl; t2 = posGm[rowOff + (uint32_t)fl]; }
            }
            if (q0 + 3u < wEnd) {
                int32_t fl = wsMissRankGm[rowOff + q0 + 3u];
                if (fl >= 0 && fl < (int32_t)flatDim) { f3 = fl; t3 = posGm[rowOff + (uint32_t)fl]; }
            }
        }
        // 组头链 (寄存器域): d = tok − prevTok ≠ 0 (§7.6.3 差值形态本体);
        //   havePrev == 0 (边界无种子: t==0 或毒化边界) ⟹ 首参与槽恒组头 ——
        //   旧版 "db=1 哨兵 (t==0) / db = firstTok − bndUb[t−1] ≠ 0" 的等价面。
        if (f0 >= 0) {
            if (havePrev == 0 || (t0 - prevTok) != 0) cnt += 1;   // 组头 (差值 vs 常量 0, 安全形态)
            prevTok = t0; havePrev = 1;
        }
        if (f1 >= 0) {
            if (havePrev == 0 || (t1 - prevTok) != 0) cnt += 1;
            prevTok = t1; havePrev = 1;
        }
        if (f2 >= 0) {
            if (havePrev == 0 || (t2 - prevTok) != 0) cnt += 1;
            prevTok = t2; havePrev = 1;
        }
        if (f3 >= 0) {
            if (havePrev == 0 || (t3 - prevTok) != 0) cnt += 1;
            prevTok = t3; havePrev = 1;
        }
    }
    // ---- 栅栏 (本函数唯一, PackedBlockScan2 内部纯 syncthreads): cnt → excl
    //      + grand = dedup → 溢出钳位 + S1 弹栈段基 (C1/C2, 不可改栈顶下探
    //      序; reference ④⑤) —— 旧版栅栏 1 (bndUb 写→读) 已随边界直读退役 ----
    int32_t excl = PackedBlockScan2(cnt, scanUb);
    int32_t grand = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) grand += scanUb[w];   // = dedup (uniform)
    uint32_t dedup = grand > 0 ? (uint32_t)grand : 0u;
    uint32_t admissions = (dedup > (uint32_t)availEv) ? (uint32_t)availEv : dedup;
    int32_t anchor = availEv - (int32_t)admissions;
    // ---- 趟②: 发射 (chunk 槽来源二态: chunks==1 = 趟① 驻留寄存器【零 GM
    //      重读】/ chunks>1 = 逐 chunk GM 重读 + 判别链重算) ----
    //   判别链与趟① 同函数同值序列 (头注释 [趟② 判别等价性]) ⟹ 组头判定逐
    //   位一致 = rank 一致性根基; seenHead 前的重复项零写 (前置重复项归前窗
    //   线程的越窗延伸 —— 旧版 "趟② 从 h 起步" 的等价面); 溢出组 curSlot =
    //   I32_MAX 哨兵 ⟹ 重复项直写守卫假 (输出零写, C5)。4 槽手工展开, 发射
    //   体 = MergePopEmit2 单源 (防多副本漂移)。
    int32_t run = 0;                        // 本窗组头前缀 (含拒收)
    int32_t curTok = 0;                     // 当前组 token (组头链 + 延伸终止判据)
    int32_t curSlot = ECHO_V2_I32_MAX;      // 当前组槽位 (I32_MAX = 溢出组哨兵)
    int32_t seenHead = 0;                   // 窗内已遇组头 (= 旧版 h < nm)
    int32_t prevTok2 = bndTok;              // 趟② 判别链种子 (边界直读, 跨栅栏驻留)
    int32_t haveP2 = bndHave;
    // [P=8] 仅 chunks>1 时趟② 会重读并重建迭代器；chunks==1 时趟② 复用
    //   趟① 的末组寄存器，迭代器必须保持在 wEnd（越窗延伸从那里继续）。
    if (twoRuns != 0u && chunks > 1u) { mi = miBase; mj = mjBase; }
    for (uint32_t c = 0u; c < chunks; ++c) {
        if (chunks > 1u) {
            // GM 重读 (chunks>1 域: 毒化钳位/mtp=8 未来, golden 不达): 守卫
            //   与趟① 同谓词 (同一读序列 = 判别等价性的输入面)。
            const uint32_t q0 = qBase + 4u * c;
            f0 = -1; f1 = -1; f2 = -1; f3 = -1;
            t0 = 0;  t1 = 0;  t2 = 0;  t3 = 0;
            if (twoRuns != 0u) {
                if (q0 < wEnd) {
                    int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                    if (fl >= 0 && fl < (int32_t)flatDim) { f0 = fl; t0 = posGm[rowOff + (uint32_t)fl]; }
                }
                if (q0 + 1u < wEnd) {
                    int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                    if (fl >= 0 && fl < (int32_t)flatDim) { f1 = fl; t1 = posGm[rowOff + (uint32_t)fl]; }
                }
                if (q0 + 2u < wEnd) {
                    int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                    if (fl >= 0 && fl < (int32_t)flatDim) { f2 = fl; t2 = posGm[rowOff + (uint32_t)fl]; }
                }
                if (q0 + 3u < wEnd) {
                    int32_t fl = MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj);
                    if (fl >= 0 && fl < (int32_t)flatDim) { f3 = fl; t3 = posGm[rowOff + (uint32_t)fl]; }
                }
            } else {
                if (q0 < wEnd) {
                    int32_t fl = wsMissRankGm[rowOff + q0];
                    if (fl >= 0 && fl < (int32_t)flatDim) { f0 = fl; t0 = posGm[rowOff + (uint32_t)fl]; }
                }
                if (q0 + 1u < wEnd) {
                    int32_t fl = wsMissRankGm[rowOff + q0 + 1u];
                    if (fl >= 0 && fl < (int32_t)flatDim) { f1 = fl; t1 = posGm[rowOff + (uint32_t)fl]; }
                }
                if (q0 + 2u < wEnd) {
                    int32_t fl = wsMissRankGm[rowOff + q0 + 2u];
                    if (fl >= 0 && fl < (int32_t)flatDim) { f2 = fl; t2 = posGm[rowOff + (uint32_t)fl]; }
                }
                if (q0 + 3u < wEnd) {
                    int32_t fl = wsMissRankGm[rowOff + q0 + 3u];
                    if (fl >= 0 && fl < (int32_t)flatDim) { f3 = fl; t3 = posGm[rowOff + (uint32_t)fl]; }
                }
            }
        }
        // ---- 槽 0 ----
        if (f0 >= 0) {
            int32_t head = (haveP2 == 0 || (t0 - prevTok2) != 0) ? 1 : 0;   // 组头判别 (差值/常量, 安全形态)
            prevTok2 = t0; haveP2 = 1;
            if (head != 0) {
                // 组头: rank = token 升序秩 (excl + run, 含拒收计数; 旧链 =
                //   flat 序首现秩 —— rank 序即 reference ④ i_admit 推进序的
                //   翻新对账锚)。
                seenHead = 1;
                int32_t rank = excl + run;
                run += 1;
                curTok = t0;
                if ((uint32_t)rank < admissions) {
                    // 准入: S1 弹栈 + rawSlots + Emit 全语义 (MergePopEmit2
                    //   单源; 防御性钳位在内逐字)。
                    curSlot = MergePopEmit2(f0, t0, rank, anchor, availOld,
                                            flatDim, freeStackSize, B, maxModelLenP1,
                                            rowOff, fiOff, rawRowOff, freeRowOff,
                                            htdRowOff, dthRowOff,
                                            curSlotsGm, missTokensGm, missSlotsGm,
                                            rawSlotsGm, htdGm, dthGm, freeIdxGm, freeGm,
                        stgTokRow, stgSlotRow, W);
                } else {
                    curSlot = ECHO_V2_I32_MAX;   // 溢出组: 输出零写 (C5), 重复项守卫假
                }
            } else if (seenHead != 0 && curSlot != ECHO_V2_I32_MAX) {
                // 重复项: 组槽位直通写 (Patch' 退役的兑现, A6/C4 契约; 溢出
                //   组守卫假 = curSlots 保持 k1 的 I32_MAX)。
                curSlotsGm[rowOff + (uint32_t)f0] = curSlot;
            }
        }
        // ---- 槽 1 ----
        if (f1 >= 0) {
            int32_t head = (haveP2 == 0 || (t1 - prevTok2) != 0) ? 1 : 0;
            prevTok2 = t1; haveP2 = 1;
            if (head != 0) {
                seenHead = 1;
                int32_t rank = excl + run;
                run += 1;
                curTok = t1;
                if ((uint32_t)rank < admissions) {
                    curSlot = MergePopEmit2(f1, t1, rank, anchor, availOld,
                                            flatDim, freeStackSize, B, maxModelLenP1,
                                            rowOff, fiOff, rawRowOff, freeRowOff,
                                            htdRowOff, dthRowOff,
                                            curSlotsGm, missTokensGm, missSlotsGm,
                                            rawSlotsGm, htdGm, dthGm, freeIdxGm, freeGm,
                        stgTokRow, stgSlotRow, W);
                } else {
                    curSlot = ECHO_V2_I32_MAX;
                }
            } else if (seenHead != 0 && curSlot != ECHO_V2_I32_MAX) {
                curSlotsGm[rowOff + (uint32_t)f1] = curSlot;
            }
        }
        // ---- 槽 2 ----
        if (f2 >= 0) {
            int32_t head = (haveP2 == 0 || (t2 - prevTok2) != 0) ? 1 : 0;
            prevTok2 = t2; haveP2 = 1;
            if (head != 0) {
                seenHead = 1;
                int32_t rank = excl + run;
                run += 1;
                curTok = t2;
                if ((uint32_t)rank < admissions) {
                    curSlot = MergePopEmit2(f2, t2, rank, anchor, availOld,
                                            flatDim, freeStackSize, B, maxModelLenP1,
                                            rowOff, fiOff, rawRowOff, freeRowOff,
                                            htdRowOff, dthRowOff,
                                            curSlotsGm, missTokensGm, missSlotsGm,
                                            rawSlotsGm, htdGm, dthGm, freeIdxGm, freeGm,
                        stgTokRow, stgSlotRow, W);
                } else {
                    curSlot = ECHO_V2_I32_MAX;
                }
            } else if (seenHead != 0 && curSlot != ECHO_V2_I32_MAX) {
                curSlotsGm[rowOff + (uint32_t)f2] = curSlot;
            }
        }
        // ---- 槽 3 ----
        if (f3 >= 0) {
            int32_t head = (haveP2 == 0 || (t3 - prevTok2) != 0) ? 1 : 0;
            prevTok2 = t3; haveP2 = 1;
            if (head != 0) {
                seenHead = 1;
                int32_t rank = excl + run;
                run += 1;
                curTok = t3;
                if ((uint32_t)rank < admissions) {
                    curSlot = MergePopEmit2(f3, t3, rank, anchor, availOld,
                                            flatDim, freeStackSize, B, maxModelLenP1,
                                            rowOff, fiOff, rawRowOff, freeRowOff,
                                            htdRowOff, dthRowOff,
                                            curSlotsGm, missTokensGm, missSlotsGm,
                                            rawSlotsGm, htdGm, dthGm, freeIdxGm, freeGm,
                        stgTokRow, stgSlotRow, W);
                } else {
                    curSlot = ECHO_V2_I32_MAX;
                }
            } else if (seenHead != 0 && curSlot != ECHO_V2_I32_MAX) {
                curSlotsGm[rowOff + (uint32_t)f3] = curSlot;
            }
        }
    }
    // ---- 越窗延伸段 [wEnd, nm): 末组跨段界的重复项 (组头与重复项同点发射,
    //      同线程直写 —— spec §2 Patch' 退役行的 "组 = 相邻段" 论证) ----
    //   d = tok − curTok ≠ 0 即停 (次组头归次线程的判别链); 延伸 ≤ P−1 条目
    //   (同 token 出现位 ≤ P); 溢出末组跳过 (延伸项保持 I32_MAX = 溢出
    //   语义, 免空走读); seenHead == 0 (本窗无组头, 旧版 h == nm 哨兵) ⟹
    //   无末组 ⟹ 无延伸 (本窗整体延续归前窗线程的延伸)。
    if (seenHead != 0 && curSlot != ECHO_V2_I32_MAX) {
        for (uint32_t q = wEnd; q < nm; ++q) {
            // [P=8] 越窗延伸也必须走合并序（两 run 拼接的原始清单不是合并序）；
            //   此时 mi/mj 恰在 wEnd（趟② 只消费 [qBase,wEnd)）。
            int32_t flat = (twoRuns != 0u)
                ? MissRunNext(wsMissRankGm, rowOff, posGm, nm0, nm1, run1Off, mi, mj)
                : wsMissRankGm[rowOff + q];
            if (flat < 0) break;                         // 毒化 = 组尾 (防御, 正常域恒真)
            if (flat >= (int32_t)flatDim) break;
            int32_t tok = posGm[rowOff + (uint32_t)flat];
            int32_t de = tok - curTok;                   // 延伸终止判别 (差值, 安全形态)
            if (de != 0) break;                          // 次组头 —— 归次线程
            curSlotsGm[rowOff + (uint32_t)flat] = curSlot;   // 延伸重复项直写
        }
    }
    return admissions;
}

// ---- [v3.0 环三 §4-v2] compact 尾填 + missCount (OpCompactTail2, 全 P 共用;
//      帧级三岔汇合点, P=1/P>1/串行各自定型 admissions 后调用) ----
// -1 尾填 ([admissions, flatDim) 全清 + t0 写 missCount[row] = admissions):
//   **每步全清**是 compare.py audit 的输出污染契约 (audit 轮把三件污染
//   -777, golden 比对尾区 = -1 —— 增量清 (只清 admissions 变化段) 会残留
//   污染值挂 golden, 不可行; "全清 vs 增量清"取舍的账: 写量 = (flatDim −
//   admissions)×2 词/行 strided 写 (P=4 mtp=3: ~6758×2 词, 顺序带宽型),
//   诚实登记交 G3 实测 —— 有效数据 (消费者视角 [0, count) = 准入清单) 的
//   缩减才是规格 "输出量 ÷4" 口径的本体)。
// admissions uniform (三路定型点各自算出同值: P>1 = Admit 返回 / P=1 = nm /
// 串行 = nm) ⟹ strided 循环 t 发散安全 (本函数无栅栏)。
__simt_callee__ __aicore__ inline void OpCompactTail2(
    uint32_t row, uint32_t flatDim, uint32_t admissions,
    __gm__ int32_t* missCountGm, __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t rowOff = row * flatDim;
    for (uint32_t q = admissions + t; q < flatDim; q += ECHO_V2_VF_THREADS) {
        missTokensGm[rowOff + q] = -1;
        missSlotsGm[rowOff + q] = -1;
    }
    if (t == 0u) missCountGm[row] = (int32_t)admissions;
}
// ---- Step 5 [v3.0 环三 §4-v2]: P=1 单遍 miss 扫描/弹栈/发射 (G0 生命线;
//      源本 = v2.9 OpMissScanUpdate 的 P=1 形态 —— specPositions==1 时帧
//      直调本函数, 无原子无 B1/B2 无 Pass A/C, 帧面零新栅栏 = mtp=0 与
//      v2.9.4 轮逐道恒等) ----
// [P=1 恒 fresh 契约]: 读相已判 miss ⟹ htd[mpos] 当时为 I32_MAX, 本 kernel
//   写相先行者 FreePersist 的 htd[old_tok]=I32_MAX 且 old_tok ≠ 任何 miss
//   token (miss token 读相时非驻留) ⟹ 无干扰 —— **免 htd 读** (v1 环二的
//   同款论证, P=1 行为零漂移)。行内 topk 唯一性契约 (topk 选出 token 不
//   重复) ⟹ 每 token 恰一个 miss 位, 无重复项/溢出分支 (nm ≤ avail+fs
//   契约 ⟹ admissions = nm, gfr < admissions 恒真; 判定式保留 = 防御形态)。
// [v3.0 环三 compact 化]: 发射 = MissScanUpdateEmit2 新签名 (compact 写);
//   missHostPos 扫描段写删除 (全槽写退役 —— hit/padding 位零输出写, P=1
//   输出量较 v1 下降: 现行 3 件全槽 9B/位 → 2 件全槽 8B/位, G0 中性偏正的
//   预期来源); 尾清/missCount 由帧级 OpCompactTail2 统一承担。
// [P2 2026-10-13 谓词打包]: 每线程 2/4 元素打包进 int32 (低 12bit = p0,
//   高 12bit 起 = p1/p3), p_k 位 = 线程号 + k·Bm 连续映射 → 排名由打包前缀
//   直接拼出 (strided 映射的 12bit 打包在此保留 —— P=1 下 flatDim = topkDim,
//   tile 序即 flat 序, 与 v2.9 逐字同构 = G0 codegen 最小扰动; §4-v2 的连续
//   段免打包映射只用于 P>1 新链)。
// [P3] 路径选择: topkDim ≤ 2*线程数 → 2 元素; ≤ 4*线程数 → 4 元素
//   (512×4 = 2048 生产尺寸)。
// [v2.5] 同线程映射 (SyncGrid 读者证伪, 源本平移): 并行路径里线程 t 扫描的
//   位置恒为 p_k = t + k·Bm, 发射段同一线程发同一批位置 ⟹ rank/mpos 全部
//   寄存器直通 (wsMissRank 的 GM 写→读往返消失)。
// [v2.7-P2] 双扫描单栅栏 (4 元素路径): 两打包值在同一 shuffle 循环体各扫
//   一遍, lane31 同写两 warpTotals, 一道 asc_syncthreads 后单趟合算。
// [弹栈 = S1 低位前向序 (reference ④ 对账点, 不可改栈顶下探序)]:
//   stackIndex = availEv − admissions + gfr (availEv = avail+nv; P=1
//   nv==fs ⟹ = avail+fs−nm+rank, 与 v2.9 OpAllocPop2 的 readIdx 公式逐位
//   一致); P=1 单批下本函数弹栈与串行路径 OpAllocPop2 整行弹是同一公式的
//   两种分发。rawSlots[gfr] 写 = AllocAppend' 的 A 段源 (行末 SyncGrid'
//   收口)。防御性钳位照源本逐字。
// [rank 公式 (源本逐字, 谓词 = miss)]: rank(p0)=e0; rank(p1)=t0+e1;
//   rank(p2)=t01+e2; rank(p3)=t01+t2+e3 (p1 在 tile1 段内, 前缀 = tile0
//   总数 + 段内偏移)。
// [scanUb 双/四缓冲轮转 (r)&1]: 行 r+2 复用与行 r 的读之间隔行末
//   SyncGrid' + 本函数 B1 ≥ 2 道栅栏 (源本论证只要求 ≥1 道)。
// [354 帧账] v1 环二发射环的 hval/fresh/重复分支量全删 (P>1 逻辑不再
//   并帧), 弹栈段 ~4 槽保持 —— P=1 帧足迹较 v1 只减不增 (G0 门友好)。
__simt_callee__ __aicore__ inline void OpMissScanUpdate2(
    uint32_t row, uint32_t r,
    uint32_t topkDim, uint32_t flatDim, uint32_t effTopk, uint32_t B, uint32_t maxModelLenP1,
    uint32_t freeStackSize,
    int32_t availOld, int32_t availEv, uint32_t admissions,
    __gm__ int32_t* curSlotsGm, __gm__ int32_t* posGm,
    __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* rawSlotsGm, __gm__ int32_t* htdGm, __gm__ int32_t* dthGm,
    __gm__ int32_t* freeIdxGm, __gm__ int32_t* freeGm,
    __ubuf__ int32_t* scanUb) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t Bm = ECHO_V2_VF_THREADS;
    const uint32_t warpCount = Bm >> 5;
    uint32_t rowOff = row * flatDim;          // P=1: flatDim == topkDim (帧传, 全部 flat 寻址与 v2.9 同值)
    uint32_t rawRowOff = row * flatDim;       // rawSlots flat 行
    uint32_t fiOff = row * flatDim;           // freeIdx flat 查询窗行
    uint32_t freeRowOff = row * freeStackSize;
    uint32_t htdRowOff = row * maxModelLenP1;
    uint32_t dthRowOff = row * (B + 1u);
    int32_t anchor = availEv - (int32_t)admissions;   // S1 弹栈段基 (P=1 = avail+fs−nm)

    if (topkDim <= 2u * Bm) {
        // [Scan-v2] 2 元素路径 (源本同型; warpTotals 双缓冲按行奇偶轮转)。
        uint32_t p0 = t;
        uint32_t p1 = t + Bm;
        // ---- 扫描段: miss 标志 + 谓词打包 (P=1 恒 fresh ⟹ 谓词 = miss) ----
        int32_t ind0 = 0;
        bool miss0 = false;
        int32_t mpos0 = 0;
        if (p0 < topkDim) {
            miss0 = (p0 < effTopk) && (curSlotsGm[rowOff + p0] == ECHO_V2_I32_MAX);
            mpos0 = miss0 ? posGm[rowOff + p0] : 0;
            ind0 = miss0 ? 1 : 0;
        }
        int32_t ind1 = 0;
        bool miss1 = false;
        int32_t mpos1 = 0;
        if (p1 < topkDim) {
            miss1 = (p1 < effTopk) && (curSlotsGm[rowOff + p1] == ECHO_V2_I32_MAX);
            mpos1 = miss1 ? posGm[rowOff + p1] : 0;
            ind1 = miss1 ? 1 : 0;
        }
        __ubuf__ int32_t* buf = scanUb + (r & 1u) * 32u;
        int32_t excl = PackedBlockScan2(ind0 | (ind1 << 12), buf);
        int32_t e0 = excl & 0xFFF;
        int32_t e1 = (excl >> 12) & 0xFFF;
        int32_t grandPacked = 0;
        for (uint32_t w = 0u; w < warpCount; ++w) grandPacked += buf[w];
        int32_t total0 = grandPacked & 0xFFF;
        int32_t rank0 = ind0 ? e0 : 0;
        int32_t rank1 = ind1 ? (total0 + e1) : 0;
        // ---- 弹栈 + 发射段 (扫描线程自带弹槽, Emit 寄存器直通; hit/padding
        //      零写 —— compact 契约) ----
        if (p0 < topkDim && miss0) {
            uint32_t gfr = (uint32_t)rank0;
            if (gfr < admissions) {   // P=1 契约恒真 (nm ≤ avail+fs), 防御保留
                int32_t stackIndex = anchor + (int32_t)gfr;
                int32_t aslot;
                if (stackIndex >= availOld) {
                    int32_t fi = stackIndex - availOld;
                    if (fi < 0) fi = 0;
                    if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
                    aslot = freeIdxGm[fiOff + fi];
                } else {
                    if (stackIndex < 0) stackIndex = 0;
                    if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
                    aslot = freeGm[freeRowOff + stackIndex];
                }
                rawSlotsGm[rawRowOff + gfr] = aslot;
                MissScanUpdateEmit2(p0, gfr, aslot, mpos0, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                    curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
            }
        }
        if (p1 < topkDim && miss1) {
            uint32_t gfr = (uint32_t)rank1;
            if (gfr < admissions) {
                int32_t stackIndex = anchor + (int32_t)gfr;
                int32_t aslot;
                if (stackIndex >= availOld) {
                    int32_t fi = stackIndex - availOld;
                    if (fi < 0) fi = 0;
                    if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
                    aslot = freeIdxGm[fiOff + fi];
                } else {
                    if (stackIndex < 0) stackIndex = 0;
                    if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
                    aslot = freeGm[freeRowOff + stackIndex];
                }
                rawSlotsGm[rawRowOff + gfr] = aslot;
                MissScanUpdateEmit2(p1, gfr, aslot, mpos1, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                    curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
            }
        }
        return;
    }
    // [消融 2026-10-15] 每线程 4 元素路径 (p0=t, p1=t+Bm, p2=t+2Bm, p3=t+3Bm;
    //   生产 topk=2048)。双扫描单栅栏: excl1 覆盖 [0,2Bm), excl2 覆盖
    //   [2Bm,4Bm); 12bit 字段安全 (各 tile miss 总数 ≤ 512 < 4096)。
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    uint32_t p0 = t;
    uint32_t p1 = t + Bm;
    uint32_t p2 = t + 2u * Bm;
    uint32_t p3 = t + 3u * Bm;
    __ubuf__ int32_t* buf1 = scanUb + (r & 1u) * 64u;
    __ubuf__ int32_t* buf2 = buf1 + 32;

    // ---- 载入全部四位置 (源本形态): miss/mpos/ind ×4 (谓词 = miss) ----
    int32_t ind0 = 0;
    bool miss0 = false;
    int32_t mpos0 = 0;
    if (p0 < topkDim) {
        miss0 = (p0 < effTopk) && (curSlotsGm[rowOff + p0] == ECHO_V2_I32_MAX);
        mpos0 = miss0 ? posGm[rowOff + p0] : 0;
        ind0 = miss0 ? 1 : 0;
    }
    int32_t ind1 = 0;
    bool miss1 = false;
    int32_t mpos1 = 0;
    if (p1 < topkDim) {
        miss1 = (p1 < effTopk) && (curSlotsGm[rowOff + p1] == ECHO_V2_I32_MAX);
        mpos1 = miss1 ? posGm[rowOff + p1] : 0;
        ind1 = miss1 ? 1 : 0;
    }
    int32_t ind2 = 0;
    bool miss2 = false;
    int32_t mpos2 = 0;
    if (p2 < topkDim) {
        miss2 = (p2 < effTopk) && (curSlotsGm[rowOff + p2] == ECHO_V2_I32_MAX);
        mpos2 = miss2 ? posGm[rowOff + p2] : 0;
        ind2 = miss2 ? 1 : 0;
    }
    int32_t ind3 = 0;
    bool miss3 = false;
    int32_t mpos3 = 0;
    if (p3 < topkDim) {
        miss3 = (p3 < effTopk) && (curSlotsGm[rowOff + p3] == ECHO_V2_I32_MAX);
        mpos3 = miss3 ? posGm[rowOff + p3] : 0;
        ind3 = miss3 ? 1 : 0;
    }
    // ---- 双扫描单栅栏 [v2.7-P2]: excl1 覆盖 [0,2Bm), excl2 覆盖 [2Bm,4Bm) ----
    int32_t packed1 = ind0 | (ind1 << 12);
    int32_t packed2 = ind2 | (ind3 << 12);
    int32_t incl1 = packed1;
    int32_t incl2 = packed2;
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        int32_t prior1 = asc_shfl_up(incl1, offset, 32u);
        int32_t prior2 = asc_shfl_up(incl2, offset, 32u);
        if (lane >= offset) { incl1 += prior1; incl2 += prior2; }
    }
    if (lane == 31u) { buf1[warp] = incl1; buf2[warp] = incl2; }
    asc_syncthreads();   // 本函数唯一 B1: warpTotals 写 → 前缀读
    int32_t base1 = 0, base2 = 0, grand1 = 0, grand2 = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) {
        int32_t v1 = buf1[w], v2 = buf2[w];
        grand1 += v1; grand2 += v2;
        if (w < warp) { base1 += v1; base2 += v2; }
    }
    int32_t excl1 = base1 + incl1 - packed1;
    int32_t excl2 = base2 + incl2 - packed2;
    uint32_t e0 = (uint32_t)excl1 & 0xFFFu,  e1 = (uint32_t)excl1 >> 12;
    uint32_t e2 = (uint32_t)excl2 & 0xFFFu,  e3 = (uint32_t)excl2 >> 12;
    uint32_t t0  = (uint32_t)grand1 & 0xFFFu;
    uint32_t t01 = t0 + ((uint32_t)grand1 >> 12);
    uint32_t t2  = (uint32_t)grand2 & 0xFFFu;
    // rank 公式 (源本逐字): rank(p0)=e0; rank(p1)=t0+e1; rank(p2)=t01+e2;
    //   rank(p3)=t01+t2+e3。
    int32_t rank0 = ind0 ? (int32_t)e0 : 0;
    int32_t rank1 = ind1 ? (int32_t)(t0 + e1) : 0;
    int32_t rank2 = ind2 ? (int32_t)(t01 + e2) : 0;
    int32_t rank3 = ind3 ? (int32_t)(t01 + t2 + e3) : 0;
    // ---- 弹栈 + 发射段: Emit ×4 线性序 p0..p3 (hit/padding 零写) ----
    if (p0 < topkDim && miss0) {
        uint32_t gfr = (uint32_t)rank0;
        if (gfr < admissions) {
            int32_t stackIndex = anchor + (int32_t)gfr;
            int32_t aslot;
            if (stackIndex >= availOld) {
                int32_t fi = stackIndex - availOld;
                if (fi < 0) fi = 0;
                if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
                aslot = freeIdxGm[fiOff + fi];
            } else {
                if (stackIndex < 0) stackIndex = 0;
                if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
                aslot = freeGm[freeRowOff + stackIndex];
            }
            rawSlotsGm[rawRowOff + gfr] = aslot;
            MissScanUpdateEmit2(p0, gfr, aslot, mpos0, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
        }
    }
    if (p1 < topkDim && miss1) {
        uint32_t gfr = (uint32_t)rank1;
        if (gfr < admissions) {
            int32_t stackIndex = anchor + (int32_t)gfr;
            int32_t aslot;
            if (stackIndex >= availOld) {
                int32_t fi = stackIndex - availOld;
                if (fi < 0) fi = 0;
                if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
                aslot = freeIdxGm[fiOff + fi];
            } else {
                if (stackIndex < 0) stackIndex = 0;
                if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
                aslot = freeGm[freeRowOff + stackIndex];
            }
            rawSlotsGm[rawRowOff + gfr] = aslot;
            MissScanUpdateEmit2(p1, gfr, aslot, mpos1, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
        }
    }
    if (p2 < topkDim && miss2) {
        uint32_t gfr = (uint32_t)rank2;
        if (gfr < admissions) {
            int32_t stackIndex = anchor + (int32_t)gfr;
            int32_t aslot;
            if (stackIndex >= availOld) {
                int32_t fi = stackIndex - availOld;
                if (fi < 0) fi = 0;
                if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
                aslot = freeIdxGm[fiOff + fi];
            } else {
                if (stackIndex < 0) stackIndex = 0;
                if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
                aslot = freeGm[freeRowOff + stackIndex];
            }
            rawSlotsGm[rawRowOff + gfr] = aslot;
            MissScanUpdateEmit2(p2, gfr, aslot, mpos2, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
        }
    }
    if (p3 < topkDim && miss3) {
        uint32_t gfr = (uint32_t)rank3;
        if (gfr < admissions) {
            int32_t stackIndex = anchor + (int32_t)gfr;
            int32_t aslot;
            if (stackIndex >= availOld) {
                int32_t fi = stackIndex - availOld;
                if (fi < 0) fi = 0;
                if (fi >= (int32_t)flatDim) fi = (int32_t)flatDim - 1;
                aslot = freeIdxGm[fiOff + fi];
            } else {
                if (stackIndex < 0) stackIndex = 0;
                if (stackIndex >= (int32_t)freeStackSize) stackIndex = (int32_t)freeStackSize - 1;
                aslot = freeGm[freeRowOff + stackIndex];
            }
            rawSlotsGm[rawRowOff + gfr] = aslot;
            MissScanUpdateEmit2(p3, gfr, aslot, mpos3, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
        }
    }
}
// ---- Step 5 串行回退 [v2.5.1] (源本 = HEAD~1 OpMissScanSerial —— 平移,
//      行循环外提单行化; topkDim > 4·ECHO_V2_VF_THREADS 时由帧分派,
//      生产 topk=2048 不触发 (2048 ≤ 2048 走 4 元素路径); topk=4096 形态
//      本帧固定 512 线程下可达 (v2.7 的 1024 线程自适应差异, 见文件头
//      ECHO_V2_VF_THREADS 注释) —— 语义完备性保留) ----
// 拆分动机 (源本头注释平移): noinline 函数帧 = 全部内联展开点之和且与执行
//   路径无关 —— 回退分支与并行路径并帧求和会放大帧峰值, 独立 callee 才能
//   帧隔离。行为与旧 "OpMissCumsum + Step5.SyncGrid + OpSetUpdate" 三步序列
//   逐位一致 (栅栏内化, 少一次 Op 间往返)。无 scanUb (t0 串行扫描不用缓冲)。
// [v3.0 环三 §4-v2 compact 化]: t0 扫描段只写 wsMissRank (missHostPos 全槽
//   写退役 —— 发射段直接从 posGm 读 token, 免中转); 发射段 = MissScanUpdate
//   Emit2 新签名 (compact 写, aslot 读源 = rawSlots[rank] 保持)。P=1 域:
//   rank < nm ≤ admissions 恒成立 ⟹ 无溢出分支。尾清/missCount 由帧级
//   OpCompactTail2 统一承担 (admissions = nm)。
__simt_callee__ __aicore__ inline void OpMissScanSerial2(
    uint32_t row, uint32_t topkDim, uint32_t flatDim, uint32_t effTopk, uint32_t B, uint32_t maxModelLenP1,
    __gm__ int32_t* curSlotsGm, __gm__ int32_t* posGm,
    __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* rawSlotsGm, __gm__ int32_t* htdGm, __gm__ int32_t* dthGm,
    __gm__ int32_t* wsMissRankGm, __gm__ int32_t* wsBase) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t priCols = B + 1u;
    // [v3.0] flat 行距 (curSlots/pos/wsMissRank/rawSlots; P=1 = topkDim 同
    //   值 —— 本函数 P=1 域, P>1 × topkDim>4·VF_THREADS 出支持域 (文件头
    //   登记): 扫描窗 [0, topkDim) = flat 域真身)。aslot 读源 = rawSlots[rank]
    //   (整行弹由 OpAllocPop2 前置 + 本函数内部 SyncGridEntire 收口跨线程 RAW)。
    uint32_t rowOff = row * flatDim;
    if (t == 0u) {
        // t0 串行扫描 (源本平移): wsMissRank = miss 的 exclusive 前缀秩
        int32_t rank = 0;
        for (uint32_t j = 0; j < topkDim; ++j) {
            bool miss = (j < effTopk) && (curSlotsGm[rowOff + j] == ECHO_V2_I32_MAX);
            wsMissRankGm[rowOff + j] = miss ? rank : 0;
            if (miss) rank += 1;
        }
    }
    // 内部全栅栏 (源本平移): wsMissRank (t0 写) → 全线程发射段读 的跨线程
    //   RAW 在本函数内收口 (并行路径无此需求 —— 同线程映射)。
    //   [v3.0] 副职责: 前置 OpAllocPop2 的 rawSlots 写 → 本函数 Emit 读 同点收口。
    SyncGridEntire2(wsBase);
    // 全线程发射段 = 原 OpSetUpdate 逐位 (从 GM 读 wsMissRank/curSlots/pos;
    //   Emit 输入契约见 MissScanUpdateEmit2 注释 —— P=1 域 rank < nm ≤
    //   admissions, 无溢出分支)。
    uint32_t rawRowOff = row * flatDim;   // rawSlots flat 行 (P=1 = row*topkDim)
    uint32_t htdRowOff = row * maxModelLenP1;
    uint32_t dthRowOff = row * priCols;
    for (uint32_t j = t; j < topkDim; j += ECHO_V2_VF_THREADS) {
        bool miss = (j < effTopk) && (curSlotsGm[rowOff + j] == ECHO_V2_I32_MAX);
        int32_t rank = miss ? wsMissRankGm[rowOff + j] : 0;
        int32_t rk = rank < 0 ? 0 : rank;
        int32_t aslot = miss ? rawSlotsGm[rawRowOff + rk] : 0;
        int32_t tok = miss ? posGm[rowOff + j] : 0;
        if (miss) {
            MissScanUpdateEmit2(j, (uint32_t)rk, aslot, tok, rowOff, htdRowOff, dthRowOff, B, maxModelLenP1,
                                curSlotsGm, missTokensGm, missSlotsGm, htdGm, dthGm);
        }
        // hit/padding 位零写 (compact 契约 —— 旧 Emit 的 flat=0/mask=0 退役)。
    }
}

// ===========================================================================
// [v2.9] VF 帧: 一次 asc_vf_call 启动 (壳全部向量序言之后 —— 单次发射纪律,
//   P7 round-8 实测 "壳层多次发射 async 互相踩" 的死路规避), 每线程执行体 =
//   uniform 行循环逐行派发 callee 链 (同事 SparseKvPlanRuntimeVf :409 的
//   "帧行循环 ↔ callee" 两层形态同型 —— 帧体只做 uniform 控制流 + 标量/指针
//   算术, 逐线程 IO 全在 callee; LAUNCH_BOUND = 单帧线程上限, 是帧的概念
//   (P7 round-7 定案: callee 不带))。
// 形参 27 ≤ 同事先例 27 (任务口径 28) —— 削减手法 (全部登记在文件头注释
//   "帧参数预算" 段): 18 GM 指针 + 1 UB 指针 (三段复用 [v3.2.2] 起; bnd 段
//   退役) + 8 标量
//   ([v2.9.3] wGm 形参删除 —— 散射尾区改 lru 直读, 27 → 26;
//   [v3.0 环二] +specPositions (位置环界, 26 → 27 —— flatDim 帧内派生);
//   [v3.0 环三 §4-v2] miss 三件换名 missHostPos/missAllocFlat/missMask →
//   missCount/missTokens/missSlots (三换三, 数量/预算不变; missMask 的
//   uint8 形参消失 —— 三件全 int32); effTopk/rowCount/r/三段切片全部帧内
//   派生 (标量算术 + 指针算术, 同事 :419-426 先例)。
// flags 位域 (壳读 handoff/tiling 后打包 —— 帧体零 GM 读):
//   bit0 = needFree (handoff[bn*2+0], kernel-1 ProcessA 出口写 —— 本块行段
//           fsAny 极性, v2.8 B 侧语义的跨 kernel 等价物; 门控 = 跳过 free 流水线
//           是性能优化件, 正确性双保险 = OpFreePersist2 的 j<fs 行级判定);
//   bit1 = coldSkip (handoff[bn*2+1], 本块冷极性 —— 帧整帧早退: 冷行状态由
//           kernel-1 FreshDispatch 装载体全部直写, 簿记链对冷行零操作才是
//           正确语义 (v2.8 B 侧块级早退同型); 与壳冷门控 ("全非 0 才退") 两级
//           互补 —— 壳门控省全冷的空转 compress, 帧门控跳混合态冷块的簿记);
//   bit2 = specOn (tiling.specEnabled, AllocAppend' 尾零循环门控)。
// 帧行循环 uniform: rowStart/rowEnd/flags 全为标量形参, 全线程一致; 全部
//   分支 (帧冷早退/needFree/topkDim 分派/specPositions 三岔) 条件亦 uniform
//   ⟹ 块内栅栏全员到达合法 (文件头 "同步域账" 段)。
// [v3.0 环三 §4-v2 / v3.1 刀 1+2' / β-2 期 1 / v3.2.2 merge 面 v2] miss 链三岔
//   (全部分派条件 uniform):
//   P>1:  [nm>0 门 [刀 1b], nm==0 跳整链 admissions=0] MergeAdmit' 单 callee
//         (v3.2.2 形态: 边界直读 + 趟① 逐 chunk 4 槽驻留扫 + 1 纯栅栏 (块
//         扫描) → 趟② 驻留发射 + 组内 curSlots 直写, 返回 admissions; 输入
//         = k1-ws 顺产 missPos 有序清单 [B-接口假设]) —— 旧五件 Elect'/
//         B1/Admit'/B2/Patch' 已整体退役;
//   P=1:  MissScan' (单遍, G0 恒等路径, 帧面零新栅栏);
//   串行 (topkDim>4·VF_THREADS, P=1 域): OpAllocPop2 + OpMissScanSerial2
//         (整行弹 + t0 串行扫);
//   三岔汇合 → CompactTail' (-1 尾填 + missCount, 全 P) → FreeUnusedDth'
//   → 行末 SyncGrid' → AllocAppend'。
// ===========================================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_V2_VF_THREADS) inline void EchoV2VfFrame(
    __gm__ int32_t* lruGm, __gm__ int32_t* dthGm, __gm__ int32_t* htdGm,
    __gm__ int32_t* freeGm, __gm__ int32_t* availGm, __gm__ int32_t* fifoGm,
    __gm__ int32_t* posGm, __gm__ int32_t* curSlotsGm, __gm__ int32_t* missCountGm,
    __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* numMissesGm, __gm__ int32_t* freeSizeGm, __gm__ int32_t* freeIdxGm,
    __gm__ int32_t* rawSlotsGm, __gm__ int32_t* wsMissRankGm,
    __gm__ int32_t* missRun0Gm, __gm__ int32_t* countsGm,
    __gm__ int32_t* wsBaseGm, __ubuf__ int32_t* ubBase,
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t topkDim,
    uint32_t maxModelLenP1, uint32_t freeStackSize, uint32_t specPositions, uint32_t flags) {
    // 帧冷早退 (uniform, 尚无任何栅栏 —— 同事 :471 壳层早退同型): 冷块的
    //   surv/hit/freeIdx/counts 照常被壳产出 (compress 空转语义), 但簿记链
    //   零操作 (状态已由 kernel-1 装载体直写)。
    if ((flags & 2u) != 0u) return;
    // ---- 派生标量 (帧内纯算术; tiling.effTopk = min(topkDim,B) 纯函数同值) ----
    const uint32_t effTopk = (topkDim < B) ? topkDim : B;
    const uint32_t flatDim = specPositions * topkDim;   // [v3.0] 展平查询域宽 (P=1 ⟹ topkDim, 全部 flat 寻址同值)
    const uint32_t rowCount = rowEnd - rowStart;   // 行段容量 (行界防御由壳的 rowEnd clamp 承担)
    // ---- TBuf 三段切片 ([v3.2.2 merge 面 v2] 起 bnd 段退役; 帧内指针算术,
    //      同事 :419 先例; 单一源宏/常量与壳 InitBuffer 同族 —— 漂移 = 读错段) ----
    __ubuf__ int32_t* scanUb = ubBase;                       // [0,128) warpTotals 双/四缓冲 (P=1) + MergeAdmit' 扫描
    __ubuf__ int32_t* survUb = ubBase + ECHO_V2_SCAN_TOTAL;  // surv/hit 共享区 [0, rowCount*B)；hit 基址 = +totalK（行内）
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        const uint32_t r = row - rowStart;   // 本核行段内行序 (scanUb 奇偶轮转索引, 与源本行 r 同语义)
        // 行切片 (P7 round-2: 块本地索引 —— 壳写每核私有 TBuf 的本地行段)
        __ubuf__ int32_t* survRow = survUb + r * B;   // [0,totalK) surv，[totalK,+totalHit) hit（callee 内切）
        // ---- 散射 [v2.8 B 侧序]: lru 重建 (v2.7 ClassifyEvict phase C 的
        //      kernel-2 等价物, 规格顺序保持链的第一环; wGm 形参已删
        //      ([v2.9.3]); [v3.1 β-2 期 0] 尾段自拷贝退役 ⟹ Scatter' 只写
        //      K/H 段, 尾区/终态论证见 OpClassifyScatter2 头注释) ----
#ifndef ECHO_V2_ABLATE_SCATTER
        // [44 线 k2 消融] scatter 值下旁路本件（lru K/H 重建散射本体——
        //   ~totalK+totalHit 词 GM strided 写/行；A 段写与 K/H 无重叠 ⟹ 无
        //   WAW 越界，lru 残留仅毒 golden。判定门/毒化面 = 文件头块 scatter 行）。
        OpClassifyScatter2(row, B, lruGm, survRow, countsGm);
#else
        (void)survRow;   // 本值下唯一读者退役的告警抑制
#endif
        // ---- free 流水线 [v2.5]: [needFree] OpFreePersist' ----
        // 门控 = 块级 handoff 极性 (v2.7 的 UB 槽 64 跨 kernel 不可见, kernel-1
        //   出口已落 GM); nv=0 行循环体不执行 ([C1] 语义) —— 正确性双保险。
        if ((flags & 1u) != 0u) {
            // [44 线 k2 消融] freep 值下旁路本件（受害槽清理 + free 推栈本体
            //   ——门控保留；弹栈新段读 freeIdx（compress 产物）与本件无关 ⟹
            //   下游不受毒化。判定门/毒化面 = 文件头块 freep 行）。
#ifndef ECHO_V2_ABLATE_FREEP
            OpFreePersist2(row, flatDim, B, maxModelLenP1, freeStackSize,
                           freeIdxGm, freeSizeGm, numMissesGm, countsGm,
                           availGm, dthGm, htdGm, freeGm);
#endif
        }
        // ---- [v3.0 环三 §4-v2] miss 链三岔 ----
        // 行不变量 (uniform GM 读 —— "帧体零 GM 读" 纪律的登记偏差: numMisses
        //   三岔共用 ([v3.1 刀 1] 起 P>1 门也读, 三读并一), avail/counts 同理;
        //   这些值 kernel 边界可见且行级一致, 读点在各自的写者 (k1) 边界之后,
        //   OpFreePersist2 只读 numMisses 不写 ⟹ 读点提升到三岔前恒等值):
        int32_t availOld = availGm[row];               // 弹栈段分界 (写点仅 AllocAppend' 尾, 在行末栅栏后)
        int32_t nvRow = countsGm[row * 8u + 2u];       // 实际淘汰数 (k1 MaskEmit 写 counts[2])
        if (nvRow < 0) nvRow = 0;
        if (nvRow > (int32_t)flatDim) nvRow = (int32_t)flatDim;
        int32_t availEv = availOld + nvRow;            // 淘汰推栈后的栈顶 (reference ③)
        int32_t nmRow = numMissesGm[row];              // 原始 miss 数 (k1 HitMiss t0 写; = missPos 清单长度 [B-接口假设])
        if (nmRow < 0) nmRow = 0;                      // 毒化防御钳位 (常量关系; 与原分支内钳位同式同值)
        uint32_t admissions;                           // 实际准入数 (reference ④⑤; 三岔各自定型)
        if (topkDim > 4u * ECHO_V2_VF_THREADS) {
            // ---- 串行回退 [P=1 域, 处置见文件头]: 整行弹 + t0 串行扫 (内部
            //      SyncGridEntire 收口 pop→Emit 的 rawSlots RAW); P=1 契约
            //      admissions = nm (fs ≤ 候选数 ⟹ availEv ≥ nm, 溢出不可达)。
            //      P>1 × topkDim>4·VF_THREADS 出支持域 —— golden 必挂 = 响亮失败。----
            OpAllocPop2(row, flatDim, freeStackSize,
                        numMissesGm, countsGm, availGm, freeIdxGm, freeGm, rawSlotsGm);
            OpMissScanSerial2(row, topkDim, flatDim, effTopk, B, maxModelLenP1,
                              curSlotsGm, posGm, missTokensGm, missSlotsGm,
                              rawSlotsGm, htdGm, dthGm, wsMissRankGm, wsBaseGm);
            admissions = (uint32_t)nmRow;   // P=1 = nm (帧级钳位后与原分支内 (nmS<0?0) 同值)
        } else if (specPositions > 1u) {
            // ---- P>1 β-2 期 1 链 ([v3.1 β-2 期 1 2026-11-13 / v3.2.2 merge
            //      面 v2 2026-11-17] MergeAdmit' 单 callee 替换旧五件
            //      Elect'→B1→Admit'→B2→Patch'; 机制/栅栏账/帧账见
            //      OpMissMergeAdmit2 头注释; [B-接口假设] 输入 = k1-ws 顺产
            //      missPos 有序清单 (wsMissRank 段, (token,flat) 字典序,
            //      长度 nm)。P 无关栅栏账 = 本三岔 2 道 (MergeAdmit' 1 纯
            //      + 行末 dcci) vs 旧链 5 道 (B1/B2/行末 dcci ×3 + 纯 ×2),
            //      vs v1 的 2P+1 道。
            //      [v3.1 刀 1] 零 miss 行早退: nm==0 ⟹ 跳整链, admissions=0
            //      —— 与跑空链**恒等** (MergeAdmit' 两趟零谓词零发射, 清单
            //      空窗; CompactTail 全清 + FreeUnusedDth/AllocAppend 的
            //      admissions=0 退化形态与空链终态逐字同值); nm 门 uniform
            //      (行级一致量) ⟹ callee 内 1 道纯栅栏 [v3.2.2 起] 全员同跳
            //      无发散; 门在块级 sync 语义下按行跳安全 (每行恰一块处理)。----
            uint32_t nmU = (uint32_t)nmRow;                 // 清单长 = nm [B-接口假设: numMisses = missPos 条目数]
            if (nmU > flatDim) nmU = flatDim;               // 毒化防御上钳 (正常恒 nm ≤ flatDim; 派生值 vs 形参)
            // [2026-11-18 P=8] 两 run 切分：nm0 = chunk0 条目数（k1 missRun0Gm），
            //    第二段从前四行之后开始，尾段可有 1 到 4 行。
            uint32_t nm0 = nmU;
            uint32_t run1Off = 0u;
            if (specPositions > 4u) {
                int32_t n0 = missRun0Gm[row];
                if (n0 < 0) n0 = 0;
                if (n0 > (int32_t)nmU) n0 = (int32_t)nmU;
                nm0 = (uint32_t)n0;
                run1Off = 4u * topkDim;
            }
            admissions = 0u;                                 // nm==0 早退 = 空链恒等形态
#ifndef ECHO_V2_ABLATE_MERGE
            if (nmU > 0u) {
                admissions = OpMissMergeAdmit2(row, flatDim, B, maxModelLenP1,
                                              freeStackSize, availOld, availEv, nmU,
                                              nm0, run1Off,
                                              posGm, curSlotsGm, missTokensGm, missSlotsGm,
                                              rawSlotsGm, htdGm, dthGm, freeIdxGm, freeGm,
                                              wsMissRankGm, scanUb,
                                              // [2026-11-17 接手修复] d4 (rank 域写流合并)
                                              //   只落了 callee 侧 staging 形参, 帧/壳的
                                              //   staging 段 (ECHO_V2_STG_OFF/STG_ON) 与壳
                                              //   MTE 突发从未接线 —— 按本件注释的
                                              //   "W=0 = staging 旁路" 契约显式传入:
                                              //   (uint32_t)rank < 0 恒假 ⟹ compact 双写全
                                              //   走 GM 直写 = d4 前逐字行为 (值等价,
                                              //   只是少了 UB staging 的写流合并)。
                                              //   d4 补全时把这里换成帧内 stg 切片 + W。
                                              (__ubuf__ int32_t*)nullptr,
                                              (__ubuf__ int32_t*)nullptr, 0u);
            }
#else
            // [44 线 k2 消融] merge 值下旁路准入链（趟①/②+块扫描+弹栈+Emit+
            //   越窗延伸）。**admissions 规模保真** = min(nm, availEv)（去重值
            //   不可得的钳位上界；恒等式 rbBase+availEv=B 保证 AllocAppend' A
            //   段写界内【A 段 base+j 无钳位的信任前提】⟹ 下游三件规模与正常
            //   轮同量级、消融差 = 准入链本体——传 0 会把尾填上浮/A 段清零混
            //   进差值，弃。判定门/毒化面 = 文件头块 merge 行）。
            admissions = (nmU > (uint32_t)availEv) ? (uint32_t)availEv : nmU;
            (void)scanUb; (void)availOld;   // 两准入 callee 退役后的告警抑制（函数级一次即够）
#endif
        } else {
            // ---- P=1 单遍 (G0 恒等路径): 谓词 = miss (行内 topk 唯一性 ⟹
            //      恒 fresh, 免 htd 读), 弹栈/发射几何 = v2.9 逐字; admissions
            //      = min(nm, availEv) (P=1 契约恒 = nm, 钳位为防御形态) ----
            uint32_t dedup = (uint32_t)nmRow;                // P=1: 行内 pos 不重复契约 ⟹ dedup = nm (帧级钳位同值)
            admissions = (dedup > (uint32_t)availEv) ? (uint32_t)availEv : dedup;   // 溢出钳位 (reference ⑤)
            // [44 线 k2 消融] merge 值下 P=1 侧旁路 MissScan'（mtp=0 轮同旋钮
            //   复用；admissions 原式不动 = 规模保真——下游三件规模与正常轮
            //   同量级。判定门/毒化面 = 文件头块 merge 行）。
#ifndef ECHO_V2_ABLATE_MERGE
            OpMissScanUpdate2(row, r, topkDim, flatDim, effTopk, B, maxModelLenP1,
                              freeStackSize, availOld, availEv, admissions,
                              curSlotsGm, posGm, missTokensGm, missSlotsGm,
                              rawSlotsGm, htdGm, dthGm, freeIdxGm, freeGm, scanUb);
#endif
        }
        // ---- [v3.0 环三 §4-v2] compact 尾填 + missCount (全 P 三岔汇合点) ----
        // [44 线 k2 消融] tail 值下旁路本两件（compact -1 尾填 + missCount +
        //   freed-unused dth 补写——尾段数据面。(flatDim−admissions)×2 词/行
        //   尾填 = A7"诚实登记交 G3 实测"的未测大面。判定门/毒化面 = 文件头块
        //   tail 行）。
#ifndef ECHO_V2_ABLATE_TAIL
        OpCompactTail2(row, flatDim, admissions, missCountGm, missTokensGm, missSlotsGm);
        // ---- 过淘汰 fixup: freed-unused 的 dth 失效 (P=1 恒空区间早退) ----
        OpFreeUnusedDth2(row, flatDim, B, admissions, freeIdxGm, countsGm, dthGm);
#else
        (void)missCountGm;   // 本值下唯一读者退役的告警抑制
#endif
        // ---- 行末 SyncGrid' (职责收窄版, v2.7 Step3 SyncGrid 的 v3.0 等价物,
        //      §4-v2 核对后保级 —— 账见文件头 "栅栏几何" 段): rawSlots 写
        //      (发射线程各写 rank 槽) → AllocAppend' strided 读 的块内跨线程
        //      GM RAW + 弹栈 availOld 读 → t1 尾写 WAR; rbBase 职责已由 kernel
        //      边界承担 (AllocAppend' 读 counts[3])。P=1 = 现行行末栅栏原位
        //      逐道恒等 ----
        // [44 线 k2 消融] sync 值下旁路本栅栏（syncthreads×2 + t0 dcci_entire
        //   ——CLAUDE.md 点名的行末 dcci 消融面，栅栏/dcci 份额直读）。帧内
        //   RAW 裸奔仅毒化值无越界面（跨 kernel 可见性由 kernel 尾默认 DCCI
        //   收口）；判定门/毒化面 = 文件头块 sync 行。
#ifndef ECHO_V2_ABLATE_SYNC
        SyncGridEntire2(wsBaseGm);
#endif
        // ---- Step 4 [v2.7]: lru 尾段追加 + fifo/avail 折叠 (A 段长 =
        //      admissions; 尾零门 = specOn || nv>admissions, 对账点 c) ----
        // [44 线 k2 消融] alloc 值下旁路本件（A 段追加 + 尾零 + fifo/avail
        //   折叠——装载/驱逐执行面。avail 不更新仅毒化下一 invocation 的读
        //   值（值域合法旧值，无越界面）。判定门/毒化面 = 文件头块 alloc 行）。
#ifndef ECHO_V2_ABLATE_ALLOC
        OpAllocAppend2(row, B, flatDim, (flags >> 2) & 1u, admissions,
                       lruGm, rawSlotsGm, countsGm, fifoGm, availGm);
#else
        (void)fifoGm;   // 本值下唯一读者退役的告警抑制
#endif
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// [v2.9] kernel-2 壳 (混合基座的向量半): tiling GM 直读 (同事外壳同款,
//   kernel-1 读的是同一 tilingDev 缓冲, 值恒等) + workspace 段推进 + 冷门控
//   + TPipe/TQue/TBuf + 行循环 compress + 一次 asc_vf_call。
// 形参 = **全 GM_ADDR、零传值标量** (母本 compress 纪律: 传值标量经 <<<>>>
//   装配到设备形参在本仓无先例, 首轮构建不赌未验证形态; host 侧 dynUB 所需
//   的 B/topkDim/rowsPerCore 留在 launch 函数形参, 纯 C++ 函数调用无设备装配)。
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void echo_v2_kernel2(
    GM_ADDR lru, GM_ADDR dth, GM_ADDR htd, GM_ADDR free, GM_ADDR avail, GM_ADDR fifo,
    GM_ADDR pos, GM_ADDR curSlots, GM_ADDR missCount, GM_ADDR missTokens,
    GM_ADDR missSlots, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    const uint32_t blockId = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
    // tiling GM 直读 (壳层合法; 本 kernel 需要的字段子集 —— spl/resetMask/
    // fresh/spec 前缀段等 kernel-1 专属字段不读):
    const __gm__ ascend_kernel::EchoLruTiling* tilingGm =
        reinterpret_cast<const __gm__ ascend_kernel::EchoLruTiling*>(tiling);
    // [v3.0 环二] 行域切换 (第五镜像, kernel.h Init 的 R 拆分同步点): R = numRequests
    //   (kernel 行域 —— 状态段/掩码段/行分块的行基), numTokens = 张量域 (flat
    //   查询 scratch 段行基 = requests×flatDim)。P=1 两域同值 ⟹ 段偏移/行分区
    //   数值恒等 (G0 基线不受扰)。flatDim = P·topkDim (帧的 flat 寻址同源)。
    const uint32_t R = tilingGm->numRequests;       // [v3.0] kernel 行域 (request 数; P=1 与 numTokens 同值)
    const uint32_t numTokens = tilingGm->numTokens; // [v3.0] 张量域 (token 行数 = requests×P)
    const uint32_t B = tilingGm->topkBufferB;      // 压缩域宽 (= capacity)
    const uint32_t topkDim = tilingGm->topkDim;    // freeIdx 行宽 (= topk)
    const uint32_t maxModelLenP1 = tilingGm->maxModelLenP1;
    const uint32_t freeStackSize = tilingGm->freeStackSize;
    const uint32_t rowsPerCore = tilingGm->rowsPerCore;
    const uint32_t tailRows = tilingGm->tailRows;
    const uint32_t specOn = tilingGm->specEnabled;
    const uint32_t specPositions = tilingGm->specPositions;   // [v3.0] P (位置环界)
    const uint32_t flatDim = specPositions * topkDim;         // [v3.0] 展平查询域宽 (P=1 = topkDim)

    // ---- workspace 段推进 (kernel-2 壳的段定位单一源) ----
    // **逐字镜像 kernel.h EchoLruKernel::Init 的切段代码** (同 tiling 输入、
    //   同推进序/系数/对齐 idiom —— 两份设备侧代码可逐行对照; 改任一处必须
    //   两处同步, 另有 launch.h EchoWorkspaceLayoutOf / compare.py 两处 host
    //   镜像 (三镜像同步义务见 kernel.h Init 注释), 本处 = kernel-2 侧第四
    //   副本的登记)。wsCumsum/pushCount/numHits 三段本 kernel 不用 (numHits
    //   的读者职责由 counts[3] 承接, 见 OpAllocAppend2 头注释) 但推进照做
    //   (保持后续段偏移恒等); 尾部 [ECHO_PERF_STEP] 打点区基址不推进 (本 TU
    //   零打点, 环三工具链若加打点再同步镜像)。
    // [v3.0 环二] freeIdx/rawSlots/wsMissRank 三段行基 = numTokens*topkDim
    //   (= requests×flatDim, flat 查询窗 —— kernel.h Init 环一切段的镜像);
    //   其余段行基 = R (request 域)。P=1: numTokens == R ⟹ 全部数值恒等。
    __gm__ int32_t* ws = reinterpret_cast<__gm__ int32_t*>(workspace);
    uint32_t o = 0;
    o += R * (B + 1u);    // wsCumsum (spec 路径前缀和暂存; kernel-1 读写, 本 kernel 跳过)
    o += R;               // pushCount (同上)
    o += R;               // numHits/rbBase (kernel-1 MaskEmit t0 写; 本 kernel 读 counts[3] 同值段)
    __gm__ int32_t* numMissesGm = ws + o; o += R;
    __gm__ int32_t* missRun0Gm = ws + o; o += R;   // [P=8] k1 chunk0 nm (两 run 切分)
    __gm__ int32_t* freeIdxGm = ws + o; o += numTokens * topkDim;   // [v3.0] token 域; 壳 compress 写 → VF 读 (P7-A)
    __gm__ int32_t* freeSizeGm = ws + o; o += R;
    __gm__ int32_t* rawSlotsGm = ws + o; o += numTokens * topkDim;  // [v3.0] token 域; 发射环写 → AllocAppend' 读 (行末栅栏)
    __gm__ int32_t* wsMissRankGm = ws + o; o += numTokens * topkDim;   // [v3.0] token 域 (段大小 numTokens·topk = requests·flatDim); [v3.1 β-2 期 1] P>1 missPos 有序清单载体 (写者 = k1-ws 顺产 [B-接口假设, 接口对齐轮核对; 旧 Elect' 趟 ③ 写者已退役] / 读者 = MergeAdmit', 与串行回退帧行三岔互斥) + 串行回退 rank 用 (生产不触发)
    o = (o + 7u) & ~7u;   // 32B 段基址对齐 (masks 段; Init 的对齐 idiom —— MTE 整窗载入合法前提)
    const uint32_t nWords = (B + 31u) / 32u;        // 词/路 = ceil(B/32); B=4096 → 128 (母本同源)
    const uint32_t maskRowElems = 3u * nWords;      // masks 行距; B=4096 → 384 (母本同源)
    __gm__ int32_t* masksGm = ws + o; o += R * maskRowElems;
    __gm__ int32_t* countsGm = ws + o; o += R * 8u;
    // [v2.9.3] w 段 (原 o += R*B, kernel-1 的 lru 行对齐拷贝) 已删 —— 壳
    //   CopyIn 改 MTE 直读 lru 行 (行距对齐化, 见下方 wQ/CopyIn 注释);
    //   第四镜像同步 (kernel.h Init / launch.h / compare.py) 同步删段。
    __gm__ int32_t* handoffGm = ws + o;   // blockNum×2 词 ([bn*2+0]=needFree [bn*2+1]=coldSkip)
    // counts GM 标量直读基址 (母本同步域论证照搬: TQue DeQue 的同步域 =
    //   MTE↔Vector, 标量读不在保证范围 (P5 同型); GM 直读 = params 读同型
    //   (P1-P5 入口全验证) + launch 边界保证 kernel-1 写入可见 (v2.6
    //   init→decode 同款论证); counts 8 词/行 L2 常驻, 标量读远廉于 8 词 DMA)。
    const __gm__ int32_t* cntScalar = countsGm;

    // ---- 冷门控 [任务定案极性]: 全部 blockNum 个 coldSkip 词 ([bn*2+1]) 皆
    //      非 0 才整 kernel 早退 ----
    // 极性论证 (母本 compress 头注释同源): 触发态 = 全冷 (kernel-1 所有块走
    //   FreshDispatch 快路径, cold_reset) 或 debug cutoff 截断 A 后 handoff 的
    //   整体毒化 (I32_MAX 非 0)。**为什么不是 "任一非 0 即退"**: 混合态 (部分
    //   块冷) 下暖行的 surv/hit/freeIdx 仍需本壳压缩 —— 任一非 0 即退会静默
    //   跳过它们 → VF 暖块的散射读陈旧 scratch = 静默数据损坏; 全非 0 ⟹ 不
    //   存在暖行, 早退安全。冷块的簿记跳过由帧级 flags bit1 承担 (两级门控
    //   互补, 见帧注释)。正确性不依赖本门 (第二层防线 = kernel-1 冷出口的
    //   OpColdScratchZero 已把冷行 masks/counts 零化, 零掩码 = compress 空转
    //   语义自洽); 门只省全冷路径的空 launch 正文成本。加载值 vs 常量 0 的
    //   比较, §7.6.3 安全形态。外层 AIV 标量分支, 未进入任何向量段 (同事
    //   :471 同型)。
    bool allCold = true;
    for (uint32_t bn = 0; bn < blockNum; ++bn) {
        if (handoffGm[bn * 2u + 1u] == 0) {
            allCold = false;
            break;
        }
    }
    if (allCold) return;

#ifdef ECHO_V2_ABLATE_NOOP
    // [44 线 k2 消融] noop = 整 kernel 全跳（TPipe/compress 行循环/VF 帧全
    //   短路）——读数 = prologue 地板（InitSocState/tiling GM 直读/段推进/
    //   冷门控 + kernel 尾），26.27 − noop = k2 执行结构总份额；k1 noop 轮5
    //   同款（ECHO_WS_ABLATE=noop 先例）。变体（二分 TPipe 机制）= 本 return
    //   挪 InitBuffer 后。⚠ golden 全挂（零输出），perf-only。(void) 群 = 早退
    //   后 set-but-unused 局部量的告警抑制（k1 noop 同款）。
    (void)numMissesGm; (void)freeIdxGm; (void)freeSizeGm; (void)rawSlotsGm;
    (void)wsMissRankGm; (void)masksGm; (void)cntScalar; (void)blockId;
    (void)maxModelLenP1; (void)freeStackSize; (void)rowsPerCore; (void)tailRows;
    (void)specOn; (void)flatDim;
    return;
#endif

    // ---- 行分区 [与母本的差异点, 见文件尾 "行分区论证"] ----
    const uint32_t startRow = blockId * rowsPerCore;
    const uint32_t rowCount = (blockId == blockNum - 1u) ? tailRows : rowsPerCore;
    // rowEnd = 行段上界 clamp 到 R (源本各 Op "row >= R break" 防御的帧级等价物
    //   —— 数学上行段不越 R (plugin Check: (blocks-1)*chunk < rows), 防御照抄)
    uint32_t rowEnd = startRow + rowCount;
    if (rowEnd > R) rowEnd = R;

    // ---- [v2.9] 本块 handoff 双词的壳层读 (帧 flags 的打包源; GM 标量读 =
    //      params 读同型已验证形态; 逐块 1:1 —— kernel-1 的 needFree 是本核
    //      行段 fsAny, 与本块行分区 (rowsPerCore 连续分段) 同域 1:1 对应) ----
    const uint32_t needFree = (handoffGm[blockId * 2u + 0u] != 0) ? 1u : 0u;
    const uint32_t coldSkip = (handoffGm[blockId * 2u + 1u] != 0) ? 1u : 0u;
    const uint32_t flags = needFree | (coldSkip << 1) | (specOn << 2);

    // ---- TPipe / TQue / TBuf (母本 probe 定案几何 + 输出侧两改) ----
    // 入 2 路 VECIN num=1 (载入即消费): lru 行[B 词, [v2.9.3] MTE 直读 lru
    //   (原 w scratch 载入已随刀③ 退役)] + masks[3*nWords 词];
    // 出 1 路 VECOUT num=2 (P2 教训: MTE3 在途与下一行 V 写的复用防护):
    //   freeIdx[topkDim 词] —— GM 终值写回 (任务指定);
    // TBuf 1 段 VECCALC (任务指定 "TBuf 2 段" 的合并实现): 三段 [v3.2.2
    //   merge 面 v2] 起 [scan 128 | surv rpc*B | hit rpc*B] ([β-2 期 1] 曾
    //   四段含 bnd 512, 随边界直读退役) —— surv/hit UB 私产不落 GM (P7-B
    //   裸形态: V 写不入队, __ubuf__ 指针传帧); scan 段 = VF 帧 MissScan' 的
    //   warpTotals (容量/布局/轮转语义 = 源本 v2.5 scanScratch [0,128))。
    //   合并为单 TBuf 的动机 = 帧参数预算 (单 __ubuf__ 指针多段复用, 26 ≤ 28;
    //   帧内指针算术切片 —— 同事 :419 先例)。
    // InitBuffer 尺寸 = 运行时值 (sparse_kv_plan localMemoryBytes 同款);
    // 各段 num×字节之和 ≡ 文件尾 echo_v2_ub_bytes (单一源在本 TU —— TPipe
    //   预算与 <<<>>> 第二实参必须同值)。
    // [surv/hit 复用防护不需要 TQue num=2]: 行 r+1 的 V 写 (GatherMask) 与
    //   行 r 无重叠 (不同行区), 读出者 = kernel 尾的异步 VF (TPipe 栈对象
    //   生命周期覆盖异步 VF 执行 —— P7/同事先例; kernel 尾 TPipe 析构只做
    //   簿记 + 管线下发 barrier, 不清 UB 内容)。
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> wQ;      // lru 行载入 (MTE 直读; wT 名随母本保留, GatherMask src)
    AscendC::TQue<AscendC::TPosition::VECIN, 1> maskQ;   // 三路位掩码 (载入)
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> fullQ;  // freeIdx 终值写回 (num=2)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;    // scan/surv/hit 三段 (VF 私产; [v3.2.2 merge 面 v2] bnd 段退役)
    pipe.InitBuffer(wQ, 1, B * sizeof(int32_t));
    pipe.InitBuffer(maskQ, 1, maskRowElems * sizeof(uint32_t));
    pipe.InitBuffer(fullQ, 2, topkDim * sizeof(int32_t));
    pipe.InitBuffer(ubBuf, ECHO_V2_UB_ELEMS(rowCount, B) * sizeof(int32_t));

    // [坑④ 母本纪律] DataCopyPad 的 GM 侧形参须为 GlobalTensor 对象
    //   (SetGlobalBuffer + operator[] 切片; 裸 __gm__ 指针下标不匹配任何重载)。
    // [v2.9.3] w 源退役: wGmT (workspace w 段) → lruGmT (lru 张量本体)。
    //   CopyIn 窗 = lru 行 [0,B) (数据区, 垫区 [B,B+8) 不进 UB); 源行基址
    //   row*ECHO_LRU_ROW_PITCH(B) 的 4104×4B=16416B 恰 32 倍数 + 张量基址
    //   (NPU 分配粒度 ≥256B) 对齐 ⟹ 每行 32B 对齐, MTE 对齐整窗搬运合法
    //   —— 这是刀③ (lru 行距对齐化) 的全部意义: 无此垫则 4097×4B % 32 = 4,
    //   直读即 MTE 禁忌 (kernel.h 文件头 [v2.9.3] 块)。
    AscendC::GlobalTensor<int32_t> freeGmT;
    freeGmT.SetGlobalBuffer(freeIdxGm);
    AscendC::GlobalTensor<int32_t> lruGmT;
    lruGmT.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lru));
    AscendC::GlobalTensor<uint32_t> masksGmT;
    masksGmT.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(masksGm));

    // 对齐整窗搬运 (blockLen = 行宽字节 —— 源/目的行距全 32B 对齐, 母本同款
    //   论证; [v2.9.3] lru 源的行距对齐依据见上)。blockLen 为运行时值: 显式
    //   static_cast (母本 P3 的收窄修法)。
    AscendC::DataCopyExtParams cpW{1, static_cast<uint32_t>(B * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padW{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpMask{1, static_cast<uint32_t>(maskRowElems * sizeof(uint32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint32_t> padMask{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpFree{1, static_cast<uint32_t>(topkDim * sizeof(int32_t)), 0, 0, 0};

    // TBuf 的 UB 视图 (壳行循环写 surv/hit 共享行区; 帧经 GetPhyAddr 传指针)
    AscendC::LocalTensor<int32_t> ubT = ubBuf.Get<int32_t>();

    // ---- 壳行循环: compress (母本 c622344 echo_lru_compress_kernel 逐字为
    //      底, 三改: ①行分区 grid-stride → rowsPerCore 连续分段 (文件尾
    //      "行分区论证"); ②surv/hit 不 CopyOut —— GatherMask dst = TBuf 行区
    //      切片, 不 EnQue 不出队, P7-B 裸形态; ③[v2.9.3] w 源 = lru 直读) ----
#ifndef ECHO_V2_ABLATE_EMIT
    // [44 线 k2 消融] emit 值下整段跳本循环（k1 掩码发射产物的消费/压缩面:
    //   MTE2×2 + GatherMask×3 + padding/尾零 + MTE3；TPipe 与 VF 帧照常——
    //   帧读 surv/hit/freeIdx 垃圾全界内【counts/槽位/栈号钳位族】, 判定门
    //   与毒化面 = 文件头 ECHO_V2_ABLATE 块 emit 行）。perf-only, golden 必挂。
    for (uint32_t r = 0; r < rowCount; ++r) {
        const uint32_t row = startRow + r;
        if (row >= R) break;   // 源本 break-at-R 防御 (rowEnd clamp 双保险)
        // CopyIn ×2 (MTE2 对齐整窗; DeQue 完成事件掩护后续读 —— 母本 verbatim;
        //   [v2.9.3] w 源 = lru 行直读 (行基址 = row*PITCH, 对齐论证见
        //   lruGmT 注释), GatherMask src 仍 wT (载入后的 UB) —— 不变)
        AscendC::LocalTensor<int32_t> wT = wQ.AllocTensor<int32_t>();
        AscendC::DataCopyPad(wT, lruGmT[row * ECHO_LRU_ROW_PITCH(B)], cpW, padW);
        wQ.EnQue(wT);
        wT = wQ.DeQue<int32_t>();
        AscendC::LocalTensor<uint32_t> maskT = maskQ.AllocTensor<uint32_t>();
        AscendC::DataCopyPad(maskT, masksGmT[row * maskRowElems], cpMask, padMask);
        maskQ.EnQue(maskT);
        maskT = maskQ.DeQue<uint32_t>();

        // counts 标量直读 (行内 [0]=totalCand [2]=victims [5]=fsClamp; 同步域
        //   论证见上)。毒化钳位 (debug cutoff 截断 kernel-1 时读 I32_MAX ——
        //   不钳位则 padding 循环/零尾/CopyOut 窗越界; 正常值域内钳位零影响;
        //   钳位形态 = 范围比较 (非 eq/ne), §7.6.3 安全形态 —— 母本逐字):
        int32_t totalCand = cntScalar[row * 8u + 0];
        int32_t victims = cntScalar[row * 8u + 2];
        int32_t fsClamp = cntScalar[row * 8u + 5];
        // [2026-11-18] surv/hit 共享区：H 段 dst 基址 = surv 基址 + totalK。
        //   totalK/rbBase 的钳位与 OpClassifyScatter2 逐字同源（毒化域界安全）。
        int32_t rbBase = cntScalar[row * 8u + 3];
        int32_t totalK = cntScalar[row * 8u + 4];
        if (totalCand < 0) totalCand = 0;
        if (totalCand > (int32_t)B) totalCand = (int32_t)B;
        if (fsClamp < 0) fsClamp = 0;
        // [2026-11-20 union-test 修复] victim 窗口 = flatDim（P·topk），不再按
        //   B 分档：raw miss 是**按位置累计**（跨位置重复 token 可重复计数），
        //   P≤4 时同样可能 > topk（如 mtp3/hit50 raw≈4.1K）。旧 fsWin=topk
        //   会把 fsClamp 截断，导致受害者/状态不符（union-test hit50/75 复现）。
        //   flatDim > B 的“过淘汰”档（如 P=4/cap4096）物理上放不下整窗，
        //   仍退回 topk 旧路径并保留原钳位。
        const int32_t fsWin = (flatDim <= static_cast<uint32_t>(B))
                                  ? static_cast<int32_t>(flatDim)
                                  : static_cast<int32_t>(topkDim);
        if (fsClamp > fsWin) fsClamp = fsWin;
        if (victims < 0) victims = 0;
        if (victims > totalCand) victims = totalCand;
        if (victims > fsClamp) victims = fsClamp;
        if (rbBase < 0) rbBase = 0;
        if (rbBase > (int32_t)B) rbBase = (int32_t)B;
        if (totalK < 0) totalK = 0;
        if (totalK > rbBase) totalK = rbBase;

        // [v2.9 输出侧改] surv/hit 的 dst = TBuf 行区切片 (本地行段 r —— 与
        //   VF 帧切片同一布局, 单一源函数族 EchoV2Ub*; 行区不重叠 ⟹ 无 TQue
        //   复用防护需求)。GatherMask dst 是 TBuf tensor 切片 = P7 zeroBuf
        //   (TBuf VECCALC + V 指令) 的同类先例; 若首轮构建报 dst 侧形态错,
        //   回退预案 = 改 TQue VECOUT Alloc 不入队 (P7 bQ 裸模式 —— "与
        //   TBuf.Get 等价, 同池同址", probe 注释定案), 勿动其余结构。
        if (B > 8192u || (flatDim > topkDim && flatDim <= static_cast<uint32_t>(B)
                          && fsClamp > static_cast<int32_t>(topkDim))) {
            // ---- victim 窗口 = flatDim：route0 先落共享 ubT（B 词），
            //   padding/尾零后整窗 MTE3 到 freeIdx；MTE3_V 回收该区给
            //   surv/hit（共享布局 hit@+totalK 不变）。
            //   [2026-11-20] 条件从 B>8192 扩到“P>1 且 fsClamp>topk”：
            //   只有 raw miss 超过 topk 的行才需要 flatDim 全窗；fsClamp≤topk
            //   的常规 full 系列仍走原快路径（避免 MTE3_V 往返的 ~3 μs 代价）。
            AscendC::LocalTensor<int32_t> routeT = ubT[ECHO_V2_SCAN_TOTAL];
            uint64_t rsvd0 = 0;
            AscendC::GatherMask(routeT, wT, maskT[0], true, B,
                                AscendC::GatherMaskParams(1, 1, 8, 0), rsvd0);
            AscendC::PipeBarrier<PIPE_V>();
            const int32_t winFlat = (int32_t)flatDim;   // ≤ B（plugin 形状门）
            // padding [victims, fsClamp)（正常域 victims==fsClamp ⟹ 空循环）
            for (int32_t j = victims; j < fsClamp; ++j) {
                routeT.SetValue((uint32_t)j, (int32_t)B + 1 + (j - totalCand));
            }
            // 尾零 [fsClamp, winFlat)：头段 ≤7 标量 + 对齐体段 Duplicate
            if (fsClamp < winFlat) {
                const int32_t tailStart = fsClamp;
                const int32_t tailAlign = (fsClamp + 7) & ~7;
                for (int32_t j = tailStart; j < tailAlign && j < winFlat; ++j) {
                    routeT.SetValue((uint32_t)j, 0);
                }
                if (tailAlign < winFlat) {
                    AscendC::Duplicate(routeT[(uint32_t)tailAlign], 0,
                                       (uint32_t)(winFlat - tailAlign));
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            // V/Duplicate + 标量 padding → MTE3（两个源域各一道）
            EchoV2VectorToMte3(pipe);
            EchoV2ScalarToMte3(pipe);
            AscendC::DataCopyExtParams cpFreeBig{
                1, static_cast<uint32_t>(winFlat * static_cast<int32_t>(sizeof(int32_t))), 0, 0, 0};
            AscendC::DataCopyPad(freeGmT[row * flatDim], routeT, cpFreeBig);
            // MTE3 读完 ubT → 才可复用给 surv/hit（V 写）
            EchoV2Mte3ToVector(pipe);
            AscendC::LocalTensor<int32_t> survT = ubT[ECHO_V2_SCAN_TOTAL + r * B];
            AscendC::LocalTensor<int32_t> hitT =
                ubT[ECHO_V2_SCAN_TOTAL + r * B + (uint32_t)totalK];
            uint64_t rsvd1 = 0;
            AscendC::GatherMask(survT, wT, maskT[nWords], true, B,
                                AscendC::GatherMaskParams(1, 1, 8, 0), rsvd1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::GatherMask(hitT, wT, maskT[2u * nWords], true, B,
                                AscendC::GatherMaskParams(1, 1, 8, 0), rsvd1);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
        AscendC::LocalTensor<int32_t> survT = ubT[ECHO_V2_SCAN_TOTAL + r * B];   // 共享区基址（scan 头部段后直起，单一源 ECHO_V2_SCAN_TOTAL）
        AscendC::LocalTensor<int32_t> hitT = ubT[ECHO_V2_SCAN_TOTAL + r * B + (uint32_t)totalK];   // H 段 = 共享区 + totalK
        // GatherMask ×3 (P3-verified 几何 verbatim: reduceMode=true +
        //   GatherMaskParams(1,1,8,0) + domain = B; mask src1 = 三路切片
        //   route*nWords 自然 32B 对齐; dst int32 配 uint32 mask —— 文档硬
        //   约束)。每路后 PipeBarrier<PIPE_V> (GatherMask 是 V 操作,
        //   api-gathermask.md 硬约束)。
        AscendC::LocalTensor<int32_t> fullT = fullQ.AllocTensor<int32_t>();
        uint64_t rsvdCnt = 0;   // 选中计数 (probe §6.2 定案; 生产无诊断消费者, API 出参必填故保留)
        AscendC::GatherMask(fullT, wT, maskT[0], true, B,
                            AscendC::GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::GatherMask(survT, wT, maskT[nWords], true, B,
                            AscendC::GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::GatherMask(hitT, wT, maskT[2u * nWords], true, B,
                            AscendC::GatherMaskParams(1, 1, 8, 0), rsvdCnt);
        AscendC::PipeBarrier<PIPE_V>();

        // freeIdx padding + 零尾 (母本语义 verbatim; fsClamp 逐行 = counts[5]):
        //   [victims, fsClamp) 写 B+1+(j−totalCand) (真实 Op 的 padding 语义;
        //   窗宽 = fs−victims ≤ fs ≤ 2048 且典型 ≤ 数百, 标量路径量级无害——
        //   向量化候选 = ArithProgression, 登记菜单不动本轮);
        //   [fsClamp, topkDim) 清零——**[v2.9.1 修 2026-11-02] 下对齐切分
        //   (通用, 任意 fsClamp)**: 头段 [fsClamp, align8) ≤ 7 元素标量写
        //   (上界常数, 与 fs 无关), 体段 [align8, topkDim) 起点必然 8 元素
        //   对齐 → 一次 Duplicate。原两路 if/else (对齐走向量/未对齐全标量)
        //   是通用设计缺陷: fsClamp 是运行时数据值 (每行 miss 数), 90pct
        //   场景 miss=205 (205%8=5) → 1843 次逐元素 SetValue/行 → k2 反常
        //   +6.44 μs (v2.8 C 核同指纹 11.62 vs 3.91 μs; owner 判读: 命中率
        //   单调性被数据依赖的对齐运气破坏)。修后任意 fs (0/205/267/512/…)
        //   同一路径, 标量代价上界 7; probe P6 尾区拷贝的下对齐同型
        //   (rbBase&~7, §6.5 round-2)。fsClamp==topkDim 时窗空, guard 免
        //   one-past-end; 对齐头段零长时直接进体段。
        for (int32_t j = victims; j < fsClamp; ++j) {
            fullT.SetValue(static_cast<uint32_t>(j), (int32_t)B + 1 + (j - totalCand));
        }
        if (fsClamp < static_cast<int32_t>(topkDim)) {
            const int32_t tailStart = fsClamp;
            const int32_t tailAlign = (fsClamp + 7) & ~7;   // 下对齐 (≥ fsClamp, ≤ fsClamp+7)
            for (int32_t j = tailStart; j < tailAlign && j < static_cast<int32_t>(topkDim); ++j) {
                fullT.SetValue(static_cast<uint32_t>(j), 0);   // 头段: ≤ 7 次标量
            }
            if (tailAlign < static_cast<int32_t>(topkDim)) {
                AscendC::Duplicate(fullT[static_cast<uint32_t>(tailAlign)], 0,
                                   static_cast<uint32_t>(static_cast<int32_t>(topkDim) - tailAlign));
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // CopyOut ×1 (freeIdx flat 行 [row*flatDim, +topkDim): victim 压缩 + padding
        //   + 尾零, 窗宽 = topkDim 词 (fullQ/CP 窗不变); [v3.0 环二] 行基
        //   row*flatDim (flat 查询窗行距, P=1 = row*topkDim 同值)。行尾
        //   [topkDim, flatDim) 残留旧值 —— 消费者只读 [0, nv) ⊆ [0, topkDim)
        //   (对账点 b 后全链不触 padding/尾段; 登记为壳侧死写清理菜单项)。
        //   EnQue 建立 V→MTE3 事件 (晚于标量 padding/Duplicate 收口 ⟹ MTE3 见
        //   两者), num=2 覆盖在途与下一行 V 写 —— 母本 verbatim)。MTE3 发出后
        //   不等 (最后一行发出后立即 asc_vf_call —— 壳 MTE3 写 GM → VF 读 =
        //   P7-A 零成本裸通, 竞态形态即被测已过 形态)。surv/hit 不 CopyOut
        //   (UB 私产, 见 TBuf 注释)。
        fullQ.EnQue(fullT);
        fullT = fullQ.DeQue<int32_t>();
        AscendC::DataCopyPad(freeGmT[row * flatDim], fullT, cpFree);
        fullQ.FreeTensor(fullT);
        }

        // 入队释放 (num=1 —— 下一行 Alloc 复用, 母本 verbatim)
        wQ.FreeTensor(wT);
        maskQ.FreeTensor(maskT);
    }
#else
    // [44 线 k2 消融] emit 旁路支：上面 compress 行循环不编译（frame 照跑）。
    //   (void) 群 = 本值下 set-but-unused 局部量告警抑制（k1 消融同款）。
    (void)cpW; (void)padW; (void)cpMask; (void)padMask; (void)cpFree;
    (void)freeGmT; (void)lruGmT; (void)masksGmT; (void)cntScalar;
#endif

    // ---- 一次 asc_vf_call (壳全部向量序言之后; 单次发射纪律见帧头注释) ----
    // __ubuf__ 指针经 asc_vf_call 实参传递 (同事通道 :477 / P7 :997 ——
    //   GetPhyAddr 整数 → __ubuf__ 指针 cast, 上板验证形态); TPipe 栈对象
    //   生命周期覆盖异步 VF 执行 (同事 kernel 同款先例)。surv/hit 的 V 写与
    //   VF 读之间零显式同步 = P7-B 判读的零成本裸通 (含 "TPipe 析构免费
    //   排空" caveat —— 生产壳同样带 TPipe 同样白捡, v0 PASS 即此形态的忠实
    //   答案)。freeIdx 的 MTE3 在途 → VF 读 = P7-A 零成本裸通。
    const uint64_t ubAddr = ubT.GetPhyAddr();
    __ubuf__ int32_t* ubBase = reinterpret_cast<__ubuf__ int32_t*>(ubAddr);
    asc_vf_call<EchoV2VfFrame>(
        dim3(ECHO_V2_VF_THREADS),
        reinterpret_cast<__gm__ int32_t*>(lru), reinterpret_cast<__gm__ int32_t*>(dth),
        reinterpret_cast<__gm__ int32_t*>(htd), reinterpret_cast<__gm__ int32_t*>(free),
        reinterpret_cast<__gm__ int32_t*>(avail), reinterpret_cast<__gm__ int32_t*>(fifo),
        reinterpret_cast<__gm__ int32_t*>(pos), reinterpret_cast<__gm__ int32_t*>(curSlots),
        reinterpret_cast<__gm__ int32_t*>(missCount), reinterpret_cast<__gm__ int32_t*>(missTokens),
        reinterpret_cast<__gm__ int32_t*>(missSlots),
        numMissesGm, freeSizeGm, freeIdxGm, rawSlotsGm, wsMissRankGm, missRun0Gm,
        countsGm, ws,
        ubBase, startRow, rowEnd, B, topkDim, maxModelLenP1, freeStackSize, specPositions, flags);
}

// ---------------------------------------------------------------------------
// [行分区论证 (壳 vs 母本的唯一结构性偏离, 汇总登记)]:
//   母本 compress 行循环 = grid-stride (row = blockId; row += blockNum,
//   probe 同款); 本壳 = rowsPerCore 连续分段 (startRow = blockId *
//   rowsPerCore)。为什么改:
//   ① handoff 的 1:1 语义 (kernel-1 环一定稿契约): needFree/coldSkip 是
//     kernel-1 按其 rowsPerCore 分区写的本块词 ("两 kernel 同 grid 1:1 读
//     自己的词", kernel.h Init handoff 段注释; "VF 的 needFree 门控读
//     [bn*2+0] 本块极性 —— 语义同 v2.8"), v2.8 的 B 侧 (消费者) 就是
//     rowsPerCore 分区。grid-stride 的块行集 {b, b+Bn, ...} 与 kernel-1 的
//     行段 {b*rpc..} 在 rpc>1 时错位 ⟹ 块级门控漏行 (如某行 fs≠0 但其
//     归属块的 needFree=0 时 free 流水线整行漏跑);
//   ② surv/hit UB 的行布局必须壳写与 VF 读同分区 (每核私有 TBuf 本地行段
//     [0, rowCount*B)) —— 壳与帧已统一 (两者都在本 TU);
//   ③ 基准形状 (rowsPerCore=1, blockNum=R) 下 grid-stride 与连续分段**逐行
//     相同** (每块唯一行 = blockId) —— 形态偏离的实测差异为零;
//   ④ 行内访存模式不变 (每行整窗 CopyIn/GatherMask/CopyOut, 与分区公式
//     无关)。
//   代价: 通用形状 (rpc>1) 的帧级行流水使行末 SyncGrid' 从 v2.7 的 "每核
//   1 道" 变 "每行 1 道" (+rpc−1 道) —— 基准 rpc=1 零差异, 通用形状登记
//   (栅栏账见文件头同步域账段)。
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 以下为 host 侧直调支持 (bisheng 编译, 与 kernel 同一目标文件) —— 形态照
// sparse_kv_plan_kernel.cpp / probe_kernel.cpp / 母本 compress 尾部: 三参
// <<<grid, dynUB, stream>>> (dynUB = TPipe 预算字节, 运行时算)。本 TU 无需
// platform 核数查询 (grid 由 plugin 按 tiling 传入, 母本同款; platform 头
// 仅为 <<<>>> 直调机件的 house style 依赖)。
// ---------------------------------------------------------------------------
#include "platform/platform_ascendc.h"

namespace {

// [v2.9] kernel-2 的动态 UB 预算 (字节) —— 母本 echo_compress_ub_bytes 的
//   v2.9 版 (surv/hit 由 TQue num=2 改 TBuf; [2026-11-18 K2-C] surv/hit
//   **互斥共享**一个 rpc*B 行区：route1 前段 + route2 紧随，totalK+totalHit
//   ≤ B；原 scan + rpc*B + rpc*B 的第二个 B 段退役)。单一源义务: 本函数 ≡
//   壳体内 4 次 pipe.InitBuffer 的 num×字节之和 (TPipe 预算与 <<<>>> 第二
//   实参必须同值, 两处漂移 = 设备错误级静默陷阱)。
// 生产口径实算 (topkDim=2048 / rowsPerCore=1):
//   wQ (num=1, lru 行直读的 UB 载入, 容量 B 词): B×4
//   maskQ (num=1): 3×ceil(B/32)×4
//   fullQ (num=2): 2×2048×4 = 16384
//   ubBuf (TBuf): (128 + B)×4
//   B=4096 → 34304 + 16896 = 51200 B = 50 KiB
//   B=8192 → 51252 + 33280 = 84532 B ≈ 82.6 KiB
//   B=16384 → 65536+6156+16384+66048 = 154124 B ≈ 150.5 KiB < 192 KiB ✅
//     （capacity=P·topk 的 mtp=7 目标档）
// 一般形状退化安全性 (母本同款墙纪律): **rpc (rowsPerCore) 是新增长维** ——
//   ubBuf = (128 + rpc*B) 词随 rpc 线性增长。B=4096 时 rpc ≤ 9；**B=16384
//   时仅 rpc=1**（rpc=2 → 150.5+64 ≈ 214.5 KiB 越墙）。生产 rpc=1 锁定
//   (blockNum=rows=32)，B=16384 的 rpc>1 形状由 S1 的 plugin 门响亮拒绝；
//   若未来需要，出路 = wQ 分块（K2-B）或 surv/hit 落 GM（K2-A）。
inline uint32_t echo_v2_ub_bytes(uint32_t B, uint32_t topkDim, uint32_t rowsPerCore) {
    const uint32_t maskRowElems = 3u * ((B + 31u) / 32u);
    return static_cast<uint32_t>(B * sizeof(int32_t)
                                 + maskRowElems * sizeof(uint32_t)
                                 + 2u * topkDim * sizeof(int32_t)
                                 + ECHO_V2_UB_ELEMS(rowsPerCore, B) * sizeof(int32_t));
}

}  // namespace

// [坑⑤ 纪律] launch 形参 GM_ADDR + extern "C" (声明头 echo_v2_kernel2_launch.h
//   同改; 声明侧有 #ifndef GM_ADDR void* 兜底, 本 TU 在 kernel_operator.h
//   之后 → GM_ADDR 已定义为 __gm__ uint8_t*)。B/topkDim/rowsPerCore 仅供
//   host 侧 dynUB 计算 (echo_v2_ub_bytes) —— 与 kernel 从 tiling 读到的恒等
//   (同一 tiling 张量, launch 头注释的单一源论证)。blockNum = grid 维
//   (与 kernel-1 同 grid —— handoff 逐块 1:1 的前提)。
void launch_echo_v2_kernel2(GM_ADDR lru, GM_ADDR dth, GM_ADDR htd, GM_ADDR free,
                            GM_ADDR avail, GM_ADDR fifo, GM_ADDR pos, GM_ADDR curSlots,
                            GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
                            GM_ADDR workspace, GM_ADDR tiling,
                            uint32_t B, uint32_t topkDim, uint32_t rowsPerCore,
                            uint32_t blockNum, void* stream) {
    echo_v2_kernel2<<<blockNum, echo_v2_ub_bytes(B, topkDim, rowsPerCore), stream>>>(
        lru, dth, htd, free, avail, fifo, pos, curSlots, missCount, missTokens,
        missSlots, workspace, tiling);
}
