// [v3.2.1-finalize-SIMD 2026-11-16] **WsFinalizeJointRow 终结链 SIMD 化**（消融
//   终局第二刀：mtp=3 full_75 k1 = 78.8 中 finalize 家族 19.7（轮 H 实测 dedup 刀
//   后 k1 → 39-47；本刀目标 19.7 → ≤10-12——GM 写流带宽本体 ≈9-10 保底（MTE 突
//   发承接）+ 指令/扫描开销 ≈9-10 根除（SIMD 化）。形态母板 = WsDedupVf（前刀
//   首例 __simd_vf__ 帧；帧结构/事件协议/原地复用手法/契约自证风格全部同款））：
//   - **GM store 帧内直写查证（任务书设计点 1(a) 的定案）**：ascend-skills SIMD
//     文档全查——basic_api Reg::Store/Scatter/Gather 的操作数全部 __ubuf__ 域
//     （Store.md「目的操作数，UB起始地址」/Scatter.md「位于UB的首地址必须32B
//     对齐」/Gather 同）；tensor_api 试验族 store/load_gather 亦明文「Tensor必须
//     位于UB」。帧内唯一 GM 出口 = tensor_api copy_ub_to_gm（asc_copy_ub2gm_
//     align 指令）——①试验接口无兼容承诺 ②示例域 = 裸 __aicore__ 函数（无
//     __simd_vf__/__simd_callee__ 域先例——同事 RefineUniqueMapVf/HotCompactVf
//     全 UB 写、无 GM store 先例）③帧内发起 MTE 类指令绕过 #18 的 V_MTE3 事件
//     矩阵 = 未验证组合 ⟹ **判死 (a)，走 (b) UB 中转 + 壳 MTE 突发**（WsDedupVf
//     已验证通道同款）。
//   - **flat 列的存活问题（ briefing 未展开、本刀设计的真正结构约束）**：终结
//     帧需要记录序 flat 列，但它只存在于 GM stash（前刀 A6 中转——因为旧
//     WsFinalizeJointRow 的冻结签名读 GM）。SIMD 帧读不了 GM（Gather UB-only）
//     ⟹ 表面解 = 壳 MTE re-import（GM→UB +32KB/行往返 ≈ +5μs 吃掉全部收益）。
//     **结构性解（本刀裁决）= owner 段搬 A 区 + packed 列承载 (uid, flat)**：
//     ① map 退役（设备路径零读者——唯一读者 WsFinalizeJointRow 随本刀退役；
//     去重帧停发 map Scatter，uid 改由 packed 列携带）⟹ A 区前半（旧 map 槽）
//     让位 owner；② B 区前半（旧 owner 槽）= 去重帧顺产 **packed 列
//     [B, B+n)：(uid<<16)|flat**（前刀 stash Store 的同位同宽改造——值从 flat
//     换成 packed，位置证明逐字继承）；③ 旧形态的死结 = 联合帧 owner 初始化
//     [B, B+flatDim) 恰好覆写 stash 槽 ⟹ flat 列必须 GM 往返——owner 搬 A 后
//     packed 列的段位与 phase0 的全部写域（owner'@A / flags@B+align8(flatDim)
//     / lru）零相交 ⟹ **packed 列原生存活过扫描世，GM stash 往返整体退役**
//     （−1 MTE3 −2 事件 −32KB/行 GM 写——比 briefing 草案多赚的结构红利）。
//   - **新帧 WsFinalizeVf（__simd_vf__，两趟 + LocalMemBar）**：
//     趟① resolve：Gather packed[i] → flat&0xFFFF / uid>>16 → Gather
//     unique[uid]/owner'[uid]（tok==0 / owner≥0 判别）→ cs16 = tokZero?0:
//     (owGe0? slot:0xFFFF)（16 位域编码：slot ≤ B ≤ 8192 < 0xFFFF、I32_MAX 以
//     0xFFFF 哨兵携带）→ **res[i] = (cs16<<16)|flat 原地 Store 回 packed 列**
//     （组 g 写区 [base, base+count) = 本组 Gather 读区——逐词读后写、同组同
//     lane 程序序，前刀 stash 原地式的更强特例）；趟间
//     Reg::LocalMemBar<VEC_ALL, VEC_ALL>（同事 HotCompactVf 的 partition→miss
//     两趟同款：趟① Store→趟② Gather + 趟① Gather（owner'/unique 读）→趟②
//     Scatter（owner'/unique 段 staging 写）双方向全序）；趟② compaction：
//     Gather res → 解码 → miss = (cs16==0xFFFF) → Unsqueeze+Add 排他前缀 +
//     跨组 carry（WarpDedupVf carry 形态同款）→ **Scatter curSlots staging
//     [flat] @owner' 段【读后原地：趟① 是 owner' 的终读者】+ Scatter missPos
//     staging[rank] = flat @unique 段【趟① 是 unique 的终读者；rank 严格递增
//     ⟹ 索引唯一】**；尾随 padding 清零小循环（effTopk<topk 守卫——生产形状
//     零迭代；A1 padding=0 契约的 staging 侧写者）；帧末 carry = nm →
//     **scanUb[33]**（[0,64) 空槽——与 u 32 / fsAny 64 / DCE 65 / allFresh 66
//     互不相交；P>1 路径的 warpTotals [0,16) 写者随 WsExclusiveScan 退役消失
//     ⟹ 全线程数档位安全）。
//   - **产出面 GM 写流**：壳 DataCopyPad 两趟 UB→GM（curSlots 行段 flatDim 词
//     固定长 + wsMissRank 行段 n 词固定长——**nm 是帧内数据依赖量、壳不可读
//     （#12 坑② 入口读帧结果不可能）⟹ 固定长 n 转移**：[nm, n) 落 staging 残
//     留（= unique 旧值），A5 契约面 = "q ≥ nm 段尾无产出义务、无 golden 读
//     者"（β-2 spec §1 写死）⟹ 契约相容；stance 变化登记：段尾从毒化态变
//     staging 残留态——零读者域内）。MTE3 事件对 = V_MTE3（帧 join + staging
//     可读）→ 双 DataCopyPad → MTE3_S（**强制置于 phase1 发射前**：帧尾打包
//     覆写 A 区 run = clobber staging 的在途读者——k2 壳 P2 教训同族 Hazard，
//     用事件收口不用裸并发）。
//   - **联合帧拆相（EchoWsJointFrame 保留单定义 + phase 形参——checks 结构
//     审计的 `void EchoWsJointFrame(` 前缀冻结义务）**：phase 0 = u 承接
//     （scanUb[32] 直读）→ owner'/flags 初始化 → [栅栏] → 驻留扫描；phase 1 =
//     nm 承接（scanUb[33] 直读——可见性 = V_MTE3/MTE3_S 事件链传递序，u 槽
//     同款论证）→ t0 GM 标量写（numMisses/freeSize/fsAny——**#17：GM 标量写
//     的合法域 = 帧/callee 上下文**，旧 WsFinalizeJointRow t0 段逐字随迁）→
//     fsClamp 派生 → 掩码发射 → handoff t0 → 帧尾打包。**帧内栅栏净减 1**：
//     旧"帧尾打包前栅栏"（A 区世2 终读者=终结趟在同帧）退役——新形态的 A 区
//     世2 终读者 = WsFinalizeVf（独立帧，MTE3_S 已收口）⟹ phase1 帧内无 A 区
//     读者，无先序栅栏义务。
//   - **帧链（P>1 每行稳态）**：MrgSort → V_S② + S_V③ → WsDedupVf（packed 列
//     版）→ **V_S⑤'**（dedup 帧 join——前刀 V_MTE3④ 的 S 侧 wait 双职拆解：
//     MTE 中转退役后专职 join）→ 联合帧 phase0 → **V_S⑤b**（phase0 join →
//     终结帧读 owner'/unique/packed）→ **WsFinalizeVf** → **V_MTE3④b** → 双
//     DataCopyPad → **MTE3_S⑤c** → 联合帧 phase1（含帧尾打包）→ V_S⑥。账：
//     帧 2→4（+WsFinalizeVf、+联合帧二次发射）/事件 5→7（+⑤'⑤b，−④⑤ 后净
//     +2）/MTE3 op 1→2/GM 写 96KB/行→64KB/行（−stash 32KB，+curSlots/missPos
//     由 MTE 承接）——**段账零新增**（A/B 区宽与 ELEMS 逐字节恒等——packed 列
//     ⊆ [B, B+align8(flatDim)) ⊆ 旧 owner 槽，B=8192 P=4 预算问题结构性消失）。
//     事件税门（briefing 预注册）：+2 事件 +2 帧发射 ≈ 若 >5μs 则收益不保 ⟹
//     判定门复盘段解剖。
//   - P=1 侧零触碰（OWNER_OFF P 条件化 ⟹ P=1 段位原位；WsFinalizeFlatRow 形态
//     资产留待下刀复用）。WsFinalizeJointRow 退役保 body（checks 组 4b 的
//     mock 面冻结 + 回退锚——签名 14 参不动）。
//   - 消融旋钮迁移：ECHO_WS_ABLATE=finalize 旁路面 = 壳侧 [WsFinalizeVf 发射 +
//     V_MTE3 + 双中转 + MTE3_S] + phase1 的 nm=0（洋葱三层口径不变；CMake/
//     build.sh 零触碰——宏名沿用）；dedup 旁路 = 壳侧 [WsDedupVf 发射 + V_S⑤']
//     + u=0 + FINALIZE 联动（既设）。
//   - [判定门（预注册）] ①语义门 = golden mtp=0/1/3 三形状（--sorted-topk）逐
//     字段零退化（产出面契约：curSlots/missPos/nm/freeSize/fsAny 逐字段——
//     WsFinalizeVf 头注释自证表）；②性能门 = mtp=3 full_75 k1 47.13 → **≤40
//     判进** / 40-47 复盘（事件税 + MTE 突发带宽分项解剖）/ >47 判负回退；
//     ③帧账/事件账/段账过账（本注释 = 过账本体）。回退刀 = 联合帧恢复单相
//     （phase 形参退役）+ WsFinalizeJointRow 调用恢复 + WsDedupVf 恢复 map
//     Scatter/flat Store + 壳恢复 stash MTE/V_MTE3/MTE3_S + OWNER_OFF 恢复
//     B_OFF = 本刀前形态，零新风险面。
//
// [v3.2.1-dedup-SIMD 2026-11-16] **WsDedupRow 去重链 SIMD 化**（消融终局主刀：
//   mtp=3 full_75 k1 = 78.8 中 dedup 家族 40.8 = 最大头 → 目标 ≤10；v3.2 spec
//   §6 压缩面处置表"相邻去重/uid 指派换 VF"的期 3 正戏提前；母本 = 同事
//   RefineUniqueMapVf（external_ref/colleague_joint_plan/sparse_kv_plan_joint.cpp
//   :992-1069，__simd_vf__ 的 Reg API 形态））：
//   - 新 __simd_vf__ 帧 WsDedupVf（asc_vf_call 无 dim3 单发——同事 :1455 形态）：
//     逐 64-lane 组 Gather 读 B 区记录偶位（score = −tok f32）/ reg Gather 相邻
//     shift（lane 0 用跨组 lastScore carry，:1036-1051 机制照抄）/ Unsqueeze+Add
//     前缀和（**无栅栏**——64-lane 域内一次成形，逐 tile 栅栏+逐词判别的 SIMT
//     兼容形态根除）/ Scatter 写 map[flat]=uid + unique[uid]=tok / 连续 Store 写
//     stash（记录序 flat 列）。与母本的差异 = 溢出分支整体不移植（C5：uid ≤
//     P·topk 恒真 ⟹ 无数据拒绝面）+ lastToken/ctx 状态字不移植（单帧全量
//     n ≤ 8192 = 128 组，无跨帧 chunk 延续）。
//   - **stash 落点裁决（任务书设计点 4 三案的裁决 = (c) MTE 中转强化形态）**：
//     SIMD 帧把 stash 写进 **B 区记录段前半 [recUb, recUb+n) 原地**（帧内冲突
//     自由：组 g 的 Store 写区 [base, base+count) ⊆ 已读词域 [0, 2·(base+count))
//     ——组 0 的自重叠 = Gather 先于 Store 的程序序解决；g≥1 写区与未读区
//     [2·(base+count), 2n) 不相交，严格式 base+64 ≤ 2·base+128 恒真），壳侧
//     DataCopyPad 一趟 UB→GM（freeIdx 行段——A6 契约逐字不变，仅写者换人；
//     #17 定案的 MTE 正解通道，k2 壳 CopyOut 同族）。**不选 (a) 全 UB**：
//     WsFinalizeJointRow 的 14 参签名被 checks 组 4b mock 冻结（本刀 checks
//     零触碰纪律）⟹ finalize 读 GM stash 的形态不可改，且 (a) 需 A 区 +n 词
//     （B=8192 P=4 超 192KiB 预算 1232 词）。**不选 (b) SIMT 补写**：8192 次
//     GM 标量 store = 40.8 的主嫌面原样保留。(c)+原地中转 = 写趟换 32KiB
//     MTE 突发 + 预算零新增（B=4096/8192 × P=2/4 全形状成立，dynUB 与
//     v3.2.1 逐字节恒等——A/B 区段账宏零改动）。
//   - 帧链重排（每行稳态）：MrgSort → V_S → S_V → **WsDedupVf** → V_MTE3 →
//     [DataCopyPad stash 中转] → MTE3_S → 联合帧（dedup 相位退役，u 改读
//     scanUb[32]）→ V_S。事件账 3 → 5（+V_MTE3/MTE3_S = MTE 中转的两个
//     #18 矩阵规范边界；S_V③ 保守保留原位——读权者从联合帧移交 SIMD 帧，
//     登记为 A/B 微观优化候选）。
//   - u 帧际传递：SIMD 帧 Scatter 写 scanUb[32]（lane 可达域 [0,64) 空槽——
//     与 warpTotals [0,16)/fsAny 64/DCE 哨兵 65/allFresh 66 互不相交）→ 联合
//     帧全员直读（scanUb[66] 跨帧直读先例同款；值稳定 = 帧内零写者）。
//   - WsDedupRow（SIMT 兼容形态 callee）退役于设备路径、body 原样保留——
//     checks 4b 的提取面/mock 面与签名冻结义务（语义回归移交设备 golden）。
//     原"记录区死"栅栏随外迁退役（B 区记录的末读者 = SIMD 帧 + MTE 中转，
//     均由壳事件链收口 ⟹ 联合帧 owner/flags 覆写无帧内先序读者）。
//   - 消融旋钮迁移：ECHO_WS_ABLATE=dedup 的旁路面 = 壳侧 [WsDedupVf 发射 +
//     MTE 中转 + 两事件] + 联合帧 u=0（洋葱三层 build/dedup/finalize 差拆
//     口径不变——CMakeLists 宏映射零触碰）。
//   - [判定门（预注册）] ①语义门 = golden mtp=0/1/3 三形状（--sorted-topk）
//     逐字段零退化（产出面契约：u/map/unique/stash 的序与值逐字段不动——
//     A5/A6/C4 承接）；②性能门 = mtp=3 warm_75 k1 ≤45 μs（dedup 40.8 → ≤10
//     净效应的链级验收）；45-73 = 复盘（MrgSort/扫描/前相分项解剖，本刀不
//     触面）；>73 = 判负回退（回退刀 = 联合帧恢复 WsDedupRow 调用 + 壳侧
//     SIMD 帧发射/中转/两事件删除 = 本刀前形态，零新风险面）。
//
// [v3.2.1 k1-ws 2026-11-16] **驻留扫描 dth MTE 预读 + 批式扫描刀**（P=1/mtp=0
//   full 场景 k1 31.8 → 目标 ≤15；B=8192 扩容的扫描 O(B) 解药）。裁决 = MTE
//   预读路线（非 SIMD 帧化——950 SIMD 面查 ascend-skills：Reg 宽 256B=64×i32
//   lane、随机 gather 仍是 UB 域、二分探针 = 逐 lane 数据依赖链，官方指引
//   "不规则/分支计算走 SIMT"；64 lane vs 512 线程的延迟 hiding 8:1 劣势——
//   同事参考代码的 Phase 5/6 驻留扫描本身也是 SIMT，仅压缩面用 SIMD。SIMD
//   帧化 = 期 3 压缩面（spec §6 HotCompactVf）的事，本刀不碰）：
//   - 壳 P=1 相位链：前相帧（EchoWsFrontFrame 复用）→ V_S → dth chunk
//     DataCopyPad 整窗 GM→UB（行距 B+1 跨行连续；TQue VECIN 的 EnQue/DeQue
//     = MTE2→V 完成事件）→ EchoWsVfFrame（chunk 域行循环）→ V_S。dth 的
//     spec/reset 写由 WsFrontPhases 内 SyncGrid dcci + V_S 前置收口。
//   - WsScanRowUb（WsScanRow 的 staging 孪生）：dth 读源 __gm__→__ubuf__、
//     slot 序协作预热退役（MTE 整窗 = 预热职能超集）、扫描 8 槽批式化
//     （phase1 8 路载入独立在途 + 二分探针级交错——依赖链 96×UBlat →
//     12×UBlat）。P>1 路径仍走 WsScanRow（相位链零触碰——并行 agent 边界）。
//   - 段账：dth staging 段（P=1 专属 TQue，B=4096 cap 8 行 128KiB、B=8192
//     cap 3 行；P≠1 恒 0 词——P>1 dynUB 逐字节不变）；ECHO_WS_ELEMS 单一源
//     吸收（launch 侧零触碰）。栅栏账：每行 7 道纯 → 6 道（预热栅栏退役）。
//
// [v3.2 k1-ws 2026-11-13] **UB 工作集置换版 kernel-1**（docs/echo_v32_ub_workset_
//   spec.md §3 B1 拓扑：k1-ws 置换 + 旧 k2 零触碰；任务 = 期 0+1+2 全量实施）。
//   本文件整体从 v3.1 的纯 SIMT 形态（OpHitMiss chunk-merge 版 + 行段 ProcessA）
//   换血为 **混合 TU 形态**（壳 + asc_vf_call 帧 + __simt_callee__ —— csrc/simt/
//   sparse_kv_plan_kernel.cpp / echo_v2_kernel2.cpp / echo_v2_sort_tu.cpp 同族，
//   坑手册 #12 分层墙）：
//   - 壳 (__global__ __aicore__): tiling GM 直读 + 行分区 + TPipe/TBuf<VECCALC>
//     （工作集 UB 裸指针，同事 :1284-1289 形态）+ 相位发射。壳零 GM 标量写
//     （坑 #17：全部 GM 写在帧/callee 上下文 = 安全通道；登记见文末 GM 写点表）。
//   - 帧 (__simt_vf__ + LAUNCH_BOUND(ECHO_WS_VF_THREADS)): 逐线程流水
//     （reset/fresh/spec/扫描/掩码发射全链）。
//   - P=1（mtp=0）：**单次发射**（k2 的单发射纪律，P7 round-8），帧内行循环。
//   - P∈{2,4}（mtp=1/3）：壳行循环 { 壳 MrgSort 4 路单发（键 = −token f32，
//     降序输出 ⟹ token 升序免反向视图，spec §4）→ V_S + S_V → 联合帧(单行：
//     去重→初始化→扫描→终结→掩码发射 + **帧尾打包下一行**) → V_S }，首行
//     打包独立帧一次 —— [合帧刀 2026-11-16] 每行相位链从 2 帧发射 4 事件
//     （打包帧|V_S|MrgSort|V_S|S_V|联合帧|V_S）收紧为 **1 帧 3 事件**
//     （MrgSort|V_S+S_V|联合帧+帧尾打包|V_S）：跨行相邻同域 SIMT 帧合并
//     （原帧边界隐含的全栅栏 → 帧内显式 asc_syncthreads，A 区两世翻转点
//     入帧），MrgSort 前后两组事件 = #12/#18 硬边界保留（SIMT 帧↔壳向量 op
//     的两个交叉点；V_S 与 S_V 不可合一——S_V 单独不保证 MrgSort 执行完毕，
//     V_S 先 join 再 S_V 发布；本架构每行 3 事件 = 结构地板）。事件对协议
//     源型 = 同事 :1315-1481（#18 纪律：每个壳↔向量边界一个事件对）。
//   [k0 退役] k1-ws 不再消费 sortedTok/sortedBuffer（驻留驱动扫描直读 dth/lru）
//   ⟹ plugin 三连发 → 二连发（k0 TU/构建条目保留、发射断开；profile 侧
//   三元聚合改二元，profile_kernel.py 同步）。
//   [k1' chunk-merge 机制退役] 机制/资产存档 = git 历史 + v31-sortjoin 分支
//   （spec §5：查询驱动与驻留驱动是同一 join 的两个方向，UB 域内驻留驱动胜出）。
//   [旋钮退役登记] ECHO_PERF_STEP / CLS_SUB / DRAIN / CUTOFF / KOPT /
//   ECHO_COMPILE_MODE 对本 TU 全部失效（k2 先例：混合 TU 零打点，环三工具链
//   若重建打点再同步；A 侧分步观测移交 profile_kernel 的 k1 分项 P50）。
//   [launch 形态] <<<blockNum, dynUB, stream>>> 三参（原 4 参 blockDim 形态随
//   纯 SIMT 退役；帧线程数 = 编译期常量 ECHO_WS_VF_THREADS = 512 = t512 甜点）。
//   [workspace 布局零改] 段序/系数/对齐与 v3.1 逐字一致（sortedBuffer 三段保留
//   为死段 —— k2 壳的段推进照做不改；五镜像同步义务的对象不变）。
//   [init 算子] 同文件随迁混合形态（shell + 帧；reset callee 复用）—— init
//   golden（compare.py prepare_npu 逐位比对）覆盖其转换。
//
// 历史头注释（v2 维护序 / v2.1 单趟分类 / v2.9 两 kernel 拆分 / v2.9.3 对齐刀 /
//   v2.9.4 ballot 刀 / v3.0 形态刀 / v3.1 sortjoin）随 v3.1 文体存档于 git 历史
//   （896c8f5 父链）；现行语义基线 = v3.0 形态刀 spec（docs/echo_mtp_form_spec.md
//   §4-v2）+ v3.2 spec §9 契约面（本文件 OpHitMiss 置换区的 [v3.2 契约提取表]）。

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"                  // asc_vf_call / dim3 / threadIdx
#include "simt_api/device_sync_functions.h"     // asc_syncthreads
#include "simt_api/device_atomic_functions.h"   // asc_atomic_max (owner 打包, UB 域)
#include "simt_api/device_functions.h"          // asc_dcci_entire (WsSyncGrid)
#include "simt_api/device_warp_functions.h"     // asc_shfl_up (WsExclusiveScan)
#include "echo_lru_tiling.h"                    // 纯 C++ POD (双编译安全)
#include "echo_lru_launch.h"                    // launch 声明 (GM_ADDR 双 TU 兜底)
#ifdef ECHO_WS_PHASE
#include "utils/debug/asc_time.h"               // clock()（相位归因诊断, 默认关）
#endif

// 部分直调工具链不带任务类型注册宏（同 sparse_kv_plan_kernel.cpp 兜底）。
#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(type)
#endif

namespace ascend_kernel {

constexpr int32_t ECHO_WS_I32_MAX = 2147483647;   // kernel.h 本 TU 常量（旧名 I32_MAX 随纯 SIMT 文体退役）

// [v3.2] 帧线程数（LAUNCH_BOUND 与全部 callee 步长的同源常量 —— k2 的
//   ECHO_V2_VF_THREADS 同型纪律）。512 = t512 甜点（CLAUDE.md 设备坑速查），
//   与 k2 帧几何同基准（两 kernel 线程几何一致）。
// [v3.2.1 消融诊断轮4] ECHO_WS_THREADS（build.sh 透传）非 512 时 override——
//   栅栏成本随线程数（t512 ~3.7K cyc/t256 减半）⟹ t256 对照轮的 k1 降幅
//   = 栅栏份额的直读（帧内栅栏群假设的判别实验；下游公式/LAUNCH_BOUND/
//   步长全参数化自动跟随；scanUb 槽 64/65 为固定槽位不受影响）。
#ifdef ECHO_WS_VF_THREADS_OVERRIDE
constexpr uint32_t ECHO_WS_VF_THREADS = ECHO_WS_VF_THREADS_OVERRIDE;
#else
constexpr uint32_t ECHO_WS_VF_THREADS = 512u;
#endif

// [v3.2.1] 批式扫描宽度（WsScanRowUb）：每线程每批并行的 order 数 = 8
//   （B=4096 的满驻留 iters = ceil(occ/512) = 8——恰好单批；B=8192 = 2 批）。
//   W = 8 的依据：批内 8 路 lru/dth 载入 + 8 路二分探针全独立在途（MLP=8），
//   依赖链 12×UBlat vs 旧形态 8×12×UBlat；批数组（lo/hi/sv/tok 各 8 词）=
//   帧栈 +~50 槽（354 帧账登记——若上板 354，回退刀 = 本常量降 4）。
constexpr uint32_t ECHO_WS_SCAN_BATCH = 8u;

// ===========================================================================
// [v3.2] UB 工作集布局 —— 单 TBuf 三区，**单一源宏**（三域共用：壳 InitBuffer /
//   帧内切片 / host launch 的 dynUB；漂移 = 读错段，k2 的 ECHO_V2_UB_HIT_OFF
//   同款纪律）。段（词 = int32；全部 32B 对齐）：
//   [0, 128)            scan    —— Step1 块扫描 warpTotals + fsAny 槽 64 +
//                                DCE 哨兵槽 65（轮 E 资产随迁）
//   [128, 128+1088)     rb      —— MaskEmit E1 的逐 warp 计数槽（容量
//                                2*ECHO_WS_VF_THREADS+64，旧 rbScan 同式）
//   A 区 (2·P·topk)     owner + unique —— [v3.2.1-finalize-SIMD] P>1: 打包阶段 =
//                                4 路 run（list p 在 A+2·p·topk，len=effTopk；
//                                merge 消费后死）→ 复用为 owner (A+0, P·topk
//                                ——【旧 map 槽：map 随本刀零读者退役，uid 由
//                                去重帧 packed 列携带；owner 让出 B 区前半 ⟹
//                                packed 列存活过扫描世 = flat 列 GM 往返的结构
//                                性拔除，见文件头】) + unique (A+align8(P·topk))；
//                                P=1: 前半（map 恒等不存储）照旧空置，unique
//                                单独占用（对齐弃 0 词无害；owner 在 B 区原位
//                                ——P=1 路径零触碰）。[合帧刀 2026-11-16] A 区
//                                两世的**边界与词数零改**（世1 run / 世2
//                                owner+unique 的区间逐字不变——段宽恒 2·P·topk），
//                                变化仅在世2 前半的内容名（map→owner）；翻转
//                                点时序不变：run 世写者 = 前一联合帧 phase1 的
//                                帧尾打包（MTE3_S 收口后），世2 终读者 = 终结
//                                SIMD 帧 WsFinalizeVf。
//   B 区 (见宏)         [P>1] packed 列 + flagsUb —— 打包阶段 = MrgSort
//                                归并 dst（记录区，去重消费完死）→ 复用为
//                                **packed 列 (B+0, n]（(uid<<16)|flat 记录序
//                                ——[v3.2.1-finalize-SIMD] 前刀 stash 的同位同
//                                宽改造：flat→packed；n ≤ flatDim ≤ align8
//                                (flatDim) ⟹ 恒不侵入 flags 槽；存活世 =
//                                去重帧写 → 终结帧两趟消费（趟① 原地覆写为
//                                resolved 列 (cs16<<16)|flat）**+ flagsUb
//                                (B+align8(P·topk))；P=1: owner+flags
//                                直接两段（原位）。B 区宽 = max(2·P·topk,
//                                P·topk + align8(B+1))（两世取大——
//                                [2026-11-18] lruUb staging 退役后第二项只剩
//                                flags；mask emit 直读 lruGm 行段，故
//                                capacity=16384 的 k1 才能进 192 KiB）。
//   P>1 的 flat-id stash（(token, flat) 序的 GM 镜像，去重趟顺产、finalize
//   趟消费）落 **freeIdx 段**（flatDim/行 连续，k2 的 compress 在 kernel 边界
//   后整体覆写 [0,topkDim)——k1 侧先写后读自洽，跨 kernel 无残留读者）。
//   生产口径实算（B=4096, topk=2048；[2026-11-18] lru staging 退役后）：
//   P=1 ≈ 11.5K 词 44.8KiB；P=2 ≈ 17.6K 词 68.8KiB；P=4 ≈ 34.0K 词
//   132.8KiB（仍是 merge-dst 世主导，与退役前同）≤ 192KiB（probe_ub_size
//   TPipe 动态 UB 同域实测上限）。
//   [2026-11-18 P=8/capacity=16384] P_chunk=4（2×4 分块）时：B=8192 →
//   33985 词 132.8KiB（退役前 42192 词 164.8KiB）；B=16384 → 42177 词
//   164.75KiB（lru staging 若保留则是 228.8KiB = 超墙）——这是 P=8
//   首版的前提。
//   [v3.2.1] dth staging 增量（P=1 专属，独立 TQue 分配不占 wsBuf）：
//   B=4096 → cap 8 行 = 32784 词 128KiB（合计 48344 词 188.8KiB ≤ 192KiB，
//   DCache 59KiB）；B=8192 → cap 3 行 = 24592 词 96KiB（合计 48352 词
//   188.9KiB——两形均预算饱和）；P∈{2,4} → 0 词（**dynUB 与 v3.2 逐字节
//   恒等**）。B 机 rows=32 → blocks=16（2 行/块）⟹ B=4096 恒单 chunk；
//   blocks_override 消融（行数 > cap）走多 chunk 帧链（壳循环，见 P=1
//   相位链）。
//   ⚠ mtp≥7（P=8）超界、P∉{1,2,4} = host 形状门拒绝（plugin Check，spec §10
//   形状域；回退层 = main 侧 v3.0 链，本 .so 不含双路派发——登记项）。
// ===========================================================================
#define ECHO_WS_ALIGN8(x_) (((x_) + 7u) & ~7u)
constexpr uint32_t ECHO_WS_SCAN_ELEMS = 128u;
constexpr uint32_t ECHO_WS_RB_ELEMS = 2u * ECHO_WS_VF_THREADS + 64u;   // = 1088
#define ECHO_WS_A_WORDS(topk_, P_) (2u * (P_) * (topk_))
// [2026-11-18 P=8 fix] B 区 = **merge dst 世（2·P·topk）+ flags 段**（顺序
//   排布，不再共享）：chunk>0 的 MrgSort 会重写整个 merge dst 世；旧布局把
//   flags 塞在 [P·topk, +B+1) 与 dst 世重叠，chunk1 归并会把 chunk0 累积的
//   flags 覆盖成归并数据（满池多标 hit 的根因）。flags 后移后 P_chunk=4/
//   B=16384 工作集 196.8 KiB ≤ 216 KiB 硬件可用 UB（192 KiB 是软预算）。
#define ECHO_WS_B_WORDS(topk_, B_, P_) \
    (ECHO_WS_ALIGN8(2u * (P_) * (topk_)) + ECHO_WS_ALIGN8((B_) + 1u))
#define ECHO_WS_A_OFF (ECHO_WS_SCAN_ELEMS + ECHO_WS_RB_ELEMS)
#define ECHO_WS_RB_OFF (ECHO_WS_SCAN_ELEMS)   // rb 段基（scan 后直起；A_OFF = rb 终点语义，两常量并存防混用）
// [2026-11-20 mask 融合] 扫描期产物（cand/hit 掩码，各 nWords 词）落 rb 段
//   桶表之后：rb = [0,257) 桶表 + [264,264+2nWords) 掩码。仅 B≤8192 时写
//   （2*256+264=776 ≤ rb 1088）；B=16384 走旧 OpClassifyMaskEmit2 路径。
#define ECHO_WS_FMASK_OFF ECHO_WS_ALIGN8(257u)
#define ECHO_WS_B_OFF(topk_, P_) (ECHO_WS_A_OFF + ECHO_WS_A_WORDS(topk_, P_))
// [v3.2.1-finalize-SIMD] ECHO_WS_MAP_OFF 随 map 退役删除（设备路径零读者——
//   唯一读者 WsFinalizeJointRow 随本刀退役、uid 由 packed 列携带；checks 提取
//   面全部形参驱动不受段位影响）。
#define ECHO_WS_UNIQUE_OFF(topk_, P_) (ECHO_WS_A_OFF + ECHO_WS_ALIGN8((P_) * (topk_)))
// [v3.2.1-finalize-SIMD] owner 段位 P 条件化：P>1 = A 区前半（旧 map 槽——A 区
//   世2 前半内容名 map→owner、段宽/flags 段位零改）；P=1 = B 区前半原位（P=1
//   路径零触碰：A 区前半照旧空置，WsBuildDirectRow/WsScanRowUb/WsFinalizeFlatRow
//   的 ownerUb 切片原值直用）。段宽公式 ECHO_WS_B_WORDS 不变（B 区世2 = packed
//   列 ⊆ 旧 owner 槽 + flags + lru，两世取大维持）。
#define ECHO_WS_OWNER_OFF(topk_, P_) (((P_) == 1u) ? (ECHO_WS_B_OFF(topk_, P_)) : (ECHO_WS_A_OFF))
// [2026-11-18 P=8/capacity=16384] lru staging 退役：`ECHO_WS_LRU_OFF` 删除。
//   依据：WsScanRow/WsScanRowUb 本来就直读 lruGm 顺序流，lruUb 只是
//   OpClassifyMaskEmit2 的 UB 影子；后者也是顺序读（p 按 order 递增）⟹
//   改读 lruGm 行段语义逐字段不变。收益 = B 区宽从 P·topk+2(B+1) 降为
//   P·topk+(B+1)，B=16384/P_chunk=4 时 228.8→164.75 KiB（capacity=16384
//   的 k1 预算前提）。代价 = mask emit 每行多一次顺序 GM 读（实测见
//   docs/echo_p8_workset_spec.md S0）。
#define ECHO_WS_FLAGS_OFF(topk_, B_, P_) (ECHO_WS_B_OFF(topk_, P_) + ECHO_WS_ALIGN8(2u * (P_) * (topk_)))
// [v3.2.1] 工作集基座段（= v3.2 的 ECHO_WS_ELEMS 原口径；改名以让位给
//   ELEMS = 基座 + dth staging 的新单一源——launch dynUB 经 echo_ws_elems
//   包装自动吸收，三域（壳 InitBuffer / launch / 本宏）零漂移。
#define ECHO_WS_WS_ELEMS(topk_, B_, P_) \
    (ECHO_WS_ALIGN8(ECHO_WS_SCAN_ELEMS + ECHO_WS_RB_ELEMS + ECHO_WS_A_WORDS(topk_, P_) + ECHO_WS_B_WORDS(topk_, B_, P_)))
// [v3.2.1] dth MTE staging 段（**P=1 专属**）：壳在 dth 上预读 chunk 行窗
//   [chunkStart, chunkEnd) 连续拷 GM→UB（行距 B+1 ⟹ 跨行连续、单 DataCopyPad
//   整窗）——扫描的 dth 读源（WsScanRowUb）。段容量 = chunk 行数上限 cap：
//   cap = 192KiB 预算（49152 词）扣基座的余额 / (B+1)（B=4096 → 8 行；
//   B=8192 → 3 行；**P≠1 → 0 = 段整体退役**——dynUB 与 v3.2 逐字节恒等，
//   P>1 相位链零触碰的段账面）。cap 下限 1（基座贴预算的畸形形状防 0 死
//   循环；该域总量可越 192KiB 自律但恒 ≤ 硬件 216KiB——域外登记不守卫）。
#define ECHO_WS_DTH_SLACK(topk_, B_, P_) \
    (((49152u - 16u) > ECHO_WS_WS_ELEMS(topk_, B_, P_)) \
         ? ((49152u - 16u) - ECHO_WS_WS_ELEMS(topk_, B_, P_)) \
         : 0u)
#define ECHO_WS_DTH_CAP(topk_, B_, P_) \
    ((P_) == 1u \
         ? (ECHO_WS_DTH_SLACK(topk_, B_, P_) / ((B_) + 1u) > 0u \
                ? ECHO_WS_DTH_SLACK(topk_, B_, P_) / ((B_) + 1u) \
                : 1u) \
         : 0u)
// staging 词数：chunk 连续打包（pitch = B+1 原样）+ 8 词尾垫（blockLen 非
//   32B 尾的框架 dummy 填充落点——零读者）；cap=0（P≠1）⟹ 0 词。
#define ECHO_WS_DTH_WORDS(topk_, B_, P_) \
    ((ECHO_WS_DTH_CAP(topk_, B_, P_)) > 0u \
         ? (ECHO_WS_ALIGN8(ECHO_WS_DTH_CAP(topk_, B_, P_) * ((B_) + 1u)) + 8u) \
         : 0u)
#define ECHO_WS_ELEMS(topk_, B_, P_) \
    (ECHO_WS_WS_ELEMS(topk_, B_, P_) + ECHO_WS_DTH_WORDS(topk_, B_, P_))
// [宏 → 跨 namespace 调用的函数包装] 宏体文本在调用点 namespace 展开（本
//   TU 内的 InitBuffer 侧 OK）；launch.cpp（namespace 外）经 ascend_kernel::
//   调宏会展开成语法错 + 常量在全局域解析失败 ⟹ host 侧统一走本 constexpr
//   函数（单一源 = 宏，函数只是壳——dynUB 三域共用的 host 面）。
constexpr uint32_t echo_ws_elems(uint32_t topk_, uint32_t B_, uint32_t P_) {
    return ECHO_WS_ELEMS(topk_, B_, P_);
}

// ===========================================================================
// [v3.2 契约提取表 —— OpHitMiss 置换区前置块]（β-1 ecc94fe 方法论第三用；
//   本块 = k1-ws 对 k2/plugin/golden/ checks 的全部接口义务，单点依据）
//
// A. 输出面（k1-ws 全部写者；逐字段：内容 / 值域 / 谁读）：
//   A1. curSlotsGm [row·flatDim + flat]：padding（jj ≥ effTopk）= 0（打包帧
//       padding 清趟）；tokSafe==0 = 0（C2 token-0 虚拟驻留 hit 槽 0，逐位
//       复刻旧 OpHitMiss）；hit = owner[uid] & 0xFFFF（驻留槽位，spec §5 推演
//       式 = 参考 :897-899 同式；同 token 多位置天然同槽 —— owner 单值散射）；
//       miss / 溢出 = I32_MAX（写相由 k2 miss 链准入/patch）。读者：k2 miss
//       链（Elect' 谓词/Patch' patch）+ golden。
//   A2. numMissesGm[row] = 原始 miss 计数（跨位置不去重，fs 政策 v1 口径 ——
//       reference ②；k2 的 C11 契约，语义不变）。freeSizeGm[row] =
//       max(nm − avail, 0)（[P4] 折叠照旧）。fsAny（UB 槽 64）→ handoff
//       needFree（[C1] 极性）。读者：k2 三岔/FreePersist'/golden。
//   A3. masks 三路位图 [row·maskRowElems]（route0 victim / route1 survivor /
//       route2 hit；**位域 = lru 位置序**（词 p/32 位 p%32 LSB-first —— 与
//       v2.9.4 MaskEmit 输出同构：E1/E2 机制逐字保留，"掩码生产方式" 从
//       phase A curSlots 重放换为扫描直接产出 flagsUb；lruUb staging 已随
//       2026-11-18 退役）+ counts 8 槽
//       （[0]=totalCand [1]=totalHit [2]=victims [3]=rbBase [4]=totalK
//       [5]=fsClamp [6..7]=0）+ rbBase（numHitsGm[row]）。读者：k2 壳
//       compress + Scatter' + AllocAppend'（**契约零改 = B1 核心承诺**）。
//   A4. handoffGm [blockId·2+0]=needFree / [+1]=coldSkip（per-block；冷快路径
//       coldSkip=1 —— k2 壳冷门控 + 帧级 bit1 早退两级互补照旧）。
//   A5. **missPos 顺产接口（给 k2 侧并行 agent 的对齐锚 —— β-2 spec §1 A
//       形态契约，本表写死）**：
//       载体 = wsMissRank 段 [row·flatDim + q]（kernel2.cpp A10 契约点：
//       写者换 k1-ws、读者形状不变、段与四镜像义务零新增）；
//       missPos[req][q] for q ∈ [0, nm)：**值 = flat 下标 ∈ [0, P·topkDim)**，
//       **序 = (token, flat) 字典序**（uid 升序 = token 升序；组内 flat 升序
//       = MrgSort 稳定性（列序保 flat 序）⟹ (token, flat) 全序成立；P=1 有序
//       输入 + 行内互异 ⟹ 恒等 flat 序）；**nm = numMisses[req] 原始口径**
//       （含重复项——去重是 k2 侧 MergeAdmit' 组头判别的职责；溢出钳位
//       admissions = min(dedup, availEv) 同为消费者侧公式，清单本身不截断）；
//       边界语义：q ≥ nm 的段尾无产出义务（k2 的 Elect' 趟③ 现行为同型覆写
//       域；期 2 旧 k2 并存期本写为无消费者死写——workspace 审计污染契约下
//       未写位保持毒化，无 golden 读者）。
//   A6. P>1 stash（freeIdx 段 [row·flatDim + i]，i ∈ [0, P·effTopk)）：记录
//       序 flat 列（A5 序的源）；k1 内部中转（finalize 读），k2 compress 边界
//       后覆写 —— 对外零契约。[v3.2.1-dedup-SIMD] 写者换人 = WsDedupVf 的
//       UB 原地产物 + 壳侧 MTE 中转（DataCopyPad 一趟）——**段/序/值逐字段
//       不变**（旧 WsDedupRow 的 stashGm[i]=flat 逐位等价）。
//       [v3.2.1-finalize-SIMD] **GM stash 面整体退役**（k1 内部中转的终读者
//       WsFinalizeJointRow 随本刀退役；flat/uid 改由 B 区 packed 列 (uid<<16
//       |flat) UB 域携带——存活过扫描世，owner 搬 A 区是结构前提，见文件头）
//       ⟹ freeIdx 段回到"k2 compress 边界后覆写"的零 k1 写者态（对外仍零
//       契约；回退刀恢复 GM 中转时 A6 原文复活）。
//   A7. [v3.2.1-finalize-SIMD] curSlots/wsMissRank 行段的 MTE 写者（壳双
//       DataCopyPad，UB staging = A 区 owner'/unique 段读后原地）：curSlots
//       行段 flatDim 词固定长（A1 逐字段——含 padding=0 的 staging 侧写者）；
//       wsMissRank 行段 n 词固定长（**nm 数据依赖 ⟹ 壳不可读（#12 坑②）⟹
//       固定长**；[nm, n) = staging 残留（unique 旧值）——A5 "q ≥ nm 无产出
//       义务/无 golden 读者" 契约相容，stance 登记：毒化态→残留态）。
//   不写面：htd / dth / lru / free / avail / fifo（k2 领地）；fresh（本 kernel
//   读后清，OpFreshClear2）；sortedTok/sortedSlot/sortedOcc（k0 退役死段）；
//   tilization 张量（只读）。
//
// B. 输入面（值源 / 时序）：
//   B1. tiling（壳 GM 直读，与 k2 同缓冲值恒等）：numRequests(R)/numTokens/
//       B/topkDim/effTopk/maxModelLenP1/freeStackSize/rowsPerCore/tailRows/
//       specPositions(P)/specEnabled。
//   B2. topk_indices（pos）：**有序输入契约**（每位置列表 token 值升序，
//       compare.py --sorted-topk 激活；无序 = 契约外结果未定义 —— v3.1 同款
//       stance；P=1 的 token ≤ prev 守卫 / P>1 的去重组头序校验 = 支持域防御，
//       命中 ⟹ 该行结果未定义 + 哨兵记账不静默走错路，比参考 :605-606 更强）。
//   B3. 驻留态：lru [row·(B+8)] 有效区 [0, occ)（occ = B−avail，行级一致量
//       全员广播读）+ dth [row·(B+1)]（槽→token；spec 槽 = Step0.5 后
//       I32_MAX）+ avail。**reset/spec 时序缝合 = Step0/0.5 先于扫描**（v3.1
//       的查询级过滤分支退役：扫描时点 dth 已清洁 ⟹ spec 驻留不命中 = 旧
//       "Step0.5 清 htd ⟹ miss" 的扫描侧等价，零新分支）。
//   B4. spl（spec 阈值，仅 OpInvalidateSpecSuffix2 消费——扫描本身零 spl 读）；
//       resetMask/fresh（帧内全员冗余扫描，块一致量）；workspace（段基址，
//       A3/A5/A6 落点）。
//
// C. 等价性不变量（k2 零触碰的自证根基；逐条对账 spec §9 表）：
//   C1. 共享池语义：同 token 多位置同槽（A1 owner 单值散射 + k2 Pass C
//       patch——两侧同构）；token→slot 单射（dth↔lru 不变量，golden ③）。
//   C2. 槽 0 保留：free 栈域 {B..1}、槽 0 永不分配；token-0 虚拟驻留 =
//       unique[uid]==0 显式分支（curSlots=0，不入 numMisses——旧 C2 逐位）。
//   C3. 越界 clamp：tokSafe ∈ [0, maxModelLenP1−1]（打包/直建时 clamp——
//       搜索值 = clamp 后值，与旧 "查 htd[clamp 值]" 同域，防御面同式）。
//   C4. numMisses 算术：nm = 有效前缀内 owner<0 计数（排除 token-0）——
//       与旧 "jj<effTopk 内 curSlots==I32_MAX 计数" 恒等（A1 值域互斥）。
//   C5. 溢出钳位（spec §4 候选 2）：unique/owner 按 P·topk 定尺寸（uid ≤ q
//       恒真）⟹ 构建无数据拒绝面；miss/溢出 uid 的 curSlots = I32_MAX 表达
//       （admissions 钳位在 k2 消费者侧——**不搬参考的两处数据拒绝**
//       :744/:868：cold mtp=3 unique 5734 > 4096 在联合路径内直接吸收）。
//   C6. owner 位域：(order<<16)|slot（order = lru 序；slot ≤ B ≤ 4096 < 2^16），
//       初值 −1 哨兵 ⟹ owner ≥ 0 ⇔ hit（位域真用途 = 哨兵编码，order 位无
//       消费者——spec §5）；同 uid 至多一个 order 命中 ⟹ atomic_max 实为
//       并发安全写（spec §5 同款论证）。
//   C7. 分类兼容层：flagsUb[slot] ∈ {0,1,2}（0 候选 / 1 hit / 2 spec）+
//       lru 序直读 lruGm（lruUb staging 已随 2026-11-18 退役）—— 与 v2.9.4 MaskEmit phase A 的输出契约
//       逐字段同构（hit 标记 union 语义天然成立：槽唯一访问一次；spec 标记
//       = dth==I32_MAX 现场识别 = phase A ② 同式）⟹ E1/E2/归约尾零触碰。
//   C8. 判定门（预注册，spec §11）：期 1 = golden mtp=0 六场景逐字段零差异 +
//       k1 分项 ≤15μs + 链总 ≤0.85×重锚定；期 2 = golden mtp=0/1/3 三形状 +
//       k1-ws ≤20μs + full_75 ≤55μs + joint 覆盖率 100%（mtp=3 全场景联合路径）。
//
// [GM 写点核查表（坑 #17 适用性 —— 混合 TU 引入向量段后逐写点核对）]：
//   本 TU 的全部 GM 标量写都在 __simt_vf__ 帧 / __simt_callee__ 上下文
//   （curSlots/numMisses/freeSize/masks/counts/rbBase/handoff/missPos/
//   fresh/reset 六态/装载体）—— #17 的禁面是**向量壳层**裸 __gm__ 标量写
//   （地址生成损坏域）；帧/callee 写 = 定案实验的精确落位通道（k0 的
//   writeSortedOccFrame 同款论证）。**壳层零 GM 标量写**（MrgSort 的 TBuf
//   视图是 UB 域向量 op，非标量写）。[v3.2.1] 壳新增 MTE 搬运面：P=1 的
//   dth chunk 预读 DataCopyPad（GM→UB，k2 壳 CopyIn / k0 整段直读同族——
//   #17 的 MTE 通道本就是定案的正解面；壳层 GM 标量**读**（tiling 直读 +
//   无）不在 #17 禁面）。[v3.2.1-dedup-SIMD] 壳新增第二 MTE 面：P>1 的
//   stash 中转 DataCopyPad（**UB→GM**，k2 壳 fullQ CopyOut 同族——stash
//   从帧/callee 标量写清单移入 MTE 清单，#17 面反而收窄）。[v3.2.1-
//   finalize-SIMD] 净变动：①stash 中转 MTE 面退役（A6 面死）；②新增
//   curSlots/wsMissRank 双 DataCopyPad（UB→GM，k2 fullQ CopyOut 同族——
//   旧 WsFinalizeJointRow 的 8192+nm 次/行 GM 标量散写从帧清单整体移入
//   MTE 清单，**#17 面大幅收窄**：帧内 GM 标量写只剩 numMisses/freeSize/
//   masks/counts/rbBase/handoff 五件 t0/掩码小面）；③numMisses/freeSize 的
//   t0 GM 标量写留联合帧 phase1（旧 WsFinalizeJointRow t0 段逐字随迁——
//   帧上下文 = #17 合法域，**不得**迁壳层标量上下文）。
//
// [354 帧账（#14 链深模型）]：帧内联和 = 帧局部量 + 全部 callee 展开点
//   （reset×4 / fill / freshClear / coldZero / spec×5 / 装载体 / ws 直建+扫描
//   +终结×2 形态 / jointInit / maskEmit2）≈ k2 帧同量级（八 callee）；
//   [v3.2.1-dedup-SIMD] 净变动：dedup 展开点随 WsDedupRow 退役移出联合帧
//   （−1 点）；新增 WsDedupVf = __simd_vf__ 帧（**无 callee 链、无大局部
//   数组——帧栈 = 标量循环量 ~6 槽**；17×b32 RegTensor + 4 MaskReg = 向量
//   寄存器域不占栈，账模型按 k2 壳向量 op 类推、保守以 Reg 声明量过账 =
//   17+4——上板若 354 本帧为唯一新面，回退刀即文件头判负项）。
//   多路径并帧（冷装载 vs 正常 / P=1 vs P>1）= k2 三岔同款 envelope——分支
//   条件全 uniform。上板若 354：按链深模型表核帧，首选刀 = 扫描/终结拆相位
//   （v2.5.1 先例）。[v3.2.1] 净变动：前相 callee 群（reset×4/fill/freshClear/
//   spec×5）随前相外迁移出本帧 inline 和（−8 展开点）；WsScanRowUb 的批数组
//   （lo/hi/sv/tok/mid/pv 各 8 词）+~50 槽（ECHO_WS_SCAN_BATCH 8→4 = 回退刀）。
//   净方向 = 主帧变浅、前相帧独立——链深分布更均匀。[合帧刀 2026-11-16] 净
//   变动：EchoWsJointFrame 增帧尾打包相位 = WsPackRow 展开点 +1（~3 槽：
//   p/i 循环 + run 指针派生）+ 尾栅栏 1 道；P>1 帧 envelope 从"每行 2 帧
//   （打包帧 + 联合帧）"变"每行 1 帧（联合帧内联打包尾）"——单帧行内联和
//   增大、帧数减半，链深方向 = 联合帧变深。上板若 354 首选回退刀 = 帧尾
//   打包拆回独立 EchoWsPackFrame（形态即回本刀前状态，零新风险面）。
//   [v3.2.1-finalize-SIMD] 净变动：①联合帧 phase 拆相（单定义双发射）——
//   帧内联和 = max(phase0 分支, phase1 分支) ≤ 旧单相（跨相活跃量 nm/fsClamp
//   消失、旧帧尾栅栏退役），WsFinalizeJointRow 展开点随退役移出（−1 点，
//   WsScanRow/WsJointInitRow/WsPackRow/OpClassifyMaskEmit2 四点保留于两相）；
//   ②新增 WsFinalizeVf = __simd_vf__ 帧（无 callee 链、无大局部数组——帧栈
//   = 标量循环量 ~8 槽；~16×b32 RegTensor + 6 MaskReg = 向量寄存器域不占栈，
//   账模型按 WsDedupVf 同款过账；上板若 354 本帧为唯一新面，回退刀即文件头
//   判负项）。
// [S/V 事件对纪律（#18）]：P>1 的相位链（[v3.2.1-finalize-SIMD] 起 = 前相帧 →
//   V_S → 首行打包帧 → V_S → 壳 MrgSort → V_S + S_V → **WsDedupVf（SIMD
//   帧，packed 列版）→ V_S → 联合帧 phase0（初始化+扫描）→ V_S →
//   WsFinalizeVf（SIMD 帧）→ V_MTE3 → 壳双中转 DataCopyPad → MTE3_S →
//   联合帧 phase1（nm 承接+t0+掩码+帧尾打包）** → V_S → 下一行 MrgSort → …）
//   —— 同事 :1315-1481 的边界纪律：每行稳态 7 事件全为载荷位（V_S ①=帧尾
//   打包写 A 区 run → 下一行 MrgSort 读【SIMT 帧 → 壳向量 op】；V_S ②=
//   MrgSort（V 管道）完成 join——S_V 单独不保证向量 op 执行完毕，不可省；
//   S_V ③=S 域发布 → 帧读【壳向量 op → 帧——读权者 = WsDedupVf（B 区记录
//   读）+ 联合帧 phase0（A 区 run 世1 终读后的 owner 覆写——发射时点后于
//   MrgSort 完成，传递序闭合】；**V_S ⑤'=dedup 帧 join**【前刀 V_MTE3④ 的
//   S 侧 wait 双职拆解：MTE 中转退役后专职 join——dedup 帧 unique/packed/u
//   槽写 → phase0 的 unique/u 读 +（经 ⑤b 传递）终结帧 packed 读】；
//   **V_S ⑤b=phase0 join**【扫描写 owner'/flags/lru → 终结帧读 owner'/
//   unique——SIMT 帧 → SIMD 帧，硬边界①"打包帧写 → MrgSort 读"的同位形
//   态（读权者换成 SIMD 帧）】；**V_MTE3 ④b=终结帧 join + staging 可读**
//   【V → MTE3，#18 矩阵规范形态，前刀 ④ 同位承继；S 侧 wait 兼作帧 join ⟹
//   phase1 的 t0/掩码读 nm 槽、帧尾打包覆写 A 区均后于帧写毕——传递序闭合】；
//   **MTE3_S ⑤c=双中转完成 → phase1 发射**【MTE3 → S——帧尾打包覆写 A 区
//   run（= clobber staging 在途读者，k2 壳 P2 教训同族）⟹ 必须在 phase1
//   发射前置】；V_S ⑥=下一行①）。实况帧账：[合帧刀] = 1 帧 3 事件，
//   [dedup-SIMD 刀] = 2 帧 5 事件，**[finalize-SIMD 刀] = 4 帧发射 7 事件
//   （+2 帧：WsFinalizeVf 与联合帧 phase 拆相的二次发射；+2 事件：⑤'⑤b
//   ——④⑤ 随 stash 中转退役相抵后净 +2；MTE3 op 1→2；GM 写 96KB/行 →
//   64KB/行 = stash 32KB 往返退役红利）**；[v3.2.1] P=1 =
//   前相帧 → V_S → dth MTE 预读（DeQue = MTE2_V 完成事件）→ 扫描帧 → V_S
//   （每 chunk 一对 + 前相一对——单 chunk 块 = 2 对/块；dth 的 spec/reset
//   写由前相内 SyncGrid dcci + V_S 双重收口）。
// ===========================================================================

// ---------------------------------------------------------------------------
// [v3.2] 单值块内独占扫描（WsExclusiveScan）—— Step1 miss 计数 / P>1 去重组头
//   计数的块扫描（Elect' 趟② / k2 PackedBlockScan2 的单值退化同型；1 道纯
//   asc_syncthreads，warpTotals 单地址空间免 dcci）。grand 由调用方对
//   warpTotals 本地 Σ（确定性函数，全员同值 uniform）。
//   ⚠ 全部线程必须抵达栅栏（帧行循环 uniform ⟹ 调用点无发散）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline int32_t WsExclusiveScan(
    int32_t value, __ubuf__ int32_t* warpTotals) {
    uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    uint32_t warp = static_cast<uint32_t>(threadIdx.x) >> 5;
    uint32_t warpCount = ECHO_WS_VF_THREADS >> 5;
    int32_t inclusive = value;
    for (uint32_t offset = 1u; offset < 32u; offset <<= 1u) {
        int32_t prior = asc_shfl_up(inclusive, offset, 32u);
        if (lane >= offset) inclusive += prior;
    }
    if (lane == 31u) warpTotals[warp] = inclusive;
    asc_syncthreads();
    int32_t base = 0;
    for (uint32_t w = 0u; w < warp; ++w) base += warpTotals[w];
    return base + inclusive - value;
}

// [v3.2] 步间全栅栏（源本 = 纯 SIMT SyncGrid → k2 SyncGridEntire2 形态随迁：
//   块内 asc_syncthreads + t0 dcci_entire + asc_syncthreads；dcci 实参 =
//   workspace 基址（整 D-cache 刷，形参名目性——旧 SyncGrid 同款）。调用点：
//   ①Step0 reset 后（reset 六态 GM 写 → 扫描读）；②spec 五步间（RunSpecSteps
//   序内 4 道，职责照 v3.1）。
__simt_callee__ __aicore__ inline void WsSyncGrid(__gm__ int32_t* wsBase) {
    asc_syncthreads();
    if (threadIdx.x == 0u) {
        asc_dcci_entire(reinterpret_cast<__gm__ void*>(wsBase));
    }
    asc_syncthreads();
}

#ifdef ECHO_WS_PHASE
// [2026-11-19 k1 相位归因] 壳层相位边界写 clock() 低 32 位绝对戳。壳是标量
//   上下文，每块一次写（无并发）；读侧按 1.65 GHz 差分。只增读，不改语义。
__aicore__ inline void WsPhaseStamp(__gm__ int32_t* p, uint32_t k) {
    p[k] = static_cast<int32_t>(clock());
}
#endif

// ---------------------------------------------------------------------------
// [v3.1→v3.2 转换 callee 群]：v3.1 自由函数（__attribute__((noinline))
//   __aicore__ void + 内部行段推导）→ __simt_callee__ 单行段形参化（rowStart/
//   rowEnd 由帧传；行循环保留在 callee 内 = 帧一次调用覆全行段，语义与
//   v3.1 逐字同构）。blockDim.x → ECHO_WS_VF_THREADS（k2 转换纪律 ⑤）。
// ---------------------------------------------------------------------------

// ---- Step 0: reset（四个 Op 的行段参数化；体逐字随迁，门控 = 行级
//      resetMask——块级 anyReset 门在帧内，职责同 v3.1 ProcessA）----
__simt_callee__ __aicore__ inline void OpResetRows2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t maxModelLenP1,
    __gm__ uint8_t* resetMaskGm, __gm__ int32_t* htdGm) {
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        if (resetMaskGm[row] == 0) continue;
        uint32_t rowOff = row * maxModelLenP1;
        for (uint32_t col = threadIdx.x; col < maxModelLenP1; col += ECHO_WS_VF_THREADS) {
            htdGm[rowOff + col] = (col == 0) ? 0 : ECHO_WS_I32_MAX;
        }
    }
}

__simt_callee__ __aicore__ inline void OpResetDthLru2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B,
    __gm__ uint8_t* resetMaskGm, __gm__ int32_t* dthGm, __gm__ int32_t* lruGm) {
    // [v2.9.3] 两数组行距分家（dth = B+1 / lru = B+8 对齐化）+ lru 清零写宽
    //   [0,PITCH)（垫区覆盖方案，init-golden 的 -777 污染由它洗掉）—— 随迁。
    uint32_t dthCols = B + 1u;
    uint32_t lruPitch = ECHO_LRU_ROW_PITCH(B);
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        if (resetMaskGm[row] == 0) continue;
        uint32_t dthRowOff = row * dthCols;
        for (uint32_t col = threadIdx.x; col < dthCols; col += ECHO_WS_VF_THREADS) {
            dthGm[dthRowOff + col] = ECHO_WS_I32_MAX;
        }
        uint32_t lruRowOff = row * lruPitch;
        for (uint32_t col = threadIdx.x; col < lruPitch; col += ECHO_WS_VF_THREADS) {
            lruGm[lruRowOff + col] = 0;
        }
    }
}

__simt_callee__ __aicore__ inline void OpResetFree2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t freeStackSize,
    __gm__ uint8_t* resetMaskGm, __gm__ int32_t* freeGm) {
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        if (resetMaskGm[row] == 0) continue;
        uint32_t rowOff = row * freeStackSize;
        for (uint32_t col = threadIdx.x; col < freeStackSize; col += ECHO_WS_VF_THREADS) {
            freeGm[rowOff + col] = (col < B) ? (int32_t)(B - col) : 0;
        }
    }
}

__simt_callee__ __aicore__ inline void OpResetAvailFifo2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B,
    __gm__ uint8_t* resetMaskGm, __gm__ int32_t* availGm, __gm__ int32_t* fifoGm) {
    if (threadIdx.x == 0u) {
        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            if (resetMaskGm[row] != 0) {
                availGm[row] = (int32_t)B;
                fifoGm[row] = 1;
            }
        }
    }
}

// ---- prologue / StepF 微 Op（t0 行循环形态随迁）----
__simt_callee__ __aicore__ inline void OpFillZero2(
    uint32_t rowStart, uint32_t rowEnd, __gm__ int32_t* outGm) {
    if (threadIdx.x == 0u) {
        for (uint32_t row = rowStart; row < rowEnd; ++row) outGm[row] = 0;
    }
}

__simt_callee__ __aicore__ inline void OpFreshClear2(
    uint32_t rowStart, uint32_t rowEnd, __gm__ uint8_t* freshGm) {
    // [v2.6] fresh 尾清（正常路径分支点后 t0 清；无栅栏论证 = v3.1 OpFreshClear
    //   头注释随迁：读全部在分支点之前完成，分歧无害）。
    if (threadIdx.x == 0u) {
        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            if (freshGm[row] != 0u) freshGm[row] = 0;
        }
    }
}

__simt_callee__ __aicore__ inline void OpColdScratchZero2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t maskRowElems,
    __gm__ int32_t* masksGm, __gm__ int32_t* countsGm) {
    // [v2.8] cold 快路径的 masks/counts 零化（k2 壳 compress 的毒化防线，
    //   workspace 无清零 + 审计 I32_MAX 污染契约下壳以 counts 定界）——
    //   体随迁（行距：masks = maskRowElems / counts = 8）。
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        uint32_t mOff = row * maskRowElems;
        for (uint32_t i = threadIdx.x; i < maskRowElems; i += ECHO_WS_VF_THREADS) {
            masksGm[mOff + i] = 0;
        }
        uint32_t cOff = row * 8u;
        for (uint32_t i = threadIdx.x; i < 8u; i += ECHO_WS_VF_THREADS) {
            countsGm[cOff + i] = 0;
        }
    }
}

// ---- Step 0.5 spec 五步（体逐字随迁；行距/钳位/差分判别与 v3.1 同式）----
__simt_callee__ __aicore__ inline void OpInvalidateSpecSuffix2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t maxModelLenP1,
    __gm__ int32_t* splGm, __gm__ int32_t* dthGm, __gm__ int32_t* htdGm,
    __gm__ int32_t* wsCumsumGm) {
    uint32_t cols = B + 1u;
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        int32_t spl = splGm[row];
        uint32_t rowOff = row * cols;
        uint32_t htdRowOff = row * maxModelLenP1;
        for (uint32_t slot = threadIdx.x; slot < cols; slot += ECHO_WS_VF_THREADS) {
            int32_t tok = dthGm[rowOff + slot];
            bool spec = (tok >= spl) && (tok != ECHO_WS_I32_MAX);
            wsCumsumGm[rowOff + slot] = spec ? 1 : 0;
            if (spec) {
                dthGm[rowOff + slot] = ECHO_WS_I32_MAX;   // 槽空闲语义 + 扫描的 spec 标记源
                int32_t tokSafe = tok < 0 ? 0 : (tok > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : tok);
                htdGm[htdRowOff + tokSafe] = ECHO_WS_I32_MAX;
            }
        }
    }
}

__simt_callee__ __aicore__ inline void OpSpecCumsum2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B,
    __gm__ int32_t* wsCumsumGm, __gm__ int32_t* pushCountGm) {
    if (threadIdx.x == 0u) {
        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            int32_t acc = 0;
            for (uint32_t slot = 0; slot <= B; ++slot) {
                int32_t m = wsCumsumGm[row * (B + 1u) + slot];
                acc += m;
                wsCumsumGm[row * (B + 1u) + slot] = acc;
            }
            pushCountGm[row] = acc;
        }
    }
}

__simt_callee__ __aicore__ inline void OpSpecPushFree2(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t freeStackSize,
    __gm__ int32_t* wsCumsumGm, __gm__ int32_t* availGm, __gm__ int32_t* freeGm) {
    uint32_t cols = B + 1u;
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        int32_t avail = availGm[row];
        uint32_t rowOff = row * cols;
        uint32_t freeRowOff = row * freeStackSize;
        for (uint32_t slot = threadIdx.x; slot < cols; slot += ECHO_WS_VF_THREADS) {
            // 差分判 "本 slot 是否 spec"（cum − prevCum == 1；裸 cum>0 会误判非 spec
            //   尾段抢写同址 —— v3.1 注释随迁，实测事故档案）。
            int32_t cum = wsCumsumGm[rowOff + slot];
            int32_t prevCum = (slot == 0) ? 0 : wsCumsumGm[rowOff + slot - 1];
            if (cum - prevCum == 1) {
                int32_t writeIdx = avail + cum - 1;
                if (writeIdx < 0) writeIdx = 0;
                if (writeIdx >= (int32_t)freeStackSize) writeIdx = (int32_t)freeStackSize - 1;
                freeGm[freeRowOff + writeIdx] = (int32_t)slot;
            }
        }
    }
}

__simt_callee__ __aicore__ inline void OpSpecAvailAdd2(
    uint32_t rowStart, uint32_t rowEnd,
    __gm__ int32_t* availGm, __gm__ int32_t* pushCountGm) {
    if (threadIdx.x == 0u) {
        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            availGm[row] = availGm[row] + pushCountGm[row];
        }
    }
}

// ---------------------------------------------------------------------------
// [v3.2] 冷装载体（源本 = v3.1 FreshDispatch 的 P=1 装载循环体，单行 callee
//   化——语义推导/平价/栅栏论证全文随 v3.1 存档于 git 历史；帧级门控 =
//   allFresh && P==1 && !spec（v3.0 环二 D 的 P=1 专属门控保留，354 第八例
//   修法不回潮）。装载循环体逐字：读真实栈不硬算 nm−p / j≥effTopk 平价
//   （curSlots=0 + compact 尾填 -1）/ lru 直写分配序 / 唯一栅栏 = availOld
//   读毕 → t0 尾写 WAR。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void FreshLoadRow(
    uint32_t row, uint32_t B, uint32_t topkDim, uint32_t effTopk, uint32_t maxModelLenP1,
    uint32_t freeStackSize,
    __gm__ int32_t* availGm, __gm__ int32_t* fifoGm, __gm__ uint8_t* freshGm,
    __gm__ int32_t* freeGm, __gm__ int32_t* posGm, __gm__ int32_t* curSlotsGm,
    __gm__ int32_t* missCountGm, __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* htdGm, __gm__ int32_t* dthGm, __gm__ int32_t* lruGm) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    int32_t availOld = availGm[row];    // 全员读（算 readIdx）；行尾栅栏收口 WAR
    uint32_t rowOff = row * topkDim;    // P=1 专属门控 ⟹ flat 域真身 = row*topkDim
    uint32_t htdRowOff = row * maxModelLenP1;
    uint32_t dthRowOff = row * (B + 1u);
    uint32_t lruRowOff = row * ECHO_LRU_ROW_PITCH(B);
    uint32_t freeRowOff = row * freeStackSize;
    for (uint32_t j = t; j < topkDim; j += ECHO_WS_VF_THREADS) {
        if (j >= effTopk) {
            // 平价：curSlots=0（padding 无命中信息）+ compact 尾填 -1
            //   （admissions = effTopk ⟹ padding 段 = 尾域，与 k2 OpCompactTail2
            //   两侧 -1 逐位一致）。
            curSlotsGm[rowOff + j] = 0;
            missTokensGm[rowOff + j] = -1;
            missSlotsGm[rowOff + j] = -1;
            continue;
        }
        int32_t readIdx = availOld - (int32_t)effTopk + (int32_t)j;
        if (readIdx < 0) readIdx = 0;
        if (readIdx >= (int32_t)freeStackSize) readIdx = (int32_t)freeStackSize - 1;
        int32_t aslot = freeGm[freeRowOff + readIdx];   // 读真实栈（不绑死 init 布局）
        int32_t mpos = posGm[rowOff + j];
        int32_t mposSafe = mpos < 0 ? 0 : (mpos > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : mpos);
        curSlotsGm[rowOff + j] = aslot;
        missTokensGm[rowOff + j] = mpos;   // j 序 = 分配序 = rank 序
        missSlotsGm[rowOff + j] = aslot;
        htdGm[htdRowOff + mposSafe] = aslot;   // 唯一散射写（行内 pos 不重复契约）
        int32_t s = aslot < 0 ? 0 : (aslot > (int32_t)B ? (int32_t)B : aslot);
        dthGm[dthRowOff + s] = mpos;
        int32_t ac = aslot < 0 ? 0 : (aslot > (int32_t)B ? (int32_t)B : aslot);
        lruGm[lruRowOff + j] = ac;
    }
    asc_syncthreads();   // 装载体唯一栅栏：全员 availOld 读毕 → t0 尾写 WAR
    if (t == 0u) {
        availGm[row] = availOld - (int32_t)effTopk;
        fifoGm[row] = fifoGm[row] + 2;   // protect(f) + alloc(f+1) 合并终值
        freshGm[row] = 0;
        missCountGm[row] = (int32_t)effTopk;
    }
}

// ---------------------------------------------------------------------------
// [v3.2] P>1 打包 callee（WsPackRow）：每位置有效前缀 [0, effTopk) 的
//   (−tokSafe f32, flatId) 两词记录 → A 区 run（list p 在 A+2·p·topkDim，
//   lens = effTopk 均匀 = tiling 派生 ⟹ 壳的 MrgSort 零数据依赖）。
//   顺带 padding 清趟（jj ≥ effTopk → curSlots=0 —— v3.1 OpHitMiss 的 padding
//   写面承接：记录只打包有效前缀 ⟹ padding 位必须有独立写者）。
//   键 = −tokSafe：token < 2^18 ≪ 2^24 f32 精确域（spec §2.4；k0 的
//   I32_MAX→2^31 同款论证域）；降序输出 + 负号 = token 升序（免反向视图）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void WsPackRow(
    uint32_t row, uint32_t topkDim, uint32_t effTopk, uint32_t P,
    uint32_t flatBase, uint32_t posRowStride, uint32_t maxModelLenP1,
    __gm__ int32_t* posGm, __gm__ int32_t* curSlotsGm, __ubuf__ int32_t* recUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t rowOff = row * posRowStride;   // [2026-11-18 P=8] 行距 = Pg·topk（全局），本块只打包 P_local 个位置
    for (uint32_t p = 0u; p < P; ++p) {
        // 记录打包（有效前缀）：run 基 = A + 2·p·topkDim（词）—— 与壳 MrgSort 的
        //   MrgSortSrcList 切片同一公式（两处必须同改，k0 writeSortedOccFrame
        //   同式纪律）。键词 = run f32 视图 [2i]；flatId = run i32 [2i+1]。
        //   [2026-11-18 P=8] flatId = flatBase + p·topk + i = **全局 flat**
        //   （< Pg·topk = 16384 < 2^16，packed (uid<<16)|flat 编码域不变）；
        //   P≤4 时 flatBase=0 ⟹ 逐字等价。
        __ubuf__ int32_t* run = recUb + 2u * p * topkDim;
        __ubuf__ float* runF = reinterpret_cast<__ubuf__ float*>(run);
        for (uint32_t i = t; i < effTopk; i += ECHO_WS_VF_THREADS) {
            uint32_t j = flatBase + p * topkDim + i;
            int32_t tok = posGm[rowOff + j];
            int32_t tokSafe = tok < 0 ? 0 : (tok > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : tok);
            runF[2u * i] = -static_cast<float>(tokSafe);
            run[2u * i + 1u] = (int32_t)j;
        }
        // padding 清趟（每位置 [effTopk, topkDim)）—— A1 padding 契约的写者。
        for (uint32_t i = effTopk + t; i < topkDim; i += ECHO_WS_VF_THREADS) {
            curSlotsGm[rowOff + flatBase + p * topkDim + i] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// [v3.2] P>1 去重 callee（WsDedupRow）：读 B 区归并记录（(token, flat) 序），
//   组头谓词（token != prev —— β-2 §1 "k2 头只做判等去重"的 k1 侧承接）→
//   块扫描 → map/unique 写（A 区，run 已死）+ flat-id stash（freeIdx 段，
//   记录序）。**返回 u = unique 数**（uniform；帧级寄存器传给扫描/终结，
//   k2 OpMissScanAdmit2 返回 admissions 的同款通道）。
//   支持域防御：组头序校验隐含于去重本身（无序输入 → 组破碎 → 结果未定义
//   + 契约外声明，B2；无静默错路）。
//   组头判别 = 加载值×加载值差值（tok != prevTok，§7.6.3 安全形态——β-1
//   SortedPrefixFind idiom 同款）。
//   [v3.2.1-dedup-SIMD] **退役于设备路径**（消融终局 40.8 μs = k1 mtp=3 最大
//   头——置换本体 = WsDedupVf SIMD 帧，产出面契约逐字段等价，见下）：body
//   原样保留 = checks 组 4b 的提取面/mock 面（签名与文本提取双冻结义务——
//   本刀 checks 零触碰纪律的根基）；语义回归移交设备 golden（mtp=1/3 三形状）。
//   保留价值 = ①旧形态的 CPU 侧语义回归锚（4b 的 map/unique/stash/u 断言族
//   对新 SIMD 帧的设备侧产出 = 同一组不变量）②回退刀的落点（判负时联合帧
//   恢复本调用 + 壳侧三资产删除 = 本刀前形态）。未调用 ⟹ 编译器内联展开
//   零进二进制（__simt_callee__ inline——无链接面）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline uint32_t WsDedupRow(
    uint32_t row, uint32_t topkDim, uint32_t effTopk, uint32_t P,
    __gm__ int32_t* freeIdxGm, __ubuf__ int32_t* recUb, __ubuf__ int32_t* mapUb,
    __ubuf__ int32_t* uniqueUb, __ubuf__ int32_t* scanUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t n = P * effTopk;                       // 记录数（tiling 派生 uniform）
    uint32_t W = (n + ECHO_WS_VF_THREADS - 1u) / ECHO_WS_VF_THREADS;
    uint32_t iLo = t * W;                            // 连续段映射（前缀 = 记录序）
    uint32_t iHi = (iLo + W < n) ? (iLo + W) : n;
    __ubuf__ float* recF = reinterpret_cast<__ubuf__ float*>(recUb);
    // ---- 趟 ①：组头计数（prev 跨段 = 直接读上一记录，同帧可见）----
    int32_t cnt = 0;
    for (uint32_t i = iLo; i < iHi; ++i) {
        int32_t tok = static_cast<int32_t>(-recF[2u * i]);
        int32_t prev = (i == 0u) ? -1 : static_cast<int32_t>(-recF[2u * (i - 1u)]);
        if (tok != prev) cnt += 1;                   // 组头（含 i==0 的全局首）
    }
    // ---- 趟 ②：块扫描（1 道纯栅栏）→ excl = 本段前全部组头数 ----
    int32_t excl = WsExclusiveScan(cnt, scanUb);
    // ---- 趟 ③：map/unique/stash 写（谓词重算，免寄存器保存——Elect' 趟③
    //      同谓词重读先例）----
    uint32_t rowOff = row * (P * topkDim);
    __gm__ int32_t* stashGm = freeIdxGm + rowOff;    // flat-id stash（A6；记录序）
    uint32_t uid = static_cast<uint32_t>(excl);
    for (uint32_t i = iLo; i < iHi; ++i) {
        int32_t tok = static_cast<int32_t>(-recF[2u * i]);
        int32_t prev = (i == 0u) ? -1 : static_cast<int32_t>(-recF[2u * (i - 1u)]);
        int32_t flat = recUb[2u * i + 1u];
        if (tok != prev) {
            uniqueUb[uid] = tok;
            uid += 1;
        }
        mapUb[static_cast<uint32_t>(flat)] = (int32_t)(uid - 1u);   // 本组 uid
        stashGm[i] = flat;
    }
    // grand = u（全员冗余 Σ warpTotals —— 确定性函数 uniform）
    uint32_t warpCount = ECHO_WS_VF_THREADS >> 5;
    int32_t grand = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) grand += scanUb[w];
    return (uint32_t)(grand > 0 ? grand : 0);
}

// ---------------------------------------------------------------------------
// [v3.2.1-dedup-SIMD] P>1 去重 SIMD 帧（WsDedupVf）—— 上方 WsDedupRow 的置换
//   本体（同事 RefineUniqueMapVf :992-1069 直译 + 我们的段布局差异；发射 =
//   壳侧 asc_vf_call 无 dim3 单发——同事 :1455 形态，64-lane Reg 256B 域）。
//   算法（逐 64-lane 组，n = P·effTopk 记录 = tiling 派生 uniform）：
//     ① Gather 偶位（score = −tok f32；MrgSort 降序输出 = token 升序）+ reg
//        Gather 相邻 shift（lane 0 用跨组 lastScore carry——同事 :1036-1051
//        的组间延续机制照抄）；
//     ② 组头谓词 head = (score != previous)（NE 比较域 = f32 精确域——token
//        < 2^24 ⟹ −tok 无精度损失，spec §2.4 同款论证）；首记录哨兵 =
//        lastScore 初值 +1.0f（真 score = −tok ≤ −0.0 恒 ≠ +1.0 ⟹ 恒组头 =
//        旧形态 "i==0 全局首" 的等价面）；
//     ③ 前缀和：Unsqueeze（head 掩码排他计数，dst[0]=0）+ Add flags（含本
//        lane ⟹ inclusive）+ Add carry（前组累计 ⟹ 全局）⟹ uid = prefix − 1
//        —— 与旧形态 uid(i) = "含 i 的组头数 − 1" 逐字段同值（**无栅栏**：
//        64-lane 域内一次成形，逐 tile 栅栏群主嫌面根除）；
//     ④ Scatter 写：unique[uid] = tok（组头 lanes——uid 严格递增 ⟹ 索引唯一
//        满足 Scatter 唯一性约束）；
//     ⑤ **packed 列（记录序）**：连续 Store 到 **B 区前半 [recUb, recUb+n)
//        原地**（[v3.2.1-finalize-SIMD] 值 = (uid<<16)|flat——flat < flatDim
//        ≤ 8192 < 2^16 且 uid ≤ u ≤ n < 2^16 ⟹ 加法 = 按位或、域恒正；
//        **前刀 stash 的同位同宽改造**：flat 单列 → packed 双字段单列）——
//        帧内冲突自由的严格论证（位置式，逐字继承前刀 stash 式）：组 g（base
//        = 64g，count = 组内有效 lane 数）的写区 [base, base+count) ⊆ 累计
//        已读词域 [0, 2·(base+count))（记录 i 的词对 = 2i/2i+1 ⟹ 词 w 的读者
//        组 = w/128 ≤ g——读先于写成立；g=0 自重叠由 ①④ Gather 先于 ⑤ Store
//        的程序序解决）⟹ 与未读记录零相交。存活世 = 本帧写 → 终结帧两趟消费
//        （趟① 原地覆写为 resolved 列）——**owner 已搬 A 区 ⟹ 本段位与联合帧
//        phase0 的全部写域（owner'@A / flags@B+align8(flatDim) / lru）零相交
//        = packed 列存活过扫描世的段位根基**（旧形态 owner 初始化 [B, B+
//        flatDim) 覆写 stash 槽 = flat 列必须 GM 往返的死结，本刀拔除）。
//   [v3.2.1-finalize-SIMD] map Scatter 退役：设备路径零读者（唯一读者
//   WsFinalizeJointRow 随本刀退役；uid 由 packed 列携带——flat→uid 反查面
//   消失）；mapUb 形参随之退役（帧签名 = 本刀可变面——checks 提取的是
//   WsDedupRow 非 WsDedupVf）。
//   与母本的差异（裁剪面，非语义面）：capacity/fits 溢出分支整体不移植
//   （C5：unique/owner 按 P·topk 定尺寸、uid ≤ q 恒真 ⟹ 构建无数据拒绝
//   面——同事的 safeIndex/overflow 段无对应域）；lastToken/ctx[0]/ctx[29]/
//   ctx[6] 状态字不移植（行级全量单帧、n ≤ 8192 = 128 组——无跨帧 chunk
//   延续面）；u = 帧末 carry → **scanUb[32]**（lane 可达域 [0,64) 空槽——
//   与 warpTotals [0,16)/fsAny 64/DCE 哨兵 65/allFresh 66 互不相交；联合帧
//   phase0 全员直读，scanUb[66] 跨帧直读先例同款）。
//   354 帧账：无 callee 链/无大局部数组（帧栈 = 标量循环量 ~6 槽）；16×b32
//   RegTensor + 4 MaskReg = 向量寄存器域不占栈（k2 壳向量 op 同款账模型，
//   文件头 354 段已过账）。对齐面：Gather/Scatter 基址（recF/recU/uniqueUb
//   = 段基，A_OFF/B_OFF/UNIQUE_OFF 均词 8 对齐 = 32B ✓）；Store 目的
//   recUb+base（64 词步进 ⟹ 256B 步进 ✓，且 Store 本身免 32B 约束）。
// ---------------------------------------------------------------------------
__simd_vf__ inline void WsDedupVf(
    __ubuf__ int32_t* recUb, __ubuf__ int32_t* uniqueUb,
    __ubuf__ int32_t* ctxUb, uint32_t n) {
    using namespace AscendC;
    Reg::RegTensor<uint32_t> lane, zero, one, even, odd, previousIndex, lastIndex;
    Reg::RegTensor<uint32_t> flags, prefix, carry, uid, payload, packed;
    Reg::RegTensor<float> score, previous, lastScore, shiftScore, positive;
    Reg::RegTensor<int32_t> token;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg first, head, valid;
    Reg::Unsqueeze<uint32_t>(lane, full);
    Reg::Duplicate(zero, uint32_t{0});
    Reg::Duplicate(one, uint32_t{1});
    Reg::Duplicate(carry, uint32_t{0});   // initialCount = 0（行级全量单帧——无跨帧延续）
    Reg::Duplicate(lastScore, 1.0f);      // 首记录 previous 哨兵（真 score = −tok ≤ −0.0 恒 ≠ +1.0）
    Reg::Compares<uint32_t, CMPMODE::EQ>(first, lane, uint32_t{0}, full);
    Reg::Adds(previousIndex, lane, uint32_t(-1), full);
    Reg::Select(previousIndex, zero, previousIndex, first);   // lane 0 自指（防越界）——值由下方 Select 覆盖
    static constexpr Reg::CastTrait toInt = {
        Reg::RegLayout::UNKNOWN, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
    __ubuf__ uint32_t* recU = reinterpret_cast<__ubuf__ uint32_t*>(recUb);
    __ubuf__ float* recF = reinterpret_cast<__ubuf__ float*>(recUb);
    for (uint32_t base = 0; base < n; base += 64U) {
        uint32_t remaining = n - base;
        valid = Reg::UpdateMask<uint32_t>(remaining);
        const uint32_t count = n - base < 64U ? n - base : 64U;
        Reg::Adds(even, lane, base, full);
        Reg::ShiftLefts(even, even, int16_t{1}, full);      // 记录 i = base+lane → 键词 2i
        Reg::Adds(odd, even, uint32_t{1}, full);            // flat 词 2i+1
        Reg::Duplicate(score, 0.0f);                        // 无效 lane 置 0（尾组 lastScore 取 count−1 = 有效位）
        Reg::Gather<float, float, uint32_t>(score, recF, even, valid);
        Reg::Gather<float, uint32_t>(shiftScore, score, previousIndex);   // 相邻 shift（reg 域）
        Reg::Select(previous, lastScore, shiftScore, first);              // lane 0 = 跨组 carry
        Reg::Compare<float, CMPMODE::NE>(head, score, previous, valid);
        Reg::Select(flags, one, zero, head);
        Reg::Select(flags, flags, zero, valid);             // 无效 lane 归零（尾组守卫）
        Reg::Compares<uint32_t, CMPMODE::NE>(head, flags, uint32_t{0}, full);   // 净化掩码（全宽比较）
        Reg::Unsqueeze<uint32_t>(prefix, head);             // 排他计数
        Reg::Add(prefix, prefix, flags, full);              // + 本 lane ⟹ inclusive
        Reg::Add(prefix, prefix, carry, full);              // + 前组累计 ⟹ 全局 inclusive
        Reg::Adds(uid, prefix, uint32_t(-1), full);
        Reg::Neg(positive, score, full);
        Reg::Cast<int32_t, float, toInt>(token, positive, valid);   // tok = −score 截断
        Reg::Scatter<int32_t, uint32_t>(uniqueUb, token, uid, head);   // unique[uid] = tok（组头）
        Reg::Duplicate(payload, uint32_t{0});                          // 无效 lane 置 0（Gather 越界免疫预置）
        Reg::Gather<uint32_t, uint32_t, uint32_t>(payload, recU, odd, valid);
        // [v3.2.1-finalize-SIMD] packed = (uid<<16)|flat（Add = 按位或：flat < 2^16
        //   与 uid<<16 域不相交 ⟹ 无进位）——取代 flat 单列；map[flat]=uid 的
        //   Scatter 随 map 零读者退役（uid 由 packed 列携带进终结帧）
        Reg::ShiftLefts(packed, uid, int16_t{16}, full);
        Reg::Add(packed, packed, payload, full);
        Reg::Store(recU + base, packed, count);            // packed[base+lane]（记录序，原地——头注释⑤严格式）
        Reg::Duplicate(lastIndex, uint32_t{63});
        Reg::Gather<uint32_t, uint32_t>(carry, prefix, lastIndex);      // 组间延续：inclusive 总数
        Reg::Duplicate(lastIndex, count - 1U);
        Reg::Gather<float, uint32_t>(lastScore, score, lastIndex);      // 末有效 lane 的 score
    }
    // u = carry（帧末总组头数）→ ctx 槽 32（Scatter 索引 = lane 值 ⟹ 精确落位
    //   slot 32；联合帧全员直读）
    Reg::Compares<uint32_t, CMPMODE::EQ>(head, lane, uint32_t{32}, full);
    Reg::Scatter<uint32_t, uint32_t>(reinterpret_cast<__ubuf__ uint32_t*>(ctxUb), carry, lane, head);
}

// ---------------------------------------------------------------------------
// [v3.2] P=1 直建 callee（WsBuildDirectRow）—— spec §4 P=1 形态：单路有序互异
//   ⟹ unique = 该行有效前缀本身、map = 恒等（uid = j，不存储）。产出：
//   unique（A 区）+ owner 初始化（B 区，−1 哨兵）+ flagsUb 清零（B 区）。
//   **输入序守卫**：合并谓词 token ≤ prev（一次相邻扫——重复或无序同时拒绝，
//   比参考 :605-606 的 == 判别更强，spec §2.9-3）；命中 ⟹ 契约外（结果未
//   定义）+ never-true 哨兵记账（scanUb[65] 死槽，DCE 防御——轮 E 三件套
//   同款：谓词 = 加载值派生和 vs 常量，§7.6.3 安全形态）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void WsBuildDirectRow(
    uint32_t row, uint32_t topkDim, uint32_t effTopk, uint32_t maxModelLenP1,
    __gm__ int32_t* posGm, __ubuf__ int32_t* uniqueUb, __ubuf__ int32_t* ownerUb,
    __ubuf__ int32_t* flagsUb, __ubuf__ int32_t* scanUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t rowOff = row * topkDim;
    // unique 构建 + 相邻序守卫（pair (j-1, j) 的检查者 = 线程 j strided ——
    //   每对恰一个检查者）。flagsUb 清零独立小件（WsClearFlags，帧内调用）。
    int32_t guardSum = 0;
    for (uint32_t j = t; j < topkDim; j += ECHO_WS_VF_THREADS) {
        if (j < effTopk) {
            int32_t tok = posGm[rowOff + j];
            int32_t tokSafe = tok < 0 ? 0 : (tok > (int32_t)(maxModelLenP1 - 1) ? (int32_t)(maxModelLenP1 - 1) : tok);
            uniqueUb[j] = tokSafe;      // uid = j（有效前缀内序）
            if (j > 0u) {
                int32_t prev = posGm[rowOff + j - 1u];
                if (tok <= prev) guardSum += 1;   // 契约外记账（哨兵消费）
            }
        }
        ownerUb[j] = -1;              // owner 初始化（−1 哨兵 —— C6）
    }
    if (guardSum > 0) scanUb[65] = guardSum;         // never-true 哨兵（DCE 防御，[0,128) 死槽 65）
}

// ---------------------------------------------------------------------------
// [v3.2] flagsUb 清零独立小件（WsClearFlags）：直建/联合两形态共用（清零界
//   = B+1，phase A 逐字）；独立成 callee = 直建 callee 的帧面瘦身（354 帧账：
//   三段初始化各占 ~3 槽，合帧无益）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void WsClearFlags(
    uint32_t B, __ubuf__ int32_t* flagsUb) {
    for (uint32_t s = threadIdx.x; s <= B; s += ECHO_WS_VF_THREADS) {
        flagsUb[s] = 0;
    }
}

// ---------------------------------------------------------------------------
// [v3.2] 联合初始化 callee（WsJointInitRow，P>1）：owner −1 初始化（[v3.2.1-
//   finalize-SIMD] 起段位 = A 区前半【旧 map 槽】——ownerUb 由调用方宏切片传
//   入，callee 形参驱动零改；归并记录已死——壳事件链收口后复用）+ flagsUb 清
//   零。unique 已由 WsDedupVf 写（A 区后半，活到终结帧）；B 区前半 = packed 列
//   （去重帧产物，与 owner'/flags 写域零相交——存活过扫描世）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void WsJointInitRow(
    uint32_t topkDim, uint32_t B, uint32_t P,
    __ubuf__ int32_t* ownerUb, __ubuf__ int32_t* flagsUb, uint32_t clearFlags) {
    uint32_t n = P * topkDim;
    for (uint32_t i = threadIdx.x; i < n; i += ECHO_WS_VF_THREADS) {
        ownerUb[i] = -1;
    }
    // [2026-11-18 P=8] flags 跨位置块累计：只有 chunk 0 清；chunk>0 保留
    //   上一块的 hit/spec 标记（mask emit 在末块消费全局 flags）。
    if (clearFlags != 0u) WsClearFlags(B, flagsUb);
}

// ---------------------------------------------------------------------------
// [v3.2] 驻留驱动扫描 callee（WsScanRow）—— **OpHitMiss 的 hit 判定层置换
//   本体**（spec §5：沿 lru 序扫 capacity 槽 × UB 二分 unique + owner
//   atomic_max + flags 标记；[2026-11-18] lruUb staging 退役）。P=1/P>1 共用
//   （搜索域上界 u 帧传：P=1 = effTopk / P>1 = 去重产物——[v3.2.1-dedup-SIMD]
//   起经 scanUb[32]（SIMD 帧写）由联合帧承接传入，旧 WsDedupRow 返回值同值）。
//   相位（帧内序）：
//     ① dth 协作预热（轮 E 资产复用——**变体 = slot 序**：全 block 连续段分摊
//        摸热 dth 行数据区 [1, B+1)（顺序预取友好，spec §5 "比 lru 序预热更
//        优"）；DCE 防御 = preSum 累加 + never-true 哨兵写 scanUb[65]（死槽，
//        [0,128) 与 fsAny 槽 64 相邻不冲突——slot 65 轮 E 同款）；条件栅栏
//        if (occ != 0)（块一致量无发散，轮 E 同款）。
//     ② 扫描：order strided（grid-stride 共序），每序：
//        sl = lru[order]（GM 直读；[2026-11-18] 不再写 UB staging）；
//        tok = dth[clamp(slot)]；
//        tok==I32_MAX ⟹ spec 槽（flagsUb=2，phase A ② 同式）；
//        否则 UB 二分 unique[0,u)（12 探 @2048/4096——UB 域 ~30 cyc/探【估】，
//        spec §1 第一层的域搬迁本体）→ 命中 ⟹ atomic_max(owner+uid,
//        (order<<16)|slot)（C6）+ flagsUb[slot]=1（hit 标记，C7）；未中 ⟹
//        候选（flagsUb 保持 0）。
//   **phase A 重放消失的实现**：扫描产出 flagsUb（lru 序由 lruGm 直读——
//   [2026-11-18] lruUb staging 退役；phase A 的输出契约
//   逐字段同构，C7）⟹ E1/E2 输入直读 UB（旧 "curSlots GM 重放 + dth 随机
//   读" 的整段成本消失——spec §6 处置表期 1 形态）。
//   顺序语义（分类免费的根基，spec §1 第三层）：lru 序天然就是候选序——
//   E1/E2 的位置序秩链 = 旧 phase B/C' 逐字（victim = 位置序前 fsClamp 个
//   候选）。
//   §7.6.3 谓词审计：tok != I32_MAX（常量 eq 安全）/ unique[mid] < tok（加载
//   ×局部关系）/ unique[lo] == tok（加载×局部 eq——旧 chunk-merge 同式先例）/
//   order < occ（循环界）—— 零 "加载值 vs 运行时形参 eq/ne" 形态。
//   [v3.2.1] 本函数 = P>1 联合帧现役 + checks mock 提取面（**签名受 mock
//   冻结**——check_echo_kernel_host.py 的 12 参调用不可动）。P=1 路径已迁
//   WsScanRowUb（MTE staging 孪生）——语义级改动必须两处同改（孪生义务，
//   详见其头注释）。
// ---------------------------------------------------------------------------
// [2026-11-20 mask 融合] Popcnt32W 前移（WsScanRow 扫描期计数需要；原定义在
//   mask emit 族）。定义体逐字不变。
__simt_callee__ __aicore__ inline uint32_t Popcnt32W(uint32_t x) {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    x = (x + (x >> 4u)) & 0x0F0F0F0Fu;
    x = (x + (x >> 8u)) & 0x00FF00FFu;
    return (x + (x >> 16u)) & 0x000000FFu;
}

__simt_callee__ __aicore__ inline void WsScanRow(
    uint32_t row, uint32_t B, uint32_t occ, uint32_t u, uint32_t maxModelLenP1,
    __gm__ int32_t* lruGm, __gm__ int32_t* dthGm,
    __ubuf__ int32_t* uniqueUb, __ubuf__ int32_t* ownerUb,
    __ubuf__ int32_t* flagsUb, __ubuf__ int32_t* scanUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t lruRowOff = row * ECHO_LRU_ROW_PITCH(B);
    uint32_t dthRowOff = row * (B + 1u);
    // ---- [2026-11-19 桶表] unique[0,u) 的 257 项前缀表：start[b] = 首个
    //      unique≥(b<<shift) 的 uid，b∈[0,256]；桶内 ~u/256 项（~5 步二分）
    //      替代全量 13 步。表落 scanUb + ECHO_WS_RB_OFF（rb 段；扫描期死区——
    //      MaskEmit 在 phase1 才写 rbUb，逐行重建互不干扰）。lower_bound 由
    //      257 个线程各做 1 次（512 线程 1 轮/128 线程 3 轮，grid-stride）。
    //      shift 选择：max token < 256<<shift（b=256 直接取 u，免溢出）。
    uint32_t shift = 0u;
    uint32_t lastTok = (maxModelLenP1 > 0u) ? (maxModelLenP1 - 1u) : 0u;
    while ((lastTok >> shift) >= 256u) ++shift;
    __ubuf__ int32_t* bktUb = scanUb + ECHO_WS_RB_OFF;
    for (uint32_t b = t; b <= 256u; b += ECHO_WS_VF_THREADS) {
        uint32_t lo = 0u, hi = u;
        if (b == 256u) {
            lo = u; hi = u;
        } else {
            uint32_t key = b << shift;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (uniqueUb[mid] < (int32_t)key) lo = mid + 1u;
                else hi = mid;
            }
        }
        bktUb[b] = static_cast<int32_t>(lo);
    }
    // ---- ① dth 行协作预热（occ!=0 门——域空自洽同轮 E；slot 序 = dth 数据区
    //      [1, B+1) 顺序摸热，每线程 ceil(B/512) = 8 词；DCE 防御 = 非负计数
    //      累加 + never-true 哨兵写 scanUb[65]（死槽；**计数形态而非求和**：
    //      dth 数据区含 I32_MAX 空槽哨兵，i32 求和会回绕（坑 #6 无 64 位），
    //      计数 ∈ [0, B] 恒非负 ⟹ 哨兵恒假且加载被消费）----
    if (occ != 0u) {
        uint32_t warmStride = (B + ECHO_WS_VF_THREADS - 1u) / ECHO_WS_VF_THREADS;
        uint32_t wLo = t * warmStride;
        uint32_t wHi = wLo + warmStride;
        if (wHi > B) wHi = B;   // 末线程钳位（ceil 分摊尾段）
        int32_t preCnt = 0;
        for (uint32_t k = wLo; k < wHi; ++k) {
            preCnt += (dthGm[dthRowOff + 1u + k] > 0) ? 1 : 0;   // dth 数据区 slot k ↔ 下标 k+1（槽 0 保留不驻留）
        }
        if (preCnt < 0) scanUb[65] = preCnt;   // never-true 哨兵（计数 ≥ 0 恒假；防御域外落死槽）
    }
    asc_syncthreads();   // 桶表 + 预热完成 → 扫描读（occ 块一致 ⟹ 无发散；轮 E 同款）
    // ---- ② 驻留驱动扫描（warp 连续 32 order = 一个 mask word；lru 是排列
    //      ⟹ 每槽至多一访）。[2026-11-20 mask 融合] 扫描同时 ballot 出
    //      cand/hit 掩码与每 warp 计数，供 phase1 的 OpEmitMasksFused 直接
    //      使用——去掉旧 E1 的 lru/flags 重读与 E2 ballot。B>8192 时 rb 段
    //      放不下 2*nWords 掩码，保持旧 OpClassifyMaskEmit2 路径。----
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5u;
    const uint32_t warpCount = ECHO_WS_VF_THREADS >> 5u;
    const uint32_t nWords = (B + 31u) >> 5u;
    const uint32_t wpw = (nWords + warpCount - 1u) / warpCount;
    uint32_t swLo = warp * wpw;
    uint32_t swHi = (swLo >= nWords || swLo + wpw > nWords) ? nWords : (swLo + wpw);
    const bool fuseMask = (B <= 8192u);
    __ubuf__ int32_t* fMaskUb = scanUb + ECHO_WS_RB_OFF + ECHO_WS_FMASK_OFF;
    uint32_t myCand = 0u, myHit = 0u;
    if (fuseMask) {
        for (uint32_t w = swLo; w < swHi; ++w) {
            uint32_t order = (w << 5u) + lane;
            bool isCand = false, isHit = false;
            if (order < occ) {
                int32_t slot = lruGm[lruRowOff + order];
                int32_t sv = slot < 0 ? 0 : (slot > (int32_t)B ? (int32_t)B : slot);
                int32_t tok = dthGm[dthRowOff + (uint32_t)sv];
                if (tok == ECHO_WS_I32_MAX) {
                    flagsUb[(uint32_t)sv] = 2;             // spec 槽（Step0.5 后现场识别）
                } else {
                    // UB 桶内二分（1 次桶定位 + ~5 步；表越界回退全量 [0,u)）。
                    uint32_t bkt = ((uint32_t)tok) >> shift;
                    if (bkt > 255u) bkt = 255u;
                    uint32_t lo = (uint32_t)bktUb[bkt];
                    uint32_t hi = (uint32_t)bktUb[bkt + 1u];
                    if (hi > u) hi = u;
                    if (lo > hi) { lo = 0u; hi = u; }
                    while (lo < hi) {
                        uint32_t mid = (lo + hi) >> 1;
                        if (uniqueUb[mid] < tok) lo = mid + 1u;
                        else hi = mid;
                    }
                    if (lo < u && uniqueUb[lo] == tok) {
                        // hit：owner 打包（(order<<16)|sv；C6 契约 = 每 hit 一次 RMW）
                        asc_atomic_max(ownerUb + lo,
                                       (int32_t)((order << 16) | (uint32_t)sv));
                        flagsUb[(uint32_t)sv] = 1;         // hit 标记（C7）
                        isHit = true;
                    } else {
                        isCand = true;                     // 未中 = 候选
                    }
                }
            }
            uint32_t cm = asc_ballot(isCand ? 1 : 0);
            uint32_t hm = asc_ballot(isHit ? 1 : 0);
            if (lane == 0u) {
                fMaskUb[w] = static_cast<int32_t>(cm);
                fMaskUb[nWords + w] = static_cast<int32_t>(hm);
                myCand += Popcnt32W(cm);
                myHit += Popcnt32W(hm);
            }
        }
        if (lane == 0u) {
            scanUb[warp] = static_cast<int32_t>(myCand | (myHit << 16));
        }
    } else {
        // B>8192（P=8/B=16384）：与第二轮逐字同路径（grid-stride；无 ballot/
        //   无掩码写），由旧 OpClassifyMaskEmit2 在 phase1 重读 lru/flags。
        for (uint32_t order = t; order < occ; order += ECHO_WS_VF_THREADS) {
            int32_t slot = lruGm[lruRowOff + order];
            int32_t sv = slot < 0 ? 0 : (slot > (int32_t)B ? (int32_t)B : slot);
            int32_t tok = dthGm[dthRowOff + (uint32_t)sv];
            if (tok == ECHO_WS_I32_MAX) {
                flagsUb[(uint32_t)sv] = 2;
                continue;
            }
            uint32_t bkt = ((uint32_t)tok) >> shift;
            if (bkt > 255u) bkt = 255u;
            uint32_t lo = (uint32_t)bktUb[bkt];
            uint32_t hi = (uint32_t)bktUb[bkt + 1u];
            if (hi > u) hi = u;
            if (lo > hi) { lo = 0u; hi = u; }
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (uniqueUb[mid] < tok) lo = mid + 1u;
                else hi = mid;
            }
            if (lo < u && uniqueUb[lo] == tok) {
                asc_atomic_max(ownerUb + lo,
                               (int32_t)((order << 16) | (uint32_t)sv));
                flagsUb[(uint32_t)sv] = 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// [v3.2.1] P=1 驻留扫描 callee（WsScanRowUb）—— WsScanRow 的 **MTE-staging
//   孪生版**（孪生同改义务：与 WsScanRow 的差异仅三处——① dth 读源 __gm__
//   → __ubuf__ staging（壳 DataCopyPad 整窗预读）② dth slot 序协作预热整体
//   退役（MTE 整窗搬 = 预热的职能超集——轮 E 资产在 P=1 路退役、P>1 路随
//   WsScanRow 保留）③ 扫描 8 槽批式化（ILP 重构，见下）。**改任一侧的语义
//   必须两处同改**。P=1 主帧（EchoWsVfFrame）专用；P>1 联合帧仍用
//   WsScanRow（壳相位链领域零触碰——并行 agent 边界）。
//   [staging 索引契约] row = chunk 内局部行号（0 基）；lruSrc = lruGm +
//   chunkStart·ECHO_LRU_ROW_PITCH(B)（帧内正偏移重定基）；dthUb = 壳 MTE
//   chunk 拷贝的 staging 基（chunk 行窗连续打包、pitch = B+1 与 GM dth 张量
//   同距）。三者配套 ⟹ 函数体内 row·PITCH / row·(B+1) 乘法与 WsScanRow
//   逐字同式。本函数不进 checks 提取清单（受 mock 冻结签名约束的是
//   WsScanRow——提取面不动）⟹ 语义覆盖 = 设备 golden（P=1 六场景）+
//   WsScanRow 的 CPU mock 孪生。
//   [批式扫描形态]（本刀的性能本体——SIMT 帧内 ILP，非 SIMD 化）：
//     phase 1 载入：每线程一批 W=8 个 order（order = t + (i0+k)·512），8 路
//       lru GM + 8 路 dth UB 载入独立在途（旧形态 = 每槽 lru→dth 两级依赖
//       载入链 × occ/512 槽串行——跨槽零重叠）；
//     phase 2 二分：探针按级交错——每级 8 路独立 UB 探针并行发射，依赖链
//       = lv×UBlat（旧 = iters×lv×UBlat）；收敛后的多余级探针读有效槽、
//       更新被 lo<hi 谓词抑制（no-op 不变量——批式化的标准防御）；
//     phase 3 判定：spec 槽标记 / 命中 owner+flags / 未中候选（逐字）。
//   输出面（flagsUb/owner）与 WsScanRow 逐字段同构；写序无关性 =
//   lru 排列每槽至多一访 ⟹ flags 无 WAW、owner 每 uid 单写者
//   （C6/C7 原论证随迁）——批式重排不改任何输出位。
//   §7.6.3 谓词审计：pv[k] < tok[k]（加载×局部拷贝）/ uniqueUb[lo[k]] ==
//   tok[k]（加载×局部 eq——WsScanRow 同式先例）/ order < occ（局部算术×
//   形参）/ tok[k] == ECHO_WS_I32_MAX（加载×常量）—— 零 "加载值 vs 运行时
//   形参 eq/ne" 形态。
//   [354 帧账] 批数组 lo/hi/sv/tok/mid/pv 各 8 词 + 杂项 ≈ +50 槽（相对
//   WsScanRow 净增；回退刀 = ECHO_WS_SCAN_BATCH 8→4）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void WsScanRowUb(
    uint32_t row, uint32_t B, uint32_t occ, uint32_t u, uint32_t maxModelLenP1,
    __gm__ int32_t* lruSrc, __ubuf__ int32_t* dthUb,
    __ubuf__ int32_t* uniqueUb, __ubuf__ int32_t* ownerUb,
    __ubuf__ int32_t* flagsUb, __ubuf__ int32_t* scanUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t lruRowOff = row * ECHO_LRU_ROW_PITCH(B);
    uint32_t dthRowOff = row * (B + 1u);
    // 探针级数 = ceil(log2(u+1))（u=2048 → 12；帧内 uniform——全员同值无发散）
    uint32_t lv = 0u;
    while ((1u << lv) < (u + 1u)) ++lv;
    uint32_t iters = (occ + ECHO_WS_VF_THREADS - 1u) / ECHO_WS_VF_THREADS;
    constexpr uint32_t W = ECHO_WS_SCAN_BATCH;
    for (uint32_t i0 = 0u; i0 < iters; i0 += W) {
        uint32_t lo[W], hi[W];
        int32_t sv[W], tok[W];
        // ---- phase 1：批载入（8 路 lru GM + 8 路 dth staging——独立在途）----
        for (uint32_t k = 0u; k < W; ++k) {
            uint32_t o = t + (i0 + k) * ECHO_WS_VF_THREADS;
            bool act = o < occ;
            int32_t sl = 0;
            if (act) {
                sl = lruSrc[lruRowOff + o];
                // [2026-11-18] lru staging 退役——mask emit 直读 lruGm 顺序流。
            }
            sv[k] = sl < 0 ? 0 : (sl > (int32_t)B ? (int32_t)B : sl);
            // 未激活槽 tok=0 + 搜索域空（phase 2 no-op）；spec 槽（I32_MAX）
            // 同式置空 + phase 3 现场识别（WsScanRow 的 continue 前置语义等价）
            tok[k] = act ? dthUb[dthRowOff + (uint32_t)sv[k]] : 0;
            lo[k] = 0u;
            hi[k] = (act && tok[k] != ECHO_WS_I32_MAX) ? u : 0u;
        }
        // ---- phase 2：批式二分 unique[0, u)（lower-bound；级交错）----
        for (uint32_t step = 0u; step < lv; ++step) {
            int32_t pv[W];
            uint32_t mid[W];
            for (uint32_t k = 0u; k < W; ++k) {
                mid[k] = (lo[k] + hi[k]) >> 1;
                pv[k] = uniqueUb[mid[k]];
            }
            for (uint32_t k = 0u; k < W; ++k) {
                if (lo[k] < hi[k]) {                 // 收敛/spec/未激活：更新抑制（no-op）
                    if (pv[k] < tok[k]) lo[k] = mid[k] + 1u;
                    else hi[k] = mid[k];
                }
            }
        }
        // ---- phase 3：判定（spec 标记 / 命中 owner 打包 + flags / 未中候选）----
        for (uint32_t k = 0u; k < W; ++k) {
            uint32_t o = t + (i0 + k) * ECHO_WS_VF_THREADS;
            if (o >= occ) continue;                  // 未激活槽整槽跳过（含 o 哨兵路）
            if (tok[k] == ECHO_WS_I32_MAX) {
                flagsUb[(uint32_t)sv[k]] = 2;        // spec 槽（Step0.5 后现场识别——逐字）
                continue;
            }
            if (lo[k] < u && uniqueUb[lo[k]] == tok[k]) {
                // hit：owner 打包（(order<<16)|sv；−1 哨兵 ⟹ owner≥0 ⇔ hit，
                //   C6 逐字）。atomic_max = 并发安全写（token 至多占一槽 ⟹
                //   同 uid 单争用者——WsScanRow 原论证）。
                asc_atomic_max(ownerUb + lo[k], (int32_t)((o << 16) | (uint32_t)sv[k]));
                flagsUb[(uint32_t)sv[k]] = 1;        // hit 标记（C7；槽唯一访问 ⟹ 无 WAW）
            }
            // 未中 = 候选（flagsUb 保持 0 —— E1 的 isCand 路径）
        }
    }
}

// ---------------------------------------------------------------------------
// [v3.2] P=1 终结 callee（WsFinalizeFlatRow）：curSlots 契约映射（A1）+
//   miss 计数/missPos 顺产（A5）+ t0 GM 输出（A2）。两趟（计数 → 块扫描 →
//   missPos 写）+ 连续段映射（前缀 = j 序 = token 序 = (token, flat) 序——
//   P=1 有序+互异 ⟹ 三序合一，A5 的 P=1 恒等形式）。
//   [返回值] nm（uniform）—— 帧级寄存器传给掩码发射段的 fsClamp 折算
//   （免 numMissesGm 的帧内跨线程 GM 读 + dcci——k2 OpMissScanAdmit2 返回
//   admissions 的同款通道）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline int32_t WsFinalizeFlatRow(
    uint32_t row, uint32_t topkDim, uint32_t effTopk, uint32_t B,
    int32_t avail, __gm__ int32_t* curSlotsGm, __gm__ int32_t* wsMissRankGm,
    __gm__ int32_t* numMissesGm, __gm__ int32_t* freeSizeGm,
    __ubuf__ int32_t* ownerUb, __ubuf__ int32_t* uniqueUb, __ubuf__ int32_t* scanUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t rowOff = row * topkDim;
    uint32_t W = (topkDim + ECHO_WS_VF_THREADS - 1u) / ECHO_WS_VF_THREADS;
    uint32_t jLo = t * W;
    uint32_t jHi = (jLo + W < topkDim) ? (jLo + W) : topkDim;
    // ---- 趟 ①：curSlots 写 + miss 计数 ----
    int32_t cnt = 0;
    for (uint32_t j = jLo; j < jHi; ++j) {
        if (j >= effTopk) {
            curSlotsGm[rowOff + j] = 0;            // padding（A1）
            continue;
        }
        int32_t tok = uniqueUb[j];                  // uid = j ⟹ token 直读（map 恒等不存储）
        if (tok == 0) {
            curSlotsGm[rowOff + j] = 0;            // C2 token-0 虚拟驻留（hit 槽 0）
        } else {
            int32_t ow = ownerUb[j];
            if (ow >= 0) curSlotsGm[rowOff + j] = ow & 0xFFFF;   // hit 槽位（A1）
            else { curSlotsGm[rowOff + j] = ECHO_WS_I32_MAX; cnt += 1; }   // miss
        }
    }
    // ---- 趟 ②：块扫描（1 道栅栏）→ missPos 写（谓词重算，Elect' 趟③先例）----
    int32_t excl = WsExclusiveScan(cnt, scanUb);
    uint32_t run = 0u;
    for (uint32_t j = jLo; j < jHi; ++j) {
        if (j >= effTopk) continue;
        int32_t tok = uniqueUb[j];
        if (tok == 0) continue;
        if (ownerUb[j] < 0) {
            wsMissRankGm[rowOff + (uint32_t)(excl + (int32_t)run)] = (int32_t)j;   // A5 missPos（升序流）
            run += 1u;
        }
    }
    // ---- grand（冗余 Σ，uniform）→ nm/fs；t0 GM 输出（A2）----
    uint32_t warpCount = ECHO_WS_VF_THREADS >> 5;
    int32_t nm = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) nm += scanUb[w];
    if (nm < 0) nm = 0;
    if (t == 0u) {
        numMissesGm[row] = nm;
        int32_t fs = nm - avail;
        if (fs < 0) fs = 0;
        freeSizeGm[row] = fs;
        if (fs != 0) scanUb[64] = 1;   // [C1] fsAny（帧首清零，行末 t0 读——帧尾 handoff 源）
    }
    return nm;
}

// ---------------------------------------------------------------------------
// [v3.2] P>1 终结 callee（WsFinalizeJointRow）：迭代 flat-id stash（GM，
//   记录序 = (token, flat) 序，A6）+ map/owner/unique（UB）→ curSlots 映射 +
//   miss 计数/missPos（升序流）。两趟 + 块扫描同 Flat 形态。[返回值] nm（同
//   Flat 的帧级寄存器通道）。
//   [v3.2.1-finalize-SIMD] **退役于设备路径**（消融终局第二刀：finalize 家族
//   19.7 μs = k1 mtp=3 第二大头——置换本体 = WsFinalizeVf SIMD 帧 + 壳双 MTE
//   中转 + 联合帧 phase 拆相的 t0/mask 承接相，产出面契约逐字段等价，见下）
//   body 原样保留 = checks 组 4b 的提取面/mock 面（14 参签名与文本提取双冻结
//   义务——本刀 checks 零触碰纪律的根基）；语义回归移交设备 golden（mtp=1/3
//   三形状）。保留价值 = ①旧形态 CPU 侧语义回归锚（4b 的 curSlots/missPos/
//   nm 断言族对新 SIMD 帧的设备侧产出 = 同一组不变量）②回退刀的落点（判负时
//   联合帧恢复单相 + 本调用恢复 + WsDedupVf 恢复 map Scatter/flat Store +
//   壳恢复 stash MTE = 本刀前形态，见文件头回退刀条目）。未调用 ⟹ 编译器
//   内联展开零进二进制（__simt_callee__ inline——无链接面）。
//   ⚠ 退役态的段位错配登记：本 body 的 mapUb/ownerUb 语义 = 旧布局（map@A、
//   owner@B）——新布局 owner@A/map 无；**仅作 checks mock 语义锚（mock 自带
//   独立数组，不落段位）**，设备路径永不进入（回退刀连同段位一起恢复）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline int32_t WsFinalizeJointRow(
    uint32_t row, uint32_t topkDim, uint32_t effTopk, uint32_t P, uint32_t B,
    int32_t avail, __gm__ int32_t* curSlotsGm, __gm__ int32_t* freeIdxGm,
    __gm__ int32_t* wsMissRankGm, __gm__ int32_t* numMissesGm, __gm__ int32_t* freeSizeGm,
    __ubuf__ int32_t* mapUb, __ubuf__ int32_t* ownerUb, __ubuf__ int32_t* uniqueUb,
    __ubuf__ int32_t* scanUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t n = P * effTopk;
    uint32_t flatDim = P * topkDim;
    uint32_t rowOff = row * flatDim;
    __gm__ int32_t* stashGm = freeIdxGm + rowOff;
    uint32_t W = (n + ECHO_WS_VF_THREADS - 1u) / ECHO_WS_VF_THREADS;
    uint32_t iLo = t * W;
    uint32_t iHi = (iLo + W < n) ? (iLo + W) : n;
    // ---- 趟 ①：curSlots 写（stash 记录序）+ miss 计数 ----
    int32_t cnt = 0;
    for (uint32_t i = iLo; i < iHi; ++i) {
        uint32_t flat = (uint32_t)stashGm[i];
        int32_t uid = mapUb[flat];
        int32_t tok = uniqueUb[(uint32_t)uid];
        if (tok == 0) {
            curSlotsGm[rowOff + flat] = 0;            // C2 token-0
        } else {
            int32_t ow = ownerUb[(uint32_t)uid];
            if (ow >= 0) curSlotsGm[rowOff + flat] = ow & 0xFFFF;   // hit（同 token 多位同槽，A1/C1）
            else { curSlotsGm[rowOff + flat] = ECHO_WS_I32_MAX; cnt += 1; }
        }
    }
    // ---- 趟 ②：块扫描 → missPos（记录序 = (token, flat) 序，A5）----
    int32_t excl = WsExclusiveScan(cnt, scanUb);
    uint32_t run = 0u;
    for (uint32_t i = iLo; i < iHi; ++i) {
        uint32_t flat = (uint32_t)stashGm[i];
        int32_t uid = mapUb[flat];
        if (uniqueUb[(uint32_t)uid] == 0) continue;
        if (ownerUb[(uint32_t)uid] < 0) {
            wsMissRankGm[rowOff + (uint32_t)(excl + (int32_t)run)] = (int32_t)flat;
            run += 1u;
        }
    }
    // ---- grand → nm/fs（原始口径跨位置不去重，A2/C4）+ t0 GM 输出 ----
    uint32_t warpCount = ECHO_WS_VF_THREADS >> 5;
    int32_t nm = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) nm += scanUb[w];
    if (nm < 0) nm = 0;
    if (t == 0u) {
        numMissesGm[row] = nm;
        int32_t fs = nm - avail;
        if (fs < 0) fs = 0;
        freeSizeGm[row] = fs;
        if (fs != 0) scanUb[64] = 1;
    }
    return nm;
}

// ---------------------------------------------------------------------------
// [v3.2.1-finalize-SIMD] P>1 终结 SIMD 帧（WsFinalizeVf）—— 上方
//   WsFinalizeJointRow 的置换本体（形态母板 = WsDedupVf + 同事 HotCompactVf
//   的两趟 LocalMemBar 形态；发射 = 壳侧 asc_vf_call 无 dim3 单发——同
//   WsDedupVf，读权者的 V_S⑤b 收口在壳体）。输入：packed 列 [recUb, recUb+n)
//   （去重帧产物，记录序 = (token,flat) 序——**flat/uid 双字段单列**）+
//   unique/owner'（A 区——owner' = 联合帧 phase0 扫描 atomic_max 产物）。
//   趟① resolve（逐 64-lane 组）：Gather packed[i] → flat = &0xFFFF / uid =
//   >>16（uint32 逻辑右移）→ Gather unique[uid]（tok）/ owner'[uid]（ow）→
//   判别 tokZero（C2）/ owGe0（C6）→ cs16 = tokZero?0:(owGe0? ow&0xFFFF:
//   0xFFFF)（16 位编码：slot ≤ B ≤ 8192 < 0xFFFF ⟹ 0xFFFF miss 哨兵与合法
//   slot 值域互斥；I32_MAX 经哨兵携带。**16 位域一般安全式**：预算合法形状
//   恒有 B < 2^16 ∧ flatDim = P·topk < 2^16（A/B 区段宽 ≤ 49152 词的预算墙
//   ⟹ P·topk 与 B 均 ≤ ~24.5K）⟹ uid/flat/slot 三字段全在 16 位域内、
//   编码无截断——生产形状（B=4096/8192、flatDim ≤ 8192）为其特例）→
//   res[i] = (cs16<<16)|flat **原地
//   Store 回 packed 列**——冲突自由严格式（比 WsDedupVf 的 stash 式更强的
//   特例）：组 g 的写区 [base, base+count) ≡ 本组 Gather 读区（同词集、
//   逐词读后写、同 lane 程序序）⟹ 与未读词零相交、跨组零冲突。
//   趟间 Reg::LocalMemBar<VEC_ALL, VEC_ALL>（同事 HotCompactVf partition→miss
//   同款；Reg 保序只对同寄存器读写生效、本处全异 ⟹ 必须显式）：①趟① Store
//   （resolved 列）→ 趟② Gather；②趟① Gather（owner'/unique 读）→ 趟②
//   Scatter（owner'/unique 段 staging 写）——读域 [0,u) 与写域 [0,flatDim)/
//   [0,nm) 潜在相交，趟序 = 唯一屏障。
//   趟② compaction（逐 64-lane 组）：Gather res[i] → 解码 flat/cs16 →
//   miss = (cs16 == 0xFFFF) → 排他前缀（Unsqueeze + Add carry + vflag——
//   WarpDedupVf carry 形态同款）→ rank = 记录序全局排他 miss 秩（A5 序本体）
//   → 双 Scatter：
//     · curSlots staging：Scatter owner'[flat] = miss?I32_MAX:cs16（**读后
//       原地：趟① 是 owner' 的终读者**；索引 = flat 互异 ⟹ Scatter 唯一性
//       满足；无效 lane 索引 = 预置 0 在段内——WsDedupVf 免疫式同款）；
//     · missPos staging：Scatter unique[rank] = flat（**读后原地：趟① 是
//       unique 的终读者**；miss lanes 的 rank 严格递增 ⟹ 写者索引唯一；
//       非 miss/无效 lanes 掩码关写 + 索引 ∈ [0,n) ⊆ 段内——免疫式同款）。
//   carry 链：inc = rank + vflag（inclusive）→ lane 63 reg-Gather（尾组
//   lanes ≥ count 的 vflag 已 valid 归零 ⟹ inc[63] = 组内真累计——同事 mc
//   同款）。
//   尾随 padding 清零小循环（effTopk < topk 守卫——生产形状 effTopk = topk
//   恒零迭代）：staging 的 padding 位 = stale owner' 初值 −1 ≠ 0，而 MTE 整
//   段搬运会覆盖 WsPackRow 已写 GM 的 padding 0 ⟹ A1 的 padding=0 契约必须
//   由 staging 侧写者承接（写者换位论证，A1 逐字段）。
//   帧末：mc = nm → scanUb[33]（lane 可达域空槽——与 u 32/fsAny 64/DCE 65/
//   allFresh 66 互不相交；P>1 路径的 warpTotals [0,16) 写者（WsExclusiveScan
//   调用点）随旧终结退役消失 ⟹ 全线程数档位安全；联合帧 phase1 全员直读，
//   可见性 = 壳 V_MTE3/MTE3_S 事件链传递序——u 槽同款论证）。
//   **产出面契约逐字段自证**（vs 旧 WsFinalizeJointRow；判定门①语义门锚）：
//     #1 curSlots（A1/C2/C6）：值 = miss?I32_MAX:(tokZero?0:slot) —— 逐记录
//        与旧三分支（tok==0→0 / ow≥0→ow&0xFFFF / miss→I32_MAX）逐字段同值
//        （cs16 编码域互斥 ⟹ 无损解码）；写位 = flat ∈ 记录 flat 集 = 非填充
//        位全集（MrgSort 保 flat 集）+ padding 位由尾随小循环置 0。
//     #2 missPos（A5）：值 = flat、位置 = rank = 记录序 (token,flat) 字典序
//        miss 计数 —— **序与值逐字段同旧**（旧 excl+run 与新 排他前缀+carry
//        是同一数学函数的两种实现：组内 Unsqueeze+Add ≡ warp shfl 链、跨组
//        carry ≡ warpTotals 累计；记录序不变）；[nm, n) 段 = staging 残留
//        （A5 无产出义务域，A7 stance 登记）。
//     #3 nm（A2/C4）：帧末 mc = Σ miss 记录（原始口径跨位置不去重；miss 判
//        含 tok≠0 门 ⟹ token-0 不入 nm——C2）≡ 旧 grand = Σ warpTotals；
//        经 scanUb[33] → phase1 t0 的 numMissesGm 写值逐字段同旧。
//     #4 freeSize/fsAny（A2/C1）：nm−avail 钳位 + fsAny 置位 = phase1 t0 段
//        逐字随迁（帧域 GM 标量写 = #17 合法通道）。
//     #5 u/map 面：u（scanUb[32]）不变；map[flat] 语义经 packed 列携带
//        （uid = packed>>16 ≡ 旧 map[flat]——同一去重前缀的两种载体）。
//   354 帧账：无 callee 链/无大局部数组（帧栈 = 标量循环量 ~8 槽）；19×b32
//   RegTensor + 7 MaskReg = 向量寄存器域不占栈（WsDedupVf 17+4 / 同事
//   HotCompactVf ~30+5 的账模型域内）。对齐面：Gather/Scatter 基址 = 段基
//   （recU/uniqueUb/ownerUb/ctxUb——B_OFF/UNIQUE_OFF/A_OFF/0 均词 8 对齐 =
//   32B ✓）；Store 目的 recU+base（64 词步进 = 256B ✓ 且 Store 免 32B 约束）；
//   padding Store 目的 ownerUb + p·topk+j（64 词步进 ✓）。
// ---------------------------------------------------------------------------
__simd_vf__ inline void WsFinalizeVf(
    __ubuf__ int32_t* recUb, __ubuf__ int32_t* uniqueUb, __ubuf__ int32_t* ownerUb,
    __ubuf__ int32_t* ctxUb, uint32_t n, uint32_t topkDim, uint32_t effTopk, uint32_t P,
    uint32_t flatBase) {
    using namespace AscendC;
    __ubuf__ uint32_t* recU = reinterpret_cast<__ubuf__ uint32_t*>(recUb);
    Reg::RegTensor<uint32_t> lane, zero, one, max16, i32max;
    Reg::RegTensor<uint32_t> idx, packed, flat, flatL, flatBaseT, uid, slotU, cs16, csHi, res, resVal;
    Reg::RegTensor<uint32_t> vflag, rank, inc, mc, tmp63;
    Reg::RegTensor<int32_t> tok, ow, zeroI;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg valid, tokZero, owGe0, missM, missN, chosen;
    Reg::Unsqueeze<uint32_t>(lane, full);
    Reg::Duplicate(zero, uint32_t{0});
    Reg::Duplicate(one, uint32_t{1});
    Reg::Duplicate(max16, uint32_t{0xFFFF});       // miss 哨兵（slot ≤ B ≤ 8192 < 0xFFFF 值域互斥）
    // Scatter current slots within this chunk. Miss descriptors keep their global flat IDs.
    Reg::Duplicate(flatBaseT, flatBase);
    Reg::Duplicate(i32max, uint32_t{0x7FFFFFFF});  // I32_MAX（uint32 位型 = int32 同位）
    Reg::Duplicate(zeroI, int32_t{0});
    Reg::Duplicate(mc, uint32_t{0});               // miss 前缀跨组 carry（初值 0——HotCompactVf mc 同款）
    // ---- 趟 ①：resolve（Gather packed/unique/owner' → cs16 编码 → 原地
    //      resolved 列 (cs16<<16)|flat——头注释冲突自由严格式）----
    for (uint32_t base = 0; base < n; base += 64U) {
        uint32_t remaining = n - base;
        valid = Reg::UpdateMask<uint32_t>(remaining);
        const uint32_t count = n - base < 64U ? n - base : 64U;
        Reg::Adds(idx, lane, base, full);
        Reg::Duplicate(packed, uint32_t{0});       // 无效 lane 预置 0（Gather 越界免疫）
        Reg::Gather<uint32_t, uint32_t, uint32_t>(packed, recU, idx, valid);
        Reg::And(flat, packed, max16, full);                    // flat = packed & 0xFFFF
        Reg::ShiftRights(uid, packed, int16_t{16}, full);       // uid = packed >> 16（逻辑右移）
        Reg::Duplicate(tok, int32_t{0});            // 无效 lane 预置 0（Gather 越界免疫）
        Reg::Gather<int32_t, int32_t, uint32_t>(tok, uniqueUb, uid, valid);
        Reg::Duplicate(ow, int32_t{0});             // 同上
        Reg::Gather<int32_t, int32_t, uint32_t>(ow, ownerUb, uid, valid);
        Reg::Compares<int32_t, CMPMODE::EQ>(tokZero, tok, int32_t{0}, valid);   // C2 token-0
        Reg::Compares<int32_t, CMPMODE::GE>(owGe0, ow, int32_t{0}, valid);      // C6 hit 判
        Reg::And(slotU, reinterpret_cast<Reg::RegTensor<uint32_t>&>(ow), max16, full);  // slot = ow & 0xFFFF
        Reg::Select(cs16, slotU, max16, owGe0);     // owGe0 ? slot : 0xFFFF
        Reg::Select(cs16, zero, cs16, tokZero);     // tokZero ? 0 : 上值（dst=src 同名 Select 先例）
        Reg::ShiftLefts(csHi, cs16, int16_t{16}, full);
        Reg::Add(res, csHi, flat, full);            // res = (cs16<<16)|flat（域不相交 ⟹ Add = Or）
        Reg::Store(recU + base, res, count);        // resolved 列（原地——写区 ≡ 本组读区）
    }
    // ---- 趟间全序栅栏（HotCompactVf 同款；双方向：①Store→②Gather、
    //      ①Gather（owner'/unique）→②Scatter（owner'/unique staging））----
    Reg::LocalMemBar<Reg::MemType::VEC_ALL, Reg::MemType::VEC_ALL>();
    // ---- 趟 ②：compaction（curSlots staging @owner' 段 + missPos staging
    //      @unique 段 + mc = nm carry——排他前缀 = A5 记录序秩链）----
    for (uint32_t base = 0; base < n; base += 64U) {
        uint32_t remaining = n - base;
        valid = Reg::UpdateMask<uint32_t>(remaining);
        Reg::Adds(idx, lane, base, full);
        Reg::Duplicate(res, uint32_t{0});           // 无效 lane 预置 0（Gather 越界免疫）
        Reg::Gather<uint32_t, uint32_t, uint32_t>(res, recU, idx, valid);
        Reg::And(flat, res, max16, full);                        // flat（curSlots 索引 + missPos 值）
        Reg::ShiftRights(cs16, res, int16_t{16}, full);          // cs16
        Reg::Compares<uint32_t, CMPMODE::EQ>(missM, cs16, uint32_t{0xFFFF}, full);  // miss ⟺ 哨兵
        Reg::Select(vflag, one, zero, missM);       // miss 谓词 → 计数 flags
        Reg::Select(vflag, vflag, zero, valid);     // 无效 lane 归零（尾组 carry 正确性守卫）
        Reg::Compares<uint32_t, CMPMODE::NE>(missN, vflag, uint32_t{0}, full);     // 净化掩码（全宽）
        Reg::Unsqueeze<uint32_t>(rank, missN);      // 组内排他计数
        Reg::Add(rank, rank, mc, full);             // + 前组累计 ⟹ 全局排他（A5 秩）
        // curSlots staging（全 valid lanes——非填充位全覆盖；owner' 段读后原地）
        Reg::Select(resVal, i32max, cs16, missM);   // miss ? I32_MAX : cs16（位型无损）
        Reg::Sub(flatL, flat, flatBaseT, full);     // [P=8] 块内局部 flat（curSlots staging 索引）
        Reg::Scatter<uint32_t, uint32_t>(
            reinterpret_cast<__ubuf__ uint32_t*>(ownerUb), resVal, flatL, valid);
        // missPos staging（miss lanes——rank 严格递增；unique 段读后原地）
        Reg::Scatter<uint32_t, uint32_t>(
            reinterpret_cast<__ubuf__ uint32_t*>(uniqueUb), flat, rank, missN);
        // carry 链（inclusive 尾抽——尾组 lanes ≥ count 的 vflag 已归零）
        Reg::Add(inc, rank, vflag, full);
        Reg::Duplicate(tmp63, uint32_t{63});
        Reg::Gather<uint32_t, uint32_t>(mc, inc, tmp63);
    }
    // ---- 尾随：padding 位清零（effTopk < topk 守卫；生产形状零迭代）——
    //      A1 padding=0 的 staging 侧写者（MTE 整段搬运覆盖 WsPackRow 的
    //      GM padding 写 ⟹ 写者换位）----
    if (effTopk < topkDim) {
        for (uint32_t p = 0u; p < P; ++p) {
            for (uint32_t j = effTopk; j < topkDim; j += 64U) {
                uint32_t padCnt = (topkDim - j < 64U) ? (topkDim - j) : 64U;
                Reg::Store(ownerUb + p * topkDim + j, zeroI, padCnt);
            }
        }
    }
    // nm = mc（帧末总 miss 数）→ ctx 槽 33（phase1 承接——u 槽 32 同款通道）
    Reg::Compares<uint32_t, CMPMODE::EQ>(chosen, lane, uint32_t{33}, full);
    Reg::Scatter<uint32_t, uint32_t>(
        reinterpret_cast<__ubuf__ uint32_t*>(ctxUb), mc, lane, chosen);
}

// [v3.2] FirstKSetBits —— v2.9.4 warp 域小件原样承接（inline 小件并入宿主
//   callee 帧；*W 后缀 = 混合 TU 命名空间内的本名。Popcnt32W 于 2026-11-20
//   前移到 WsScanRow 之前（扫描融合计数需要）。⚠ callee 只能调 callee）。
// FirstKSetBits(mask, k): 返回恰含 mask 最低 k 个置位（LSB-first 位序 = 位置序）。
//   k=0 零迭代 / k≥popcount 全取短路——仅 0<k<cnt 的边界词走循环（每行至多
//   一词，v2.9.4 头注释论证随迁）。
__simt_callee__ __aicore__ inline uint32_t FirstKSetBitsW(uint32_t mask, uint32_t k) {
    uint32_t surv = mask;
    for (uint32_t r = 0u; r < k; ++r) surv &= surv - 1u;
    return mask & ~surv;
}

// ---------------------------------------------------------------------------
// [v3.1→v3.2] OpClassifyMaskEmit2 —— MaskEmit 的 **发射机制/归约尾零触碰**
//   承接版（B1 核心承诺：k2 输入面 masks/counts 契约零改）。相对 v3.1 的
//   OpClassifyMaskEmit 的唯一手术 = **phase A 整段删除**（掩码的生产方式换人：
//   WsScanRow 直接产出 flagsUb（lru 序经 lruGm 顺序流），输出契约逐字段同构 C7 ⟹ E1/B2'/基座/
//   E2/counts/B3 全部逐字保留）。签名 17→9 参（GM 读面 lruGm/curSlotsGm/
//   dthGm 与 phase A 参数 effTopk/topkDim/specPositions/specOn 随段退役；
//   [v3.0] 增量计数器 (pPos,jj) 的展平重放随 phase A 消失——padding/decoy
//   不标 hit 的义务由 "flagsUb 只被扫描写" 结构性承担）。
//   occ==0 且 fsClamp==0 快路径 / E1 谓词打包 / B2' 栅栏 / 基座 / E2 ballot +
//   firstKSetBits 三路写 / counts 8 槽 / rbBase / B3 尾栅栏 —— 全部 v2.9.4
//   逐字（详解存档 = git 历史 896c8f5 父链 + docs/v29_knife2_ballot_spec.md）。
//   唯一形态适配：blockDim.x → ECHO_WS_VF_THREADS（k2 转换纪律 ⑤）。
//   [CLS-SUB 戳随旋钮退役删除]（混合 TU 零打点，文件头登记）。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void OpClassifyMaskEmit2(
    uint32_t B, uint32_t fsClamp, uint32_t occ,
    __gm__ int32_t* masksOut, __gm__ int32_t* countsOut, __gm__ int32_t* rbBaseOut,
    __ubuf__ int32_t* flagsUb, __gm__ int32_t* lruSrc, __ubuf__ int32_t* scanScratch,
    uint32_t tailFence) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t warpCount = ECHO_WS_VF_THREADS >> 5;
    uint32_t nWords = (B + 31u) / 32u;
    // ---- occ==0 且 fsClamp==0 快路径（零栅栏；掩码全零 + counts 全零 +
    //      rbBase=0 —— 消费方 kernel-2 以 counts 定界的空转语义，v2.9 逐字）----
    if (occ == 0u && fsClamp == 0u) {
        for (uint32_t i = t; i < 3u * nWords; i += ECHO_WS_VF_THREADS) {
            masksOut[i] = 0;
        }
        if (t == 0u) {
            rbBaseOut[0] = 0;
            for (uint32_t c = 0; c < 8u; ++c) countsOut[c] = 0;
        }
        return;
    }
    // ---- E1 计数 + 谓词打包（唯一读趟；flagsUb 输入 = WsScanRow 产出，lru 序 = lruSrc GM 顺序流）----
    uint32_t lane = t & 31u;
    uint32_t warp = t >> 5;
    uint32_t wpw = (nWords + warpCount - 1u) / warpCount;
    uint32_t wLo = warp * wpw;
    uint32_t wHi = (wLo >= nWords || wLo + wpw > nWords) ? nWords : (wLo + wpw);
    uint32_t myWords = (wHi > wLo) ? (wHi - wLo) : 0u;
    uint32_t candPk = 0u, hitPk = 0u, laneCand = 0u, laneHit = 0u;
    for (uint32_t wi = 0u; wi < myWords; ++wi) {
        uint32_t p = ((wLo + wi) << 5) + lane;
        bool isCand = false, isHit = false;
        if (p < occ) {                     // guard 先于读（[occ,B+1) 残值门卫，v2.9.4 逐字）
            int32_t slot = lruSrc[p];
            int32_t sv = slot < 0 ? 0 : (slot > (int32_t)B ? (int32_t)B : slot);
            int32_t v = flagsUb[sv];
            isHit = (v & 1) != 0;
            isCand = !isHit && ((v & 2) == 0);
        }
        if (wpw <= 32u) {
            candPk |= isCand ? (1u << wi) : 0u;
            hitPk |= isHit ? (1u << wi) : 0u;
        } else {
            laneCand += isCand ? 1u : 0u;
            laneHit += isHit ? 1u : 0u;
        }
    }
    // 归约尾巴（warpCand | warpHit<<16 打包；lane0 写 rbScan —— v2.9.4 逐字）
    uint32_t myCand = (wpw <= 32u) ? Popcnt32W(candPk) : laneCand;
    uint32_t myHit = (wpw <= 32u) ? Popcnt32W(hitPk) : laneHit;
    int32_t warpCand = asc_reduce_add((int32_t)myCand);
    int32_t warpHit = asc_reduce_add((int32_t)myHit);
    if (lane == 0u) scanScratch[warp] = warpCand | (warpHit << 16);
    asc_syncthreads();            // B2'：rbScan 写 → 基座读（v2.9.4 逐字）
    // ---- 基座：baseC / grand / victims / totalK / rbBase（v2.9.4 逐字）----
    uint32_t baseC = 0u;
    for (uint32_t w = 0u; w < warp; ++w) baseC += (uint32_t)scanScratch[w] & 0xFFFFu;
    int32_t grand = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) grand += scanScratch[w];
    uint32_t totalCand = (uint32_t)grand & 0xFFFFu;
    uint32_t totalH = (uint32_t)grand >> 16;
    uint32_t victims = (fsClamp < totalCand) ? fsClamp : totalCand;
    uint32_t totalK = totalCand - victims;
    uint32_t rbBase = totalK + totalH;
    // ---- E2 发射扫（ballot + firstKSetBits + 三路写；v2.9.4 逐字）----
    uint32_t C = baseC;
    for (uint32_t wi = 0u; wi < myWords; ++wi) {
        uint32_t w = wLo + wi;
        bool isCand = false, isHit = false;
        if (wpw <= 32u) {
            isCand = ((candPk >> wi) & 1u) != 0u;
            isHit = ((hitPk >> wi) & 1u) != 0u;
        } else {
            uint32_t p = (w << 5) + lane;
            if (p < occ) {
                int32_t slot = lruSrc[p];
                int32_t sv = slot < 0 ? 0 : (slot > (int32_t)B ? (int32_t)B : slot);
                int32_t v = flagsUb[sv];
                isHit = (v & 1) != 0;
                isCand = !isHit && ((v & 2) == 0);
            }
        }
        uint32_t candMask = asc_ballot(isCand ? 1 : 0);
        uint32_t hitMask = asc_ballot(isHit ? 1 : 0);
        uint32_t cnt = Popcnt32W(candMask);
        uint32_t k = (fsClamp > C) ? ((fsClamp - C < cnt) ? (fsClamp - C) : cnt) : 0u;
        uint32_t victimMask = (k >= cnt) ? candMask : FirstKSetBitsW(candMask, k);
        uint32_t survMask = candMask & ~victimMask;
        if (lane == 0u) {
            masksOut[w] = (int32_t)victimMask;
            masksOut[nWords + w] = (int32_t)survMask;
            masksOut[2u * nWords + w] = (int32_t)hitMask;
        }
        C += cnt;
    }
    // counts 8 槽 + rbBase（t0 单写；v2.9.4 逐字）
    if (t == 0u) {
        rbBaseOut[0] = (int32_t)rbBase;
        countsOut[0] = (int32_t)totalCand;
        countsOut[1] = (int32_t)totalH;
        countsOut[2] = (int32_t)victims;
        countsOut[3] = (int32_t)rbBase;
        countsOut[4] = (int32_t)totalK;
        countsOut[5] = (int32_t)fsClamp;
        countsOut[6] = 0;
        countsOut[7] = 0;
    }
    // [2026-11-19] B3 尾栅栏条件化：P=1 的 EchoWsVfFrame 是**帧内行循环**
    //   （下一行 flags 重写在同帧内，必须收口本行 E1 读）⟹ tailFence=1；
    //   P>1 每行独立帧，帧边界 + 壳 V_S 已提供全序 ⟹ tailFence=0（A/B：
    //   b8 −0.6 μs / b32 −1.3 μs）。
    if (tailFence != 0u) asc_syncthreads();   // B3 尾栅栏
}

// ---------------------------------------------------------------------------
// [2026-11-20 mask 融合] OpEmitMasksFused —— WsScanRow 已产出 cand/hit 掩码
//   （rb 段，scanUb + RB_OFF + FMASK_OFF）与每 warp 计数（scanUb[warp]，
//   打包 cand|hit<<16）。本 callee 只做前缀 + victim/surv 变换 + 三路写：
//   去掉旧 E1 的 lru/flags 重读与 E2 的 ballot；scan 在 phase0、本帧在
//   phase1，帧边界 + V_S 已提供全序，**零栅栏**。
//   形状门：仅 chunkCount==1 且 B≤8192（scan 侧 fuseMask 同判据）——P=8
//   两 chunk 的 flags 跨块累计，不能按单 chunk 的扫描态产掩码。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void OpEmitMasksFused(
    uint32_t B, uint32_t fsClamp, uint32_t occ,
    __gm__ int32_t* masksOut, __gm__ int32_t* countsOut, __gm__ int32_t* rbBaseOut,
    __ubuf__ int32_t* scanScratch, __ubuf__ int32_t* fMaskUb) {
    uint32_t t = static_cast<uint32_t>(threadIdx.x);
    uint32_t warpCount = ECHO_WS_VF_THREADS >> 5;
    uint32_t nWords = (B + 31u) / 32u;
    if (occ == 0u && fsClamp == 0u) {
        for (uint32_t i = t; i < 3u * nWords; i += ECHO_WS_VF_THREADS) {
            masksOut[i] = 0;
        }
        if (t == 0u) {
            rbBaseOut[0] = 0;
            for (uint32_t c = 0; c < 8u; ++c) countsOut[c] = 0;
        }
        return;
    }
    uint32_t lane = t & 31u;
    uint32_t warp = t >> 5;
    uint32_t wpw = (nWords + warpCount - 1u) / warpCount;
    uint32_t wLo = warp * wpw;
    uint32_t wHi = (wLo >= nWords || wLo + wpw > nWords) ? nWords : (wLo + wpw);
    // 基座（与旧版逐字；scanScratch = scan 写的每 warp 计数）
    uint32_t baseC = 0u;
    for (uint32_t w = 0u; w < warp; ++w) baseC += (uint32_t)scanScratch[w] & 0xFFFFu;
    int32_t grand = 0;
    for (uint32_t w = 0u; w < warpCount; ++w) grand += scanScratch[w];
    uint32_t totalCand = (uint32_t)grand & 0xFFFFu;
    uint32_t totalH = (uint32_t)grand >> 16;
    uint32_t victims = (fsClamp < totalCand) ? fsClamp : totalCand;
    uint32_t totalK = totalCand - victims;
    uint32_t rbBase = totalK + totalH;
    // 前缀 + victim/surv 变换（掩码已在扫描期生成；无重读、无 ballot）
    uint32_t C = baseC;
    for (uint32_t w = wLo; w < wHi; ++w) {
        uint32_t cand = (uint32_t)fMaskUb[w];
        uint32_t hit = (uint32_t)fMaskUb[nWords + w];
        uint32_t cnt = Popcnt32W(cand);
        uint32_t k = (fsClamp > C) ? ((fsClamp - C < cnt) ? (fsClamp - C) : cnt) : 0u;
        uint32_t victimMask = (k >= cnt) ? cand : FirstKSetBitsW(cand, k);
        uint32_t survMask = cand & ~victimMask;
        if (lane == 0u) {
            masksOut[w] = (int32_t)victimMask;
            masksOut[nWords + w] = (int32_t)survMask;
            masksOut[2u * nWords + w] = (int32_t)hit;
        }
        C += cnt;
    }
    if (t == 0u) {
        rbBaseOut[0] = (int32_t)rbBase;
        countsOut[0] = (int32_t)totalCand;
        countsOut[1] = (int32_t)totalH;
        countsOut[2] = (int32_t)victims;
        countsOut[3] = (int32_t)rbBase;
        countsOut[4] = (int32_t)totalK;
        countsOut[5] = (int32_t)fsClamp;
        countsOut[6] = 0;
        countsOut[7] = 0;
    }
}

// ---------------------------------------------------------------------------
// [v3.2] 前相 callee（WsFrontPhases）—— v3.1 ProcessA 前半（prologue / Step0
//   reset / StepF 正常分支 / Step0.5 spec）的帧化，**单定义两路复用**（P=1 主
//   帧与 P>1 前相帧共用——防前相逻辑双副本漂移）。冷装载分支不在本 callee
//   （需 allFresh 结果——经 scanUb[66] 回传 + 尾栅栏，调用方读后分支）。
//   [scanUb 状态槽] [64]=fsAny（帧首清零/终结趟置位——handoff 源）、
//   [66]=allFresh（t0 写 + 尾栅栏）。[0,16) warpTotals / [65] DCE 哨兵——互不
//   相交。
// ---------------------------------------------------------------------------
__simt_callee__ __aicore__ inline void WsFrontPhases(
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t maxModelLenP1,
    uint32_t freeStackSize, uint32_t numRequests, uint32_t specOn,
    __gm__ int32_t* htdGm, __gm__ int32_t* dthGm, __gm__ int32_t* lruGm,
    __gm__ int32_t* freeGm, __gm__ int32_t* availGm, __gm__ int32_t* fifoGm,
    __gm__ int32_t* splGm, __gm__ uint8_t* resetMaskGm, __gm__ uint8_t* freshGm,
    __gm__ int32_t* wsGm, __ubuf__ int32_t* scanUb) {
    // 段基（本 callee 只需 wsCumsum/pushCount 两段——镜像 Init 推进序）
    __gm__ int32_t* wsCumsumGm = wsGm;
    __gm__ int32_t* pushCountGm = wsGm + numRequests * (B + 1u);
    // prologue（spec pushCount 清零；t0 自写自读 + Step0.5 自带栅栏，v3.1 同款）
    if (specOn != 0u) OpFillZero2(rowStart, rowEnd, pushCountGm);
    // ---- Step 0: reset（anyReset 块级门 = 全员冗余扫 resetMask（uniform）；
    //      四 callee + WsSyncGrid（dcci——reset 六态 GM 写 → 扫描读）----
    bool anyReset = false;
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        anyReset = anyReset || (resetMaskGm[row] != 0);
    }
    if (anyReset) {
        OpResetRows2(rowStart, rowEnd, maxModelLenP1, resetMaskGm, htdGm);
        OpResetDthLru2(rowStart, rowEnd, B, resetMaskGm, dthGm, lruGm);
        OpResetFree2(rowStart, rowEnd, B, freeStackSize, resetMaskGm, freeGm);
        OpResetAvailFifo2(rowStart, rowEnd, B, resetMaskGm, availGm, fifoGm);
        WsSyncGrid(wsGm);
    }
    // ---- StepF freshScan（正常分支——装载分支在调用方）；t0 写 allFresh 标志 ----
    bool anyFresh = false;
    bool allFresh = true;
    for (uint32_t row = rowStart; row < rowEnd; ++row) {
        uint8_t fv = freshGm[row];
        anyFresh = anyFresh || (fv != 0u);
        allFresh = allFresh && (fv != 0u);
    }
    if (threadIdx.x == 0u) scanUb[66] = allFresh ? 1 : 0;
    if (anyFresh) OpFreshClear2(rowStart, rowEnd, freshGm);
    // ---- Step 0.5: spec 五步（specOn=0 整段零成本；序内 4 道 WsSyncGrid 的
    //      职责 = dth/htd/free 写 → 扫描/弹栈读，v3.1 RunSpecSteps 逐字帧化）----
    if (specOn != 0u) {
        OpInvalidateSpecSuffix2(rowStart, rowEnd, B, maxModelLenP1, splGm, dthGm, htdGm, wsCumsumGm);
        WsSyncGrid(wsGm);
        OpSpecCumsum2(rowStart, rowEnd, B, wsCumsumGm, pushCountGm);
        WsSyncGrid(wsGm);
        OpSpecPushFree2(rowStart, rowEnd, B, freeStackSize, wsCumsumGm, availGm, freeGm);
        WsSyncGrid(wsGm);
        OpSpecAvailAdd2(rowStart, rowEnd, availGm, pushCountGm);
        WsSyncGrid(wsGm);
    }
    asc_syncthreads();   // 尾栅栏：scanUb[66] t0 写 → 调用方全员读
}

// ===========================================================================
// [v3.2.1] 主帧（EchoWsVfFrame）：P=1 专用扫描帧（**chunk 域**——壳 dth MTE
//   预读链的帧半段）。[v3.2] 形态 = 单帧全权（前相 + 帧内行循环，壳单次发射）；
//   [v3.2.1] 重排 = ①前相外迁（EchoWsFrontFrame 壳复用——dth 的 spec/reset
//   GM 写必须在 MTE 预读**前**收口，单帧形态做不到）②dth 读源换 __ubuf__
//   staging（WsScanRowUb）③行循环改 chunk 域（rg = chunkStart + r；扫描的
//   lru 重定基 = lruGm + chunkStart·PITCH 配局部行号 r——WsScanRowUb 索引
//   契约）。帧职责 = 冷装载分支 + Step1/Step2' 行循环（直建 → 清零 → 扫描
//   → 终结 → 掩码发射）+ A 出口交接。帧行循环 uniform（chunkStart/chunkEnd/
//   firstChunk 全标量形参）；全部分支条件 uniform ⟹ 块内栅栏全员到达合法
//   （k2 同步域账同款）。
//   25 参 ≤ 同事先例 27（spec §9 P 行；v3.2 的 splGm/resetMaskGm/specPositions
//   随前相外迁退役，dthUb/chunkStart/chunkEnd/firstChunk 入列）；段基址帧内
//   派生（ws 基址 + 段推进算术 = kernel.h v3.1 Init 的镜像公式 —— **五镜像
//   同步义务的设备侧第一副本**（host 侧 = echo_lru_launch.h EchoWorkspace
//   LayoutOf / compare.py；k2 壳第四副本不动；第五副本 = perf 工具链）。
//   [fsAny 块级累计语义] scanUb[64] 清零仅首 chunk 帧（firstChunk 形参门）——
//   多 chunk 块（blocks_override 消融 / B=8192 深尾块）跨帧累计，末帧出口
//   写 handoff（= v3.2 单帧形态的逐字等价；帧间 V_S join 序保证末写胜出）。
//   [scanUb[66] 跨帧读] allFresh 由前相帧 t0 写（WsFrontPhases 尾栅栏收口）→
//   壳 V_S join → 本帧全员直读（值稳定：本帧内零写者——同事 ctx 跨相位读
//   同款先例，:1315-1481 协议）。
//   [dthUb 哑基形态] 壳恒真拷贝（无 chunkOcc 门）⟹ dthUb 恒有效；occ==0 的
//   行扫描零读、冷分支零读——哑基无消费者（登记：cold 场景的 MTE 拷贝税
//   ≈ 16-32KiB/块，量级无害）。
// ===========================================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_WS_VF_THREADS) inline void EchoWsVfFrame(
    __gm__ int32_t* htdGm, __gm__ int32_t* dthGm, __gm__ int32_t* lruGm,
    __gm__ int32_t* freeGm, __gm__ int32_t* availGm, __gm__ int32_t* fifoGm,
    __gm__ int32_t* posGm,
    __gm__ uint8_t* freshGm,
    __gm__ int32_t* curSlotsGm, __gm__ int32_t* missCountGm,
    __gm__ int32_t* missTokensGm, __gm__ int32_t* missSlotsGm,
    __gm__ int32_t* wsGm, __ubuf__ int32_t* ubBase, __ubuf__ int32_t* dthUb,
    uint32_t chunkStart, uint32_t chunkEnd, uint32_t firstChunk, uint32_t blockId,
    uint32_t B, uint32_t topkDim, uint32_t maxModelLenP1, uint32_t freeStackSize,
    uint32_t numRequests, uint32_t specOn) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t P = 1u;                     // 结构常量（壳仅在 specPositions==1 发射本帧）
    const uint32_t effTopk = (topkDim < B) ? topkDim : B;
    const uint32_t numTokens = numRequests * P;
    // ---- workspace 段推进（帧内 uniform 算术；镜像 v3.1 Init 逐字：
    //      wsCumsum/pushCount/numHits/numMisses/freeIdx/freeSize/rawSlots/
    //      wsMissRank → align32 → masks/counts → handoff 基址。本帧消费
    //      numHits/numMisses/freeSize/wsMissRank/masks/counts/handoff；
    //      其余段推进照做（偏移恒等义务，零读写——前相段由前相帧自派生）。----
    __gm__ int32_t* ws = wsGm;
    uint32_t o = 0u;
    o += numRequests * (B + 1u);                    // wsCumsum（推进照做）
    o += numRequests;                               // pushCount（同上）
    __gm__ int32_t* numHitsGm = ws + o; o += numRequests;
    __gm__ int32_t* numMissesGm = ws + o; o += numRequests;
    o += numRequests;                               // missRun0（[P=8] chunk0 nm；P=1 不写）
    o += numTokens * topkDim;                       // freeIdx（P>1 stash 段；P=1 零读写）
    __gm__ int32_t* freeSizeGm = ws + o; o += numRequests;
    o += numTokens * topkDim;                       // rawSlots（推进照做，零读写）
    __gm__ int32_t* wsMissRankGm = ws + o; o += numTokens * topkDim;
    o = (o + 7u) & ~7u;
    uint32_t maskRowElems = 3u * ((B + 31u) / 32u);
    __gm__ int32_t* masksGm = ws + o; o += numRequests * maskRowElems;
    __gm__ int32_t* countsGm = ws + o; o += numRequests * 8u;
    __gm__ int32_t* handoffGm = ws + o;             // blockNum×2 段基（本帧只用本块词）
    // ---- UB 工作集切片（单一源宏，帧内指针算术——k2 ECHO_V2_UB_HIT_OFF 同款；
    //      P=1：map 不存储（uid = j 恒等），unique 单独占用 A 区对齐段）----
    __ubuf__ int32_t* scanUb = ubBase;                                  // [0,128)
    __ubuf__ int32_t* rbUb = ubBase + ECHO_WS_RB_OFF;                   // E1 计数槽
    __ubuf__ int32_t* uniqueUb = ubBase + ECHO_WS_UNIQUE_OFF(topkDim, P);
    __ubuf__ int32_t* ownerUb = ubBase + ECHO_WS_OWNER_OFF(topkDim, P);
    // [P=8 fix] P=1（C=1）沿用旧 flags 偏移（B 区 owner 之后）；多 chunk 的
    //   P=8 才用 merge 世之后的新偏移（chunk1 归并不会覆盖累积 flags）。
    __ubuf__ int32_t* flagsUb = ubBase + ECHO_WS_B_OFF(topkDim, P) + ECHO_WS_ALIGN8(P * topkDim);
    // [2026-11-18] lruUb 段退役——mask emit 直读 lruGm 行段（顺序流）。
    if (t == 0u && firstChunk != 0u) scanUb[64] = 0;   // fsAny 清零（仅首 chunk 帧——块级累计；各行 t0 置 1——[C1] 淘汰极性）
    asc_syncthreads();

    // ---- StepF P=1 冷装载分支（v3.0 环二 D 门控保留：allFresh && !spec；
    //      [v3.2.1] P==1 项 = 本帧结构常量（壳仅在 P==1 发射）。装载行循环
    //      （chunk 域）+ masks/counts 零化 + handoff 冷极性 + return（跳过
    //      Step1/2'）。P>1 cold 走正常管线（前相帧侧，v3.1 论证随迁）。----
    if (scanUb[66] != 0 && specOn == 0u) {
        for (uint32_t row = chunkStart; row < chunkEnd; ++row) {
            FreshLoadRow(row, B, topkDim, effTopk, maxModelLenP1, freeStackSize,
                         availGm, fifoGm, freshGm, freeGm, posGm, curSlotsGm,
                         missCountGm, missTokensGm, missSlotsGm, htdGm, dthGm, lruGm);
        }
        OpColdScratchZero2(chunkStart, chunkEnd, maskRowElems, masksGm, countsGm);
        if (t == 0u) {
            handoffGm[blockId * 2u + 1u] = 1;   // coldSkip（kernel-2 壳冷门控）
            handoffGm[blockId * 2u + 0u] = 0;   // needFree（fs=0 不变量）
        }
        return;
    }

    // ---- Step 1 + Step 2'（k1-ws 主体，P=1 直建形态）：行循环 = 直建 → 清零
    //      → 扫描（[v3.2.1] dth 读源 = MTE staging）→ 终结 → 掩码发射。avail =
    //      行级一致量（全员广播读；本 kernel 内唯一写者 = 前相帧的 spec/reset
    //      路径——WsSyncGrid dcci 收口 + 帧间 V_S join ⟹ 读值安全；k2 尾写
    //      在 kernel 边界外）。----
    __gm__ int32_t* lruSrc = lruGm + chunkStart * ECHO_LRU_ROW_PITCH(B);   // 扫描的 lru 重定基（配局部行号 r——WsScanRowUb 索引契约；正偏移）
    const uint32_t chunkRows = chunkEnd - chunkStart;
    for (uint32_t r = 0u; r < chunkRows; ++r) {
        uint32_t row = chunkStart + r;
        int32_t avail = availGm[row];
        uint32_t occ = (avail >= (int32_t)B) ? 0u : ((uint32_t)B - (uint32_t)avail);
#ifndef ECHO_WS_ABLATE_PACK
        // [v3.2.1 消融诊断轮4] ECHO_WS_ABLATE=pack 旁路输入搬运面（P=1 直建/
        //   P>1 打包——读 pos/topk GM + clamp + 写工作集 UB 的全家；计算面
        //   穷举后的最后未测嫌疑之一）。
        WsBuildDirectRow(row, topkDim, effTopk, maxModelLenP1, posGm, uniqueUb, ownerUb, flagsUb, scanUb);
#endif
        WsClearFlags(B, flagsUb);
        asc_syncthreads();                   // B-w1：直建/清零写 → 扫描读
#ifndef ECHO_WS_ABLATE_SCAN
        // [v3.2.1 消融诊断] ECHO_WS_ABLATE_SCAN（P=1 路径）旁路驻留扫描本体
        //   （含其内部计算；B-w1/B-w2a 栅栏保留——消融差 = 纯扫描成本）。
        //   ⚠ flags 不写 ⟹ MaskEmit 读垃圾 golden 必挂（预期，perf-only）。
        WsScanRowUb(r, B, occ, effTopk, maxModelLenP1, lruSrc, dthUb,
                    uniqueUb, ownerUb, flagsUb, scanUb);
#endif
        asc_syncthreads();                   // B-w2a：扫描写（owner/flags）→ 终结读
#ifndef ECHO_WS_ABLATE_FINALIZE
        // [v3.2.1 消融诊断轮3] ECHO_WS_ABLATE=finalize 旁路终结链（curSlots/
        //   missPos/numMisses/freeSize 写 + 其块扫描）——消融差 = finalize
        //   本体（计算面穷举的最后两块之一）。nm 取 avail 派生保下游跑通。
        int32_t nm = WsFinalizeFlatRow(row, topkDim, effTopk, B, avail, curSlotsGm, wsMissRankGm,
                                       numMissesGm, freeSizeGm, ownerUb, uniqueUb, scanUb);
#else
        int32_t nm = 0;
#endif
        // fsClamp 帧内 uniform 派生（nm = 终结 callee 返回值，帧级寄存器——
        //   免 numMissesGm 的帧内跨线程 GM 读 + dcci；v3.1 的 ClassifyMask
        //   EmitAllRows 读 freeSizeGm + 前置 SyncGrid 形态随 phase A 退役）。
        int32_t fs = nm - avail;
        if (fs < 0) fs = 0;
        uint32_t fsClamp = (fs <= 0) ? 0u : ((fs > (int32_t)topkDim) ? topkDim : (uint32_t)fs);
#ifndef ECHO_WS_ABLATE_MASK
        // [v3.2.1 消融诊断轮2] ECHO_WS_ABLATE=mask 旁路掩码发射（E1/E2/ballot/
        //   rb 归约全链）——消融差 = MaskEmit 本体（occ 相关面的头号嫌疑）。
        OpClassifyMaskEmit2(B, fsClamp, occ,
                            masksGm + row * maskRowElems, countsGm + row * 8u,
                            numHitsGm + row, flagsUb,
                            lruGm + row * ECHO_LRU_ROW_PITCH(B), rbUb, 1u);
#endif
    }

    // ---- A 出口交接（needFree/coldSkip 落本块 handoff 词；正常路径 coldSkip=0）----
    if (t == 0u) {
        handoffGm[blockId * 2u + 0u] = (scanUb[64] != 0) ? 1 : 0;
        handoffGm[blockId * 2u + 1u] = 0;
    }
}

// ===========================================================================
// [v3.2] P>1 打包帧（EchoWsPackFrame）：壳相位链第一段（单行——壳按行发射，
//      事件对协议见壳体）。帧体 = WsPackRow 单行调用（记录写 A 区 run）。
//      [合帧刀 2026-11-16] 稳态发射者只剩**首行**（rowStart 一次——后续行的
//      打包 = 前一联合帧的帧尾相位，见 EchoWsJointFrame 尾段）；保留独立帧
//      形态 = 354 回退刀的落点（帧尾打包拆回本帧 = 本刀前形态）。
// ===========================================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_WS_VF_THREADS) inline void EchoWsPackFrame(
    __gm__ int32_t* posGm, __gm__ int32_t* curSlotsGm, __ubuf__ int32_t* ubBase,
    uint32_t row, uint32_t topkDim, uint32_t effTopk, uint32_t P,
    uint32_t flatBase, uint32_t posRowStride, uint32_t maxModelLenP1) {
#ifndef ECHO_WS_ABLATE_PACK
    // [v3.2.1 消融诊断轮4] pack 家族（帧内调用点——独立 PackFrame 与联合帧
    //   帧尾打包共用 WsPackRow，#ifndef 包本函数体即覆盖两处）。
    WsPackRow(row, topkDim, effTopk, P, flatBase, posRowStride, maxModelLenP1,
              posGm, curSlotsGm, ubBase + ECHO_WS_A_OFF);
#else
    (void)posGm; (void)curSlotsGm; (void)ubBase; (void)row; (void)topkDim;
    (void)effTopk; (void)P; (void)flatBase; (void)posRowStride; (void)maxModelLenP1;
#endif
}

// ===========================================================================
// [v3.2] P>1 联合主帧（EchoWsJointFrame）—— [v3.2.1-finalize-SIMD] 起 =
//      **phase 拆相单定义双发射**（checks 结构审计的 `void EchoWsJointFrame(`
//      前缀冻结 ⟹ 拆相不拆名；phase = 标量形参，分支 uniform 无发散）：
//      · phase 0（终结帧前置相）= u 承接（scanUb[32] 直读）→ owner'/flags
//        初始化（A 区/B 区覆写——[finalize-SIMD] owner' 段位 = A 区前半）→
//        [B-w1 栅栏] → 驻留扫描；
//      · phase 1（终结帧后置相）= nm 承接（scanUb[33] 直读——可见性 = 壳
//        V_MTE3/MTE3_S 事件链传递序，u 槽同款论证）→ t0 GM 标量写
//        （numMisses/freeSize/fsAny——旧 WsFinalizeJointRow t0 段逐字随迁；
//        #17：帧域 = GM 标量写合法通道，不得迁壳）→ fsClamp 派生 → 掩码
//        发射 → handoff t0 → 帧尾打包。
//      两相之间（壳链）= V_S⑤b + WsFinalizeVf（SIMD 帧）+ V_MTE3④b + 双中转
//      DataCopyPad + MTE3_S⑤c（读/写权交接全在事件链上，见壳体）。
//      形参 15→16（+phase；其余零改——posGm/rowEnd/curSlotsGm = phase1 帧尾
//      打包面，lruGm/dthGm = phase0 扫描面）。
// [合帧刀 2026-11-16] 帧尾打包相位（row+1 < rowEnd 时）：下一行的
//      (−tokSafe, flatId) 记录直产 A 区 run + padding 清趟（原独立
//      EchoWsPackFrame 的逐字职责——WsPackRow 零改动复用）。
//      [finalize-SIMD 栅栏账净减 3/行]：①旧头栅栏（fsAny 清后）退役——
//      slot 64 的帧内唯一写者/读者 = t0（程序序自洽），u/nm 槽 = 跨帧读
//      （事件链序，帧内零写者——值稳定）；②旧 B-w2a（扫描写 → 终结读）
//      退役——终结已是独立 SIMD 帧，帧边界 + V_S⑤b 是更强的全序（帧完成
//      ⟹ 全部 UB 写落地）；③旧帧尾栅栏（A 区世2 终读者读毕 → pack 覆写）
//      退役——A 区世2（owner'/unique/staging）终读者 = WsFinalizeVf + 双
//      MTE 中转（MTE3_S⑤c 壳侧收口后 phase1 才发射 ⟹ 传递序闭合）。保留
//      栅栏 = B-w1（初始化写 → 扫描读/原子——phase0 帧内依赖）+ 掩码内部
//      B2'/B3（逐字）。末行（row+1 == rowEnd）无尾打包（帧收口交给壳侧
//      V_S⑥——内核退出安全 + 与原链末行 V_S 逐字同位）。
// [v3.2.1-dedup-SIMD] 原「记录区死」栅栏随 dedup 外迁退役：B 区记录的末
//      读者 = SIMD 帧（WsDedupVf——V_S⑤' 收口）⟹ phase0 的 owner'/flags
//      覆写无帧内先序读者。
// ===========================================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_WS_VF_THREADS) inline void EchoWsJointFrame(
    __gm__ int32_t* lruGm, __gm__ int32_t* dthGm, __gm__ int32_t* availGm,
    __gm__ int32_t* curSlotsGm, __gm__ int32_t* posGm, __gm__ int32_t* wsGm,
    __ubuf__ int32_t* ubBase,
    uint32_t row, uint32_t rowEnd, uint32_t blockId, uint32_t B, uint32_t topkDim,
    uint32_t maxModelLenP1, uint32_t numRequests, uint32_t specPositions,
    uint32_t phase,
    // [2026-11-18 P=8 2×4 分块] Pl = specPositions（块内位置数）；Pg = 全局 P
    //   （行距/workspace numTokens 域）；chunk/chunkCount；clearFlags（flags
    //   跨块累计，仅 chunk 0 清）；nextRow/nextChunk/hasNext（帧尾打包）；
    //   missRun0Gm（chunk 0 的 nm 落点，k2 两 run 切分）。
    uint32_t Pg, uint32_t chunk, uint32_t chunkCount, uint32_t clearFlags,
    uint32_t nextRow, uint32_t nextChunk, uint32_t hasNext,
    __gm__ int32_t* missRun0Gm) {
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t P = specPositions;   // 块内位置数 Pl
    const uint32_t effTopk = (topkDim < B) ? topkDim : B;
    const uint32_t numTokens = numRequests * Pg;   // 张量域 = requests × 全局 P
    // workspace 段推进（镜像 Init；phase1 消费 numMisses/freeSize/masks/
    // counts/numHits/handoff——freeIdx/rawSlots/wsMissRank 三段 [finalize-
    // SIMD] 起仅推进不落地指针：freeIdx = stash 退役死段（k2 compress 边界
    // 覆写域）、wsMissRank = 写者迁壳 MTE（A7）、rawSlots = 原死段；推进
    // 公式 = 五镜像同步义务面）
    __gm__ int32_t* ws = wsGm;
    uint32_t o = 0u;
    o += numRequests * (B + 1u);                   // wsCumsum（推进照做）
    o += numRequests;                              // pushCount
    __gm__ int32_t* numHitsGm = ws + o; o += numRequests;
    __gm__ int32_t* numMissesGm = ws + o; o += numRequests;
    o += numRequests;                              // missRun0（[P=8] chunk0 nm；形参直传，此处仅推进）
    o += numTokens * topkDim;                      // freeIdx（[finalize-SIMD] k1 写者退役）
    __gm__ int32_t* freeSizeGm = ws + o; o += numRequests;
    o += numTokens * topkDim;                      // rawSlots（推进照做）
    o += numTokens * topkDim;                      // wsMissRank（[finalize-SIMD] 写者迁壳 MTE）
    o = (o + 7u) & ~7u;
    uint32_t maskRowElems = 3u * ((B + 31u) / 32u);
    __gm__ int32_t* masksGm = ws + o; o += numRequests * maskRowElems;
    __gm__ int32_t* countsGm = ws + o; o += numRequests * 8u;
    __gm__ int32_t* handoffGm = ws + o;
    // UB 切片（同主帧宏；[finalize-SIMD] mapUb 切片随 map 退役删除）
    __ubuf__ int32_t* scanUb = ubBase;
    __ubuf__ int32_t* rbUb = ubBase + ECHO_WS_RB_OFF;
    __ubuf__ int32_t* uniqueUb = ubBase + ECHO_WS_UNIQUE_OFF(topkDim, P);
    __ubuf__ int32_t* ownerUb = ubBase + ECHO_WS_OWNER_OFF(topkDim, P);
    // [P=8 fix] chunkCount>1（P=8）才把 flags 放到 merge 世之后；P≤4（C=1）
    //   沿用旧偏移（owner/packed 之后，与 v3.2.1 布局逐字同址）——chunk1 的
    //   MrgSort 不会发生，旧位置安全且保留 P=4 性能局部性。
    __ubuf__ int32_t* flagsUb = ubBase + ((chunkCount > 1u)
        ? ECHO_WS_FLAGS_OFF(topkDim, B, P)
        : (ECHO_WS_B_OFF(topkDim, P) + ECHO_WS_ALIGN8(P * topkDim)));
    // [2026-11-18] lruUb 段退役——mask emit 直读 lruGm 行段（顺序流）。
    if (phase == 0u) {
        // ---- [v3.2.1-dedup-SIMD] u 承接：u = WsDedupVf Scatter 写 scanUb[32]
        //      （V_S⑤' 事件链传递序可见；帧内零写者 ⟹ 值稳定）----
#ifndef ECHO_WS_ABLATE_DEDUP
        // [v3.2.1 消融诊断轮3→dedup-SIMD 迁移] ECHO_WS_ABLATE=dedup 的旁路面 =
        //   壳侧 [WsDedupVf 发射 + V_S⑤']（洋葱差拆口径不变）；帧内侧 u 取 0
        //   保下游（扫描域空——perf-only）。
        uint32_t u = (uint32_t)scanUb[32];
#else
        uint32_t u = 0u;
#endif
        // ---- owner'/flags 初始化 → 扫描（B-w1 = 本相唯一显式栅栏）----
        int32_t avail = availGm[row];   // 行级一致量（写者 = k2 尾，kernel 边界外）
        uint32_t occ = (avail >= (int32_t)B) ? 0u : ((uint32_t)B - (uint32_t)avail);
        WsJointInitRow(topkDim, B, P, ownerUb, flagsUb, clearFlags);
        asc_syncthreads();                   // B-w1：初始化写 → 扫描读/原子
#ifndef ECHO_WS_ABLATE_SCAN
        // [v3.2.1 消融诊断] ECHO_WS_ABLATE_SCAN（P>1 路径）旁路驻留扫描——同 P=1 侧注释
        WsScanRow(row, B, occ, u, maxModelLenP1, lruGm, dthGm,
                  uniqueUb, ownerUb, flagsUb, scanUb);
#endif
        // （旧 B-w2a「扫描写 → 终结读」栅栏随终结外迁退役——帧边界 + V_S⑤b
        //   是更强全序，见帧头栅栏账）
    } else {
        // ---- nm 承接（WsFinalizeVf 写 scanUb[33]——V_MTE3/MTE3_S 事件链
        //      传递序可见；帧内零写者 ⟹ 值稳定）----
#ifndef ECHO_WS_ABLATE_FINALIZE
        // [v3.2.1 消融诊断轮3→finalize-SIMD 迁移] ECHO_WS_ABLATE=finalize 的
        //   旁路面 = 壳侧 [WsFinalizeVf 发射 + V_MTE3 + 双中转 + MTE3_S]（洋葱
        //   差拆口径不变）；帧内侧 nm 取 0 保下游（fsClamp=0——perf-only）。
        int32_t nm = (int32_t)scanUb[33];
#else
        int32_t nm = 0;
#endif
        // ---- [2026-11-18 P=8] nm 跨块累计 ----
        //   chunk 0: 把本块 nm 存 scanUb[34]（UB 跨帧传递，同 u 槽模式）+
        //            missRun0Gm[row]（k2 两 run 切分）；跳过 mask/counts/GM 写。
        //   末块:    totalNm = nm0 + nm1（C==1 时恒 = nm，行为逐字不变）。
        //   mask emit / counts / numMisses / freeSize / handoff 只在末块一次。
        const uint32_t isLast = (chunk + 1u == chunkCount) ? 1u : 0u;
        int32_t totalNm = nm;
        if (chunkCount > 1u) {
            if (isLast == 0u) {
                if (t == 0u) { scanUb[34] = nm; missRun0Gm[row] = nm; }
            } else {
                totalNm = (int32_t)scanUb[34] + nm;
            }
        }
        // ---- t0 GM 标量写（旧 WsFinalizeJointRow t0 段逐字随迁；#17 合法域）
        //      + fsClamp（全线程 uniform——掩码发射消费）----
        int32_t avail = availGm[row];
        uint32_t occ = (avail >= (int32_t)B) ? 0u : ((uint32_t)B - (uint32_t)avail);
        int32_t fs = totalNm - avail;
        if (fs < 0) fs = 0;
        // [2026-11-18 S2] fsClamp 上限 = 全局 flatDim（Pg·topk）；P≤4 时
        //   raw miss ≤ topk，数值与旧 clamp 恒等。
        const int32_t fsLimit = (int32_t)(Pg * topkDim);
        uint32_t fsClamp = (fs <= 0) ? 0u : ((fs > fsLimit) ? (uint32_t)fsLimit : (uint32_t)fs);
        if (isLast != 0u) {
            if (t == 0u) scanUb[64] = 0;   // fsAny 清（末块唯一写者/读者 = t0）
#ifndef ECHO_WS_ABLATE_MASK
            // [v3.2.1 消融诊断轮2] ECHO_WS_ABLATE=mask（P>1 路径）——同 P=1 侧注释
            if (chunkCount == 1u && B <= 8192u) {
                // [2026-11-20 mask 融合] 扫描期已产 cand/hit 掩码 + 每 warp 计数
                OpEmitMasksFused(B, fsClamp, occ,
                                 masksGm + row * maskRowElems, countsGm + row * 8u,
                                 numHitsGm + row, scanUb,
                                 scanUb + ECHO_WS_RB_OFF + ECHO_WS_FMASK_OFF);
            } else {
                OpClassifyMaskEmit2(B, fsClamp, occ,
                                    masksGm + row * maskRowElems, countsGm + row * 8u,
                                    numHitsGm + row, flagsUb,
                                    lruGm + row * ECHO_LRU_ROW_PITCH(B), rbUb, 0u);
            }
#endif
            if (t == 0u) {
                numMissesGm[row] = totalNm;   // A2（原始口径 nm——A5/C4 同源）
                freeSizeGm[row] = fs;         // A2（[P4] 折叠照旧）
                if (fs != 0) scanUb[64] = 1;  // [C1] fsAny（帧尾 handoff 源）
                handoffGm[blockId * 2u + 0u] = (scanUb[64] != 0) ? 1 : 0;
                handoffGm[blockId * 2u + 1u] = 0;
            }
        }
        // ---- [合帧刀] 帧尾打包（下一位置块/下一行）。hasNext uniform ⟹
        //      无发散。（旧前置栅栏随 A 区世2 终读者外迁退役——MTE3_S⑤c
        //      壳侧收口，见帧头栅栏账）----
#ifndef ECHO_WS_ABLATE_PACK
        // [v3.2.1 消融诊断轮4] 帧尾打包直调点（EchoWsPackFrame 体外的第二处）
        if (hasNext != 0u) {
            const uint32_t firstLane = nextChunk * P;
            const uint32_t lanes = Pg - firstLane < P ? Pg - firstLane : P;
            // A single sorted run is ready for dedup directly in the merge destination.
            const uint32_t dst = lanes == 1u ? ECHO_WS_B_OFF(topkDim, P) : ECHO_WS_A_OFF;
            WsPackRow(nextRow, topkDim, effTopk, lanes,
                      firstLane * topkDim, Pg * topkDim, maxModelLenP1,
                      posGm, curSlotsGm, ubBase + dst);
        }
#endif
    }
}

// ===========================================================================
// [v3.2] P>1 前相帧（EchoWsFrontFrame）：壳相位链第一段（一次发射，全行段）——
//   reset/fresh 正常分支/spec（WsFrontPhases 单 callee 复用）。P>1 的 cold 行
//   走正常管线（occ=0 扫描 + k2 miss 链 = reference 统一政策，v3.1 论证随迁）
//   ⟹ 无装载分支；allFresh 标志写后无人读（WsFrontPhases 尾栅栏无害保留）。
// ===========================================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_WS_VF_THREADS) inline void EchoWsFrontFrame(
    __gm__ int32_t* htdGm, __gm__ int32_t* dthGm, __gm__ int32_t* lruGm,
    __gm__ int32_t* freeGm, __gm__ int32_t* availGm, __gm__ int32_t* fifoGm,
    __gm__ int32_t* splGm, __gm__ uint8_t* resetMaskGm, __gm__ uint8_t* freshGm,
    __gm__ int32_t* wsGm, __ubuf__ int32_t* ubBase,
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t maxModelLenP1,
    uint32_t freeStackSize, uint32_t numRequests, uint32_t specOn) {
#ifndef ECHO_WS_ABLATE_FRONT
    // [v3.2.1 消融诊断轮2] ECHO_WS_ABLATE=front 旁路前相（reset/fresh/spec
    //   全链 + 其 SyncGrid dcci 栅栏）——消融差 = 前相全成本。⚠ 状态面破坏
    //   （reset 不清/fresh 不落）⟹ 后续行读残态，perf-only 轮（每 invocation
    //   prepare 独立 restore 自洽，场景间数据可读）。
    WsFrontPhases(rowStart, rowEnd, B, maxModelLenP1, freeStackSize, numRequests, specOn,
                  htdGm, dthGm, lruGm, freeGm, availGm, fifoGm, splGm, resetMaskGm,
                  freshGm, wsGm, ubBase);
#else
    (void)htdGm; (void)dthGm; (void)lruGm; (void)freeGm; (void)availGm; (void)fifoGm;
    (void)splGm; (void)resetMaskGm; (void)freshGm; (void)wsGm; (void)ubBase;
    (void)rowStart; (void)rowEnd; (void)B; (void)maxModelLenP1; (void)freeStackSize;
    (void)numRequests; (void)specOn;
#endif
}

// [v3.2] S/V 事件对（同事 :1199-1210 生产实证形态照抄——P>1 相位链的壳↔
//   向量边界同步；#18 纪律：V_S = 向量工作完成 → 壳可读/续发；S_V = 壳向量
//   op 完成 → 帧可读）。
__aicore__ inline void WsVectorToScalar(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::V_S>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(id);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::V_S>(id);
}
__aicore__ inline void WsScalarToVector(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::S_V>();
    AscendC::SetFlag<AscendC::HardEvent::S_V>(id);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::S_V>(id);
}
// [v3.2.1-dedup-SIMD→finalize-SIMD] MTE 中转事件对（#18 矩阵规范形态：AIV
//   合法核内同步组合表——"源 PIPE_V → 目的 PIPE_MTE3" = V_MTE3；"源
//   PIPE_MTE3 → 目的 PIPE_S" = MTE3_S；静态 Tensor 编程样例
//   static_tensor_programming.md 的 "V compute → SetFlag/WaitFlag<V_MTE3> →
//   DataCopy" 与 atomic_operations 样例的 MTE3_S 同款四步结构，仅事件族
//   换装——[finalize-SIMD] 消费者 = WsFinalizeVf 的 staging 双中转（V_MTE3 的
//   S 侧 wait 兼作 SIMD 帧 join：帧读毕写毕 → 中转读 + phase1 覆写，见壳体
//   硬边界④b 注释；[dedup-SIMD] 的 stash 单中转面已随 A6 退役）。
__aicore__ inline void WsVectorToMte3(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(id);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(id);
}
__aicore__ inline void WsMte3ToScalar(AscendC::TPipe& pipe) {
    auto id = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(id);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(id);
}

}  // namespace ascend_kernel

// ---------------------------------------------------------------------------
// [v3.2] decode 两连发第一发：k1-ws 壳（混合形态入口）。全 GM_ADDR 形参
//   （坑⑤：launch↔kernel 零转换直传）；tiling GM 直读（k2 壳同款）；行分区
//   rowsPerCore 连续分段 + rowEnd clamp 到 R（k2 壳同式）；TPipe/TBuf 工作集
//   （InitBuffer 尺寸 = ECHO_WS_ELEMS 单一源宏 —— 与 launch 侧 dynUB 恒等）。
//   P=1：前相帧 + dth chunk 链（[v3.2.1]，见上）。P∈{2,4}：壳行循环相位链
//   （[合帧刀] 首行打包帧 → V_S → 循环{ MrgSort → V_S+S_V → 联合帧+帧尾打包
//   → V_S }；每行稳态 1 帧 3 事件；事件对 = 同事 :1315-1481 边界纪律 + 帧头
//   [#18] 段载荷论证）。壳零 GM 标量写（#17）；MrgSort = TBuf 视图的向量 op
//   （键 −token ⟹ 降序输出 = token 升序；lens = effTopk×P 均匀 tiling 派生 ⟹
//   零数据依赖；单轮全量归并无 hasEnd 形态面——spec §2.9-4 的 chunk 化备选
//   不触发）。
//   [合帧刀判定门（预注册，2026-11-16）]：①语义门 = golden 三形状
//   （mtp=0/1/3 × --sorted-topk）逐字段零退化（合帧 = 纯执行形态重组，A/B
//   的 missPos/curSlots/masks/counts/handoff 接口与输出契约逐字段不动）；
//   ②性能门 = mtp=3 warm_75 k1-ws ≤60 μs = 判进（黄金线 = 旧 gather 56.5
//   之下则联合路线性能成立）；60-73 = 复盘（帧/事件之外的分项解剖——
//   MrgSort 本体/扫描/前相 spec 段，本刀不触面）；>73 = 判负回退（回退刀 =
//   帧尾打包拆回独立 EchoWsPackFrame = 本刀前形态，354 首选刀同款零新
//   风险面）。
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void echo_lru_kernel(
    GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR free, GM_ADDR avail, GM_ADDR fifo,
    GM_ADDR pos, GM_ADDR spl, GM_ADDR resetMask, GM_ADDR fresh, GM_ADDR curSlots,
    GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    using namespace ascend_kernel;
    const uint32_t blockId = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
    const __gm__ EchoLruTiling* tilingGm =
        reinterpret_cast<const __gm__ EchoLruTiling*>(tiling);
    const uint32_t R = tilingGm->numRequests;
    const uint32_t B = tilingGm->topkBufferB;
    const uint32_t topkDim = tilingGm->topkDim;
    const uint32_t maxModelLenP1 = tilingGm->maxModelLenP1;
    const uint32_t freeStackSize = tilingGm->freeStackSize;
    const uint32_t rowsPerCore = tilingGm->rowsPerCore;
    const uint32_t tailRows = tilingGm->tailRows;
    const uint32_t specPositions = tilingGm->specPositions;
    // [2026-11-18 P=8] workset 尺寸/切片 = **块内 Pl = min(P,4)**（2×4 分块；
    //   P=8 时 dynUB 与 P=4 同账）；P≤4 时 Pws == specPositions 逐字节不变。
    const uint32_t Pws = (specPositions > 4u) ? 4u : specPositions;
    const uint32_t specOn = tilingGm->specEnabled;
    // 行分区（k2 壳同式：连续分段 + rowEnd clamp 到 R）
    const uint32_t rowStart = blockId * rowsPerCore;
    uint32_t rowEnd = rowStart + ((blockId == blockNum - 1u) ? tailRows : rowsPerCore);
    if (rowEnd > R) rowEnd = R;
    if (rowStart >= rowEnd) return;   // 空块早退（壳层标量分支，未进帧/向量段）
    const uint32_t effTopk = (topkDim < B) ? topkDim : B;

    __gm__ int32_t* htdGm = reinterpret_cast<__gm__ int32_t*>(htd);
    __gm__ int32_t* dthGm = reinterpret_cast<__gm__ int32_t*>(dth);
    __gm__ int32_t* lruGm = reinterpret_cast<__gm__ int32_t*>(lru);
    __gm__ int32_t* freeGm = reinterpret_cast<__gm__ int32_t*>(free);
    __gm__ int32_t* availGm = reinterpret_cast<__gm__ int32_t*>(avail);
    __gm__ int32_t* fifoGm = reinterpret_cast<__gm__ int32_t*>(fifo);
    __gm__ int32_t* posGm = reinterpret_cast<__gm__ int32_t*>(pos);
    __gm__ int32_t* splGm = reinterpret_cast<__gm__ int32_t*>(spl);
    __gm__ uint8_t* resetMaskGm = reinterpret_cast<__gm__ uint8_t*>(resetMask);
    __gm__ uint8_t* freshGm = reinterpret_cast<__gm__ uint8_t*>(fresh);
    __gm__ int32_t* curSlotsGm = reinterpret_cast<__gm__ int32_t*>(curSlots);
    __gm__ int32_t* missCountGm = reinterpret_cast<__gm__ int32_t*>(missCount);
    __gm__ int32_t* missTokensGm = reinterpret_cast<__gm__ int32_t*>(missTokens);
    __gm__ int32_t* missSlotsGm = reinterpret_cast<__gm__ int32_t*>(missSlots);
    __gm__ int32_t* wsGm = reinterpret_cast<__gm__ int32_t*>(workspace);

#ifdef ECHO_WS_ABLATE_NOOP
    // [v3.2.1 消融诊断轮5·终极判别] ECHO_WS_ABLATE=noop：prologue 地板直读——
    //   TPipe/帧/事件/全部执行内容短路（七消融 + t256 + 合帧全零后的唯一
    //   剩余解域 = 框架机制；noop 读数 = prologue/tiling 读/行分区/GM cast 的
    //   固定成本，73 − noop = 执行结构总份额）。⚠ golden 全挂（零输出），
    //   perf-only。后续若需再二分 TPipe 机制，变体 = 本 return 挪到 InitBuffer 后。
    (void)htdGm; (void)dthGm; (void)lruGm; (void)freeGm; (void)availGm; (void)fifoGm;
    (void)posGm; (void)splGm; (void)resetMaskGm; (void)freshGm; (void)curSlotsGm;
    (void)missCountGm; (void)missTokensGm; (void)missSlotsGm; (void)wsGm;
    return;
#endif

    // ---- TPipe/TBuf 工作集（预算 = ECHO_WS_ELEMS 单一源宏）----
#ifdef ECHO_WS_PHASE
    // [2026-11-19] 槽 8 = TPipe/InitBuffer 之前；槽 0 = InitBuffer 之后。
    //   差值 = TPipe 构造 + 164.8 KiB UB 工作集分配（k1 的最大单项）。
    uint32_t wsPhaseOff = R * (B + 1u) + 5u * R + 3u * (R * specPositions) * topkDim;
    wsPhaseOff = (wsPhaseOff + 7u) & ~7u;
    wsPhaseOff += R * (3u * ((B + 31u) / 32u)) + R * 8u + blockNum * 2u;
    __gm__ int32_t* phaseGm = wsGm + wsPhaseOff + blockId * 16u;
    WsPhaseStamp(phaseGm, 8u);
#endif
    // [v3.2.1] P=1：工作集 = wsBuf（基座 = 旧 ECHO_WS_ELEMS 口径）+ dthQ
    //   （dth MTE staging 段，独立 TQue 分配）双分配——总量恒 ≤ ECHO_WS_ELEMS
    //   （launch dynUB 经 echo_ws_elems 单一源自动吸收，三域零漂移）。P≠1：
    //   DTH_WORDS≡0 ⟹ InitBuffer 数值与 v3.2 逐字节恒等（**P>1 相位链零
    //   触碰的段账面**——并行 agent 边界纪律）。
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wsBuf;
    if (specPositions == 1u) {
        AscendC::TQue<AscendC::TPosition::VECIN, 1> dthQ;   // dth MTE staging（chunk 间复用；作用域覆盖 chunk 链全程）
        pipe.InitBuffer(dthQ, 1,
                        ECHO_WS_DTH_WORDS(topkDim, B, Pws) * sizeof(int32_t));
        pipe.InitBuffer(wsBuf, ECHO_WS_WS_ELEMS(topkDim, B, Pws) * sizeof(int32_t));
        AscendC::LocalTensor<int32_t> wsT = wsBuf.Get<int32_t>();
        __ubuf__ int32_t* ubBase =
            reinterpret_cast<__ubuf__ int32_t*>(wsT.GetPhyAddr());
        // ---- P=1 相位链（[v3.2.1] 单发射 → 前相帧 + chunk 链重排；事件协议
        //      = 同事 :1315-1481 / P>1 链同款，#18 纪律）：前相帧（reset/
        //      StepF/Step0.5——EchoWsFrontFrame 单定义复用）→ V_S（dth 的
        //      spec/reset GM 写已由 WsFrontPhases 内 WsSyncGrid dcci 收口 +
        //      帧完成 join——MTE 预读的前置序）→ dth chunk MTE 预读 → 扫描帧
        //      （帧内行循环）→ V_S → 下一 chunk。----
        asc_vf_call<EchoWsFrontFrame>(
            dim3(ECHO_WS_VF_THREADS),
            htdGm, dthGm, lruGm, freeGm, availGm, fifoGm, splGm,
            resetMaskGm, freshGm, wsGm, ubBase,
            rowStart, rowEnd, B, maxModelLenP1, freeStackSize, R, specOn);
        WsVectorToScalar(pipe);
        // ---- dth chunk MTE 预读 + 扫描帧（chunk = ECHO_WS_DTH_CAP 行窗；
        //      块行数 ≤ cap ⟹ 单 chunk = 单扫描帧——B 机 rows=32/blocks=16
        //      的 2 行块与 A 机 1 行块均单 chunk；blocks_override 消融或
        //      B=8192 深尾块走多 chunk）。dth 行距 = B+1 ⟹ chunk 行窗在 GM
        //      连续 ⟹ 单 DataCopyPad 整窗（k2 壳 CopyIn 的 lru 整窗同族）。----
        AscendC::GlobalTensor<int32_t> dthGmT;
        dthGmT.SetGlobalBuffer(dthGm);
        const uint32_t dthCap = ECHO_WS_DTH_CAP(topkDim, B, Pws);
        for (uint32_t cs = rowStart; cs < rowEnd; cs += dthCap) {
            uint32_t ce = cs + dthCap;
            if (ce > rowEnd) ce = rowEnd;
            const uint32_t cw = (ce - cs) * (B + 1u);
            AscendC::LocalTensor<int32_t> dthT = dthQ.AllocTensor<int32_t>();
            // [坑④] GM 侧 = GlobalTensor operator[] 切片（DataCopyPad 唯一
            //   合法形态）。GM 端非对齐起点（cs·(B+1) 的奇行距乘积）=
            //   DataCopyPad 文档支持域（api-datacopy.md「非对齐或不确定对齐
            //   → DataCopyPad」；k0 轮 D 整段直读同款先例）。UB 端 = 队列
            //   tensor 基址恒 32B 对齐。blockLen 非 32B 尾 = isPad=false 的
            //   框架 dummy 填充（k2 padW 同款）——落 staging 尾垫区（扫描读
            //   域 [0, cw) 外，零读者）。
            AscendC::DataCopyExtParams cpD{1, static_cast<uint32_t>(cw * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> padD{false, 0, 0, 0};
            AscendC::DataCopyPad(dthT, dthGmT[cs * (B + 1u)], cpD, padD);
            dthQ.EnQue(dthT);
            dthT = dthQ.DeQue<int32_t>();   // MTE2→V 完成事件（TQue enQueEvt ≡ HardEvent::MTE2_V——
                                            //   kernel_tpipe.h GetQueEvt(GM,UB)；k0 DeQue 同款。后续
                                            //   VF 帧读 staging 的前提（官方 floor_mod 样例的
                                            //   asc_sync_wait(PIPE_MTE2, PIPE_V) 等价事件）。
            __ubuf__ int32_t* dthUb =
                reinterpret_cast<__ubuf__ int32_t*>(dthT.GetPhyAddr());
            asc_vf_call<EchoWsVfFrame>(
                dim3(ECHO_WS_VF_THREADS),
                htdGm, dthGm, lruGm, freeGm, availGm, fifoGm, posGm,
                freshGm, curSlotsGm, missCountGm, missTokensGm, missSlotsGm,
                wsGm, ubBase, dthUb,
                cs, ce, (cs == rowStart) ? 1u : 0u, blockId, B, topkDim,
                maxModelLenP1, freeStackSize, R, specOn);
            WsVectorToScalar(pipe);   // 扫描帧读毕 join → 下一 chunk 覆写 staging 安全（TQue num=1 复用）
            dthQ.FreeTensor(dthT);
        }
        return;
    }
    pipe.InitBuffer(wsBuf, ECHO_WS_ELEMS(topkDim, B, Pws) * sizeof(int32_t));
    AscendC::LocalTensor<int32_t> wsT = wsBuf.Get<int32_t>();
    const uint64_t ubAddr = wsT.GetPhyAddr();
    __ubuf__ int32_t* ubBase = reinterpret_cast<__ubuf__ int32_t*>(ubAddr);
#ifdef ECHO_WS_PHASE
    // [2026-11-19 k1 相位归因] 槽序：8 TPipe 前 / 0 InitBuffer 后 / 1 前相后 /
    //   2 打包后 / 3 MrgSort 后 / 4 去重后 / 5 初始化+扫描(phase0)后 /
    //   6 终结+双中转后 / 7 phase1 后。单行单 chunk（b=rows）时即完整相位链。
    WsPhaseStamp(phaseGm, 0u);
#endif
    // ---- P∈{2,4}：前相帧（reset/fresh/spec，一次）→ 壳行循环相位链
    //      （[合帧刀 2026-11-16]：每行 2 帧 4 事件 → 1 帧 3 事件；
    //      [v3.2.1-dedup-SIMD]：+WsDedupVf 帧与 stash 中转 = 2 帧 5 事件；
    //      [v3.2.1-finalize-SIMD]：+WsFinalizeVf 帧 + 联合帧 phase 拆相双发射
    //      + curSlots/wsMissRank 双 MTE 中转 − stash 中转 = 4 帧发射 7 事件；
    //      事件对边界纪律 = 同事 :1315-1481 的壳↔向量交叉点 + 帧头 [#18] 段
    //      的逐事件载荷论证）----
    asc_vf_call<EchoWsFrontFrame>(
        dim3(ECHO_WS_VF_THREADS),
        htdGm, dthGm, lruGm, freeGm, availGm, fifoGm, splGm,
        resetMaskGm, freshGm, wsGm, ubBase,
        rowStart, rowEnd, B, maxModelLenP1, freeStackSize, R, specOn);
    WsVectorToScalar(pipe);   // 前相帧 join（保留：壳虽不读前相结果【spec §2.6
                              //   规则字面免事件】，但前相帧与首行打包帧免事件
                              //   直连 = "单 V_S join 两帧" 的 join-all 语义面
                              //   ——本仓无叠发先例（k0 免事件先例 = 零共享内存
                              //   的并发形态，非 join-all 形态）⟹ 保守保留，
                              //   登记 A/B 候选微观优化）
#ifdef ECHO_WS_PHASE
    WsPhaseStamp(phaseGm, 1u);
#endif
    {
        AscendC::LocalTensor<float> sortF = wsBuf.Get<float>();   // f32 视图（键词；元素偏移 = 词偏移）
        AscendC::LocalTensor<int32_t> wsT32 = wsBuf.Get<int32_t>();   // i32 视图（[finalize-SIMD] 终结双中转的 UB 源切片）
        // [2026-11-18 P=8 2×4 分块] Pg = 全局位置数（行距/tokens 域）；
        //   P = Pl = 每块位置数（P=2→2，P=4/8→4）；C = 块数（P≤4→1）。
        //   P≤4 时 C=1 ⟹ 结构与 v3.2.1 逐字同构（仅多几个 uniform 参数）。
        const uint32_t Pg = specPositions;
        const uint32_t P = (Pg > 4u) ? 4u : Pg;
        const uint32_t C = (Pg + P - 1u) / P;
        const uint32_t aOff = ECHO_WS_A_OFF;                       // run 基（与 WsPackRow 同式——两处同改）
        // [v3.2.1-finalize-SIMD] 终结族资产：SIMD 帧指针切片（recUb/uniqueUb/
        //   ownerUb = 联合帧同款宏公式——三处同改义务）+ n/chunkW/flatDim
        //   （tiling 派生）+ 双中转的 GM 目的与窗参数。workset 切片 = 块内 Pl
        //   （与 dynUB 的 echo_ws_elems(topk,B,Pl) 单一源）。
        const uint32_t chunkW = P * topkDim;            // 每块 flat 宽
        const uint32_t flatDim = Pg * topkDim;          // 全行 flat 宽（curSlots/missPos 行距）
        const uint32_t numTokens = R * Pg;              // tokens 域宽（联合帧 numRequests*Pg 同式）
        __ubuf__ int32_t* recUb = ubBase + ECHO_WS_B_OFF(topkDim, P);
        __ubuf__ int32_t* uniqueUb = ubBase + ECHO_WS_UNIQUE_OFF(topkDim, P);
        __ubuf__ int32_t* ownerUb = ubBase + ECHO_WS_OWNER_OFF(topkDim, P);
        // [P=8] missRun0 段（R 词，chunk0 nm）插在 numMisses 后；wsMissRank
        //   段基 = 原式 + 1R（仅 missRun0；freeSize 仍在原相对位——五镜像同步）。
        //   推进序：wsCumsum + pushCount(+0R) + numHits(+1R) + numMisses(+2R)
        //   + missRun0(+3R) + freeIdx + freeSize + rawSlots → wsMissRank
        //   (+5R + 2·numTokens·topk)。
        __gm__ int32_t* missRun0Gm = wsGm + (R * (B + 1u) + 3u * R);
        __gm__ int32_t* wsMissRankGm = wsGm + (R * (B + 1u) + 5u * R + 2u * numTokens * topkDim);
        AscendC::GlobalTensor<int32_t> curSlotsGmT;
        curSlotsGmT.SetGlobalBuffer(curSlotsGm);
        AscendC::GlobalTensor<int32_t> missRankGmT;
        missRankGmT.SetGlobalBuffer(wsMissRankGm);
        // 双中转窗：curSlots 块段 = chunkW 词；missPos 块段 = n 词（固定长，
        //   [nm_c, n) 落 staging 残留 = A5 无产出义务域）。[坑④] GM 侧 =
        //   operator[] 切片、UB 侧 = TBuf 视图切片——DataCopyPad 双端合法形态。
        // 相位 1（仅首块独立发射——后续块的打包 = 前一联合帧的帧尾相位）：
        //   打包（记录 → A 区 run；padding 清趟顺带）
        asc_vf_call<EchoWsPackFrame>(
            dim3(ECHO_WS_VF_THREADS), posGm, curSlotsGm, ubBase,
            rowStart, topkDim, effTopk, P, 0u, Pg * topkDim, maxModelLenP1);
        WsVectorToScalar(pipe);   // 硬边界①：打包写 A 区 run → 壳 MrgSort 读
                                  //   （SIMT 帧 → 壳向量 op；#12 坑② async 无 join）
#ifdef ECHO_WS_PHASE
        WsPhaseStamp(phaseGm, 2u);
#endif
        for (uint32_t row = rowStart; row < rowEnd; ++row) {
            for (uint32_t chunk = 0u; chunk < C; ++chunk) {
                const uint32_t cbase = chunk * chunkW;
                const uint32_t remaining = Pg - chunk * P;
                const uint32_t lanes = remaining < P ? remaining : P;
                const uint32_t n = lanes * effTopk;
                AscendC::DataCopyExtParams cpCur{1, lanes * topkDim * 4u, 0, 0, 0};
                AscendC::DataCopyExtParams cpMiss{1, n * 4u, 0, 0, 0};
                const uint32_t isLastChunk = (chunk + 1u == C) ? 1u : 0u;
                const uint32_t hasNext = (isLastChunk != 0u) ? ((row + 1u < rowEnd) ? 1u : 0u) : 1u;
                const uint32_t nextRow = (isLastChunk != 0u) ? (row + 1u) : row;
                const uint32_t nextChunk = (isLastChunk != 0u) ? 0u : (chunk + 1u);
                // 相位 2：壳 MrgSort 单发（4 路；lens = effTopk 均匀；dst = B 区；
                //   键 −token ⟹ 降序 = token 升序；单轮全量 ⟹ used 不消费）。
                AscendC::MrgSortSrcList<float> lists{
                    sortF[aOff], sortF[aOff + 2u * topkDim],
                    sortF[aOff + ((P > 2u) ? 4u * topkDim : 0u)],
                    sortF[aOff + ((P > 3u) ? 6u * topkDim : 0u)]};
                const uint16_t lens[4] = {static_cast<uint16_t>(effTopk),
                                          static_cast<uint16_t>(effTopk),
                                          static_cast<uint16_t>((lanes > 2u) ? effTopk : 0u),
                                          static_cast<uint16_t>((lanes > 3u) ? effTopk : 0u)};
                uint32_t used[4] = {0u, 0u, 0u, 0u};
#ifndef ECHO_WS_ABLATE_BUILD
                // [v3.2.1 消融诊断 2026-11-16] ECHO_WS_ABLATE_BUILD=ON 旁路 MrgSort
                //   本体（perf-only；golden 必挂）。结论仅本二进制内有效。
                if (lanes > 1u) {
                    AscendC::MrgSort<float, false>(sortF[ECHO_WS_B_OFF(topkDim, P)], lists, lens, used,
                                                   (1u << lanes) - 1u, 1);
                }
#endif
                WsVectorToScalar(pipe);   // 硬边界②：MrgSort 写 B 区记录完成 join
                WsScalarToVector(pipe);   // 硬边界③：S 域发布 → 帧读 B 区记录
#ifdef ECHO_WS_PHASE
                WsPhaseStamp(phaseGm, 3u);
#endif
#ifndef ECHO_WS_ABLATE_DEDUP
                // 相位 3'：去重 SIMD 帧（B 区记录 → unique/packed/u）
                asc_vf_call<WsDedupVf>(recUb, uniqueUb, ubBase, n);
                WsVectorToScalar(pipe);   // 硬边界⑤'：dedup 写 → phase0 读
#ifdef ECHO_WS_PHASE
                WsPhaseStamp(phaseGm, 4u);
#endif
#endif
                // 相位 4a：联合主帧 phase 0（owner'/flags 初始化 → 扫描）。
                //   flags 只在 chunk 0 清（跨块累计给末块 mask emit）。
                asc_vf_call<EchoWsJointFrame>(
                    dim3(ECHO_WS_VF_THREADS),
                    lruGm, dthGm, availGm, curSlotsGm, posGm, wsGm, ubBase,
                    row, rowEnd, blockId, B, topkDim, maxModelLenP1, R, P, 0u,
                    Pg, chunk, C, (chunk == 0u) ? 1u : 0u,
                    nextRow, nextChunk, hasNext, missRun0Gm);
                WsVectorToScalar(pipe);   // 硬边界⑤b：phase0 join → 终结 SIMD 帧读
#ifdef ECHO_WS_PHASE
                WsPhaseStamp(phaseGm, 5u);
#endif
#ifndef ECHO_WS_ABLATE_FINALIZE
                // 相位 4b：终结 SIMD 帧（packed/unique/owner' → curSlots/missPos
                //   staging + nm）。cbase 是该块在输出行中的起点。
                asc_vf_call<WsFinalizeVf>(recUb, uniqueUb, ownerUb, ubBase, n, topkDim,
                                          effTopk, lanes, cbase);
                // 硬边界④b：V → MTE3
                WsVectorToMte3(pipe);
                // 相位 4b'：双中转（块窗口 cbase 落 GM 行段）
                AscendC::DataCopyPad(curSlotsGmT[row * flatDim + cbase], wsT32[ECHO_WS_A_OFF], cpCur);
                AscendC::DataCopyPad(missRankGmT[row * flatDim + cbase],
                                     wsT32[ECHO_WS_UNIQUE_OFF(topkDim, P)], cpMiss);
                // 硬边界⑤c：MTE3 → S（phase1 帧尾打包覆写 A 区 = clobber staging）
                WsMte3ToScalar(pipe);
#endif
#ifdef ECHO_WS_PHASE
                WsPhaseStamp(phaseGm, 6u);
#endif
                // 相位 4c：联合主帧 phase 1（nm 累计 + 末块 mask emit/t0 GM 写 +
                //   handoff + **帧尾打包下一块/下一行**）
                asc_vf_call<EchoWsJointFrame>(
                    dim3(ECHO_WS_VF_THREADS),
                    lruGm, dthGm, availGm, curSlotsGm, posGm, wsGm, ubBase,
                    row, rowEnd, blockId, B, topkDim, maxModelLenP1, R, P, 1u,
                    Pg, chunk, C, 0u,
                    nextRow, nextChunk, hasNext, missRun0Gm);
                WsVectorToScalar(pipe);   // 硬边界⑥=下一块①：帧尾打包写 A 区 run →
                                          //   下一块 MrgSort 读（末块无尾打包 = 收口 join）
#ifdef ECHO_WS_PHASE
                WsPhaseStamp(phaseGm, 7u);
#endif
            }
        }
    }
}

// ---------------------------------------------------------------------------
// [v2.6-P1→v3.2] init 算子（混合形态随迁）：壳 + 单帧（reset 四 callee + fresh
//   置位循环 = v3.1 入口体帧化；tiling 复用 EchoLruTiling 的 reset 六字段）。
//   init golden（compare.py prepare_npu 的 -777 污染 → init → 逐位比对）覆盖
//   转换正确性。dynUB = ECHO_WS_INIT_UB_BYTES（形式性小 TBuf——帧无 UB 消费，
//   TPipe 形态与 k0/k2 壳一致以规避未验证的"无 TPipe 帧发射"形态）。
// ---------------------------------------------------------------------------
namespace ascend_kernel {
constexpr uint32_t ECHO_WS_INIT_UB_BYTES = 512u;   // 形式性 TBuf（128 词）

__simt_vf__ __aicore__ LAUNCH_BOUND(ECHO_WS_VF_THREADS) inline void EchoInitVfFrame(
    __gm__ int32_t* htdGm, __gm__ int32_t* dthGm, __gm__ int32_t* lruGm,
    __gm__ int32_t* freeGm, __gm__ int32_t* availGm, __gm__ int32_t* fifoGm,
    __gm__ uint8_t* freshGm, __gm__ uint8_t* initMaskGm,
    uint32_t rowStart, uint32_t rowEnd, uint32_t B, uint32_t maxModelLenP1,
    uint32_t freeStackSize) {
    // 四个 reset callee 原样复用（initMask 当 resetMask —— 同一行级门控语义；
    //   v3.1 入口头注释论证随迁）。
    OpResetRows2(rowStart, rowEnd, maxModelLenP1, initMaskGm, htdGm);
    OpResetDthLru2(rowStart, rowEnd, B, initMaskGm, dthGm, lruGm);
    OpResetFree2(rowStart, rowEnd, B, freeStackSize, initMaskGm, freeGm);
    OpResetAvailFifo2(rowStart, rowEnd, B, initMaskGm, availGm, fifoGm);
    // fresh 置位（行级门控 mask=1；线程 strided —— v3.1 入口体帧化）
    for (uint32_t row = rowStart + threadIdx.x; row < rowEnd;
         row += ECHO_WS_VF_THREADS) {
        if (initMaskGm[row] != 0u) freshGm[row] = 1;
    }
}
}  // namespace ascend_kernel

extern "C" __global__ __aicore__ void echo_lru_init_kernel(
    GM_ADDR htd, GM_ADDR dth, GM_ADDR lru, GM_ADDR free, GM_ADDR avail, GM_ADDR fifo,
    GM_ADDR fresh, GM_ADDR initMask, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    using namespace ascend_kernel;
    const uint32_t blockId = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
    const __gm__ EchoLruTiling* tilingGm =
        reinterpret_cast<const __gm__ EchoLruTiling*>(tiling);
    const uint32_t R = tilingGm->numRequests;
    const uint32_t B = tilingGm->topkBufferB;
    const uint32_t maxModelLenP1 = tilingGm->maxModelLenP1;
    const uint32_t freeStackSize = tilingGm->freeStackSize;
    const uint32_t rowsPerCore = tilingGm->rowsPerCore;
    const uint32_t tailRows = tilingGm->tailRows;
    const uint32_t rowStart = blockId * rowsPerCore;
    uint32_t rowEnd = rowStart + ((blockId == blockNum - 1u) ? tailRows : rowsPerCore);
    if (rowEnd > R) rowEnd = R;
    if (rowStart >= rowEnd) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stubBuf;
    pipe.InitBuffer(stubBuf, ECHO_WS_INIT_UB_BYTES);
    __ubuf__ int32_t* stubUb =
        reinterpret_cast<__ubuf__ int32_t*>(stubBuf.Get<int32_t>().GetPhyAddr());
    asc_vf_call<EchoInitVfFrame>(
        dim3(ECHO_WS_VF_THREADS),
        reinterpret_cast<__gm__ int32_t*>(htd), reinterpret_cast<__gm__ int32_t*>(dth),
        reinterpret_cast<__gm__ int32_t*>(lru), reinterpret_cast<__gm__ int32_t*>(free),
        reinterpret_cast<__gm__ int32_t*>(avail), reinterpret_cast<__gm__ int32_t*>(fifo),
        reinterpret_cast<__gm__ uint8_t*>(fresh), reinterpret_cast<__gm__ uint8_t*>(initMask),
        rowStart, rowEnd, B, maxModelLenP1, freeStackSize);
}
