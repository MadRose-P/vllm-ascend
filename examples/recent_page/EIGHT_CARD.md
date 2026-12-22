# GLM-5.2 近期页 + MegaMoE 八卡测试交接

使用 `feat/recent-page-native-load`，基线是 vLLM-Ascend `f59904840caded5e0c13560df17b74079b62f6f2`，Core 是 vLLM `v0.35.0`。本分支已包含 [独立 Plan](README.md)。如已有自己的预取实现，只取 Plan 分支，不用切换整套框架。

对照的两组都开 `enable_fused_mc2=2`。原生组使用 HiSparse 原有 Indexer 和驻留规划，近期页组使用保序 Indexer、T、128 行近期页和 Echo，差异止于发布 swap 清单。两组的历史 Load、预取、事件等待、gather 和 draft 缓存由同一份原生框架负责。

## 准备源码

以下命令从空工作目录开始，要求 A5 环境有兼容的 CANN、torch-npu、Triton Ascend、cann_ops_transformer 和 MemFabric。构建依赖参考 [Dockerfile.a5](../../Dockerfile.a5)。Core 必须应用[配套补丁](../../patches/vllm/v0.35.0-hot-admission.patch)，并确认运行时导入的是已修补的源码。补丁用于在准入时预留 Hot 页，并标识重新入场的请求。

```bash
git clone -b feat/recent-page-native-load https://github.com/MadRose-P/vllm-ascend.git
git -C vllm-ascend submodule update --init --recursive
git clone --depth 1 -b v0.35.0 https://github.com/vllm-project/vllm.git
git -C vllm apply --check ../vllm-ascend/patches/vllm/v0.35.0-hot-admission.patch
git -C vllm apply ../vllm-ascend/patches/vllm/v0.35.0-hot-admission.patch
VLLM_TARGET_DEVICE=empty python3 -m pip install -e ./vllm
SOC_VERSION=ascend950dt_9582 python3 -m pip install -e ./vllm-ascend
bash vllm-ascend/csrc/recent_page_echo/build.sh
```

下列步骤在同一环境中构建 BF16 dispatcher 和 FP8 有序 QLI。这里只用 kv-decode 的算子构建脚本；不要应用其中旧版框架补丁。已经有同版本构建时，可直接使用下面的安装目录。使用非默认 BF16 目录时给启动脚本传入已有的 `BF_ORDERED_BUILD` 环境设置。

```bash
git clone https://gitcode.com/pengshihao/kv-decode.git
git -C kv-decode checkout --detach b5e8c5cf464e8b50bf9d51499c414ab9a803d8e1
bash kv-decode/experiments/bf16-ordered-indexer/build.sh
bash kv-decode/experiments/bf16-ordered-indexer/build_dispatch.sh
git clone --depth 1 -b wzj_qli_v2_order https://gitcode.com/sparse/ops-transformer.git kv-union-test/sources/qli-ordered
git -C kv-union-test/sources/qli-ordered checkout --detach e1f34b63d0c4d2c5b85a2abb6967bb4ca38c09d9
gzip -dc vllm-ascend/patches/ops-transformer/ordered-qli.patch.gz | git -C kv-union-test/sources/qli-ordered apply -
dest="$PWD/kv-union-test/build/qli-ordered"
mkdir -p "$dest"
(
    set -e
    cd kv-union-test/sources/qli-ordered
    bash build.sh --pkg --soc=ascend950 --ops=quant_lightning_indexer_v2_ordered,quant_lightning_indexer_v2_metadata --vendor_name=gptv2ordered -j4
    bash build_out/cann-ops-transformer-gptv2ordered_linux-aarch64.run --quiet --install-path="$dest"
    cd torch_extension
    TORCH_EXTENSION_OPS=quant_lightning_indexer_v2_ordered TORCH_EXTENSION_VENDOR=gptv2ordered python3 setup.py bdist_wheel
    python3 -m pip install --no-deps --target "$dest/python" dist/cann_ops_transformer_gptv2ordered-*.whl
)
```

## 启动与回传

使用 GLM-5.2 W4A4C8 MXFP4 全量权重。参考 [serve_8.sh](serve_8.sh) 为单机 DP8、EP8、TP1、V2、FP8 KV、FP8 Indexer、FULL_DECODE_ONLY、同机 prefill/decode。脚本参数依次为组别、模型路径、MTP、每卡请求上限、每 rank 的 Host 池 GiB。它不指定物理卡。先按所在服务器规则获取八卡；在 A5-11 上按 `/data/npu-pool/RULES.md` 的八卡时段和租期使用 `npu-run`。

以下是每卡最多 2 条、MTP3、每 rank 20 GiB Host 池的起始示例。每个命令单独在新进程、干净环境和有效租约内运行，停掉前一组后再启动下一组。若是 P/D 分离部署，请保留现场连接器拓扑，两个 D 端分别采用脚本中的原生和近期页配置。

```bash
cd vllm-ascend
bash examples/recent_page/serve_8.sh native /path/to/GLM-5.2 3 2 20
bash examples/recent_page/serve_8.sh recent /path/to/GLM-5.2 3 2 20
```

1. 先用一条请求验证加载、图回放和输出。查时间线确认实际运行 MegaMoe、HiSparse gather；近期页组还要确认执行 Echo 且有非空历史 miss。两组使用相同权重、同一批输入 token ID、同一缓存预算和贪心采样。
2. 固定输入为 125000 token。按实际容量测试每卡 batch 1–16、MTP0–3，记录每 rank 实际请求数和全局并发。每卡上限并不等于实际并发。MTP0/1 用每请求 4096 个历史槽，MTP2/3 用 8192 个。FP8 主 KV 单请求按 79 层 × 125000 × 656 B 约为 6.03 GiB，另留页对齐、输出和其他池的余量。扩大并发前按启动日志核对 Host、HBM 和实际可容纳 token 数，避免用抢占后的结果比较。
3. 分别复跑原生和近期页，保存每条请求的输出 ID、首个分叉位置及重复间差异，再做同轮对照。正确性通过后，分开报告首步和暖步、每步每组历史 miss、Load 前规划、gather、TPOT、TPS 和抢占次数；计时轮关闭 profiler，至少三轮。回传两仓提交、环境、启动命令、逐 rank 日志和原始结果。

## 已知边界

已测为单卡 Plan 和两卡 11 层模型。125K、MTP0–3 下，同一份真实 QLI 输出的新旧近期页实现逐项比较通过。独立进程的 MTP3 测试曾出现原生组同输入重复生成也分叉，尚未确认全量模型等价或加速。此前 CANN 9.2.1 测试环境的共享专家 SwigluGroupQuant 接口不匹配，测试 worker 对两组均禁用了该共享激活融合，路由专家仍使用 MegaMoE；这里的启动脚本使用目标镜像原生实现。八卡结果待验证。
