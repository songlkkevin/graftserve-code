# Qwen3-8B 全参数微调差分调查

在 sgpu03 运行的 CPU 实验。只评估无损压缩和块负载，不修改在线算子。固定参考为 Qwen/Qwen3-8B，另用 Qwen/Qwen3-8B-Base 核对实际浮点数距离。后者不参与压缩率。

## 复核已发布的表

主仓库 `results/q8_survey/` 保存原始计数、检查点版本和汇总。复制到新的工作目录后，可以仅用 Python 标准库重建交叉检查与图，无需权重、编译器或网络。用 Python 3.9.6 复算时文件逐字节一致。Python 3.12 复算的 `summary.csv` 和 `groups.csv` 各有一个熵值在小数点后第九位相差 1，其余值一致。

```bash
# 在主仓库根目录执行，输出写到临时副本
q=graftserve-code/experiments/q8_survey
tmp=$(mktemp -d)
cp -R results/q8_survey "$tmp/out"
python3 -B "$q/report.py" --path "$tmp/out"
python3 -B "$q/blocks.py" --path "$tmp/out"
python3 -B "$q/layers.py" "$tmp/out"
diff -rq results/q8_survey "$tmp/out"
```

## 从头复现

使用 Linux、Bash、flock、支持 C++17 和 OpenMP 的 g++、Python 3.10+、NumPy 和 requests。新工作区另需约 164 GB 权重空间，下载器还会预留 50 GiB。目录 `$Q8_EXISTING` 中须已有 `qwen3/` 与 `qwen3-base/`，分片 SHA-256 分别见 `models.json` 的 base 和 `pretrained.json`。不读取 pickle，不执行模型仓库代码。可选历史控制用 `qwen3-guard/`。

```bash
# 在 sgpu03 上的主仓库根目录执行，第二个参数是尚不存在的目录
export Q8_EXISTING="$HOME/mfs/zipllm-gksm-20261203/weights"
q=graftserve-code/experiments/q8_survey
job=$(mktemp -d)/survey
bash "$q/stage.sh" results/q8_survey "$job"
cd "$job"
bash replay.sh
```

`stage.sh` 只整理源码、清单、编译和做合成测试。`replay.sh` 用冻结版本下载十个模型并依次跑各路，产出 `out/`。原实验让各路并行等待同一个 `ready/<ID>.json`，下载器验证权重后才原子发布标志。重跑时请用新目录，避免混用不同版本的缓存。表的行顺序取决于模型号、层号和投影，不依赖文件到达次序。

## 抽样与核验

- `list8.py` 枚举 Hugging Face 的 `base_model:finetune:Qwen/Qwen3-8B`，`sample.py` 在读取权重前筛选并按发布者抽样。`frame.csv` 冻结合格样本、revision 和两个排序名次。重新查询 Hub 会得到变化的候选集合。
- 种子为 `20261225`。将发布者小写后按 `SHA256(种子/owner/发布者)` 升序排，组内按 `SHA256(种子/repo/完整仓库名)` 升序排，取前十个发布者各自排第一的仓库。不按权重分布调整抽样。去掉先前的 Guard、Agent、Dolci 和 Shisa，排除标注的 LoRA、合并或量化产物。
- `snap.py` 读取静态配置、模型卡和分片清单。`manifest.py` 核对两个排序名次，保存卡片哈希和 trainer_state 的训练步数等字段。两者在含 `frame.csv` 和基座清单 `official.json` 的工作目录使用。训练方式以发布者标注为准，参数是否逐个参加反传不能从终态权重证明。
- `fetch8.py`、`survey_io.py` 验证分片哈希及 399 个 BF16 张量的名字、类型、形状和偏移。每模型 8,190,735,360 个元素。`evaluate.py` 统计全部张量改变数和哈希。`checks.csv` 的线性层指纹对按名字排序的 252 个张量的二进制 SHA-256 摘要顺序拼接后再取 SHA-256。
- 计费只含 36 层中 Q/K/V、O、Gate/Up、Down，每层 4 个组合矩阵，合计 6,945,767,424 个值。bpw 取 8 × 总字节 / 总元素，不含共享参考、词嵌入、LM head、归一化或激活。所有层从 0 计数。

## 方法和表的对应关系

|表或列|含义|
|---|---|
|`methods.csv`、`summary.csv`、`layers.csv`、`groups.csv`|依次按方法、模型、层、投影类型汇总。层与模型通过数按严格小于 6.5 统计。模型中位数是十个单模型 bpw 的中位数。|
|`ulp_*.csv`|[有序距离与后缀编码](ulp.md)。`abs_p*` 使用单调 BF16 序号之差的绝对值。T2 编码对有序差做 16 位模减和 ZigZag。熵先逐矩阵计算，再按元素加权。|
|`prefix_*.csv`|与 T2 完全相同的主码位宽选择、基座指数分档、后缀、对齐、表和逐位回读，输入换成原始 BF16 位模减加 ZigZag 或直接 XOR。|
|`blocks.csv`、`block_hist.csv`|同一格式下每 512 个权重的主码、4 B 块偏移和补齐后的后缀合计。矩阵头、表、末尾偏移和保护区另列为 `matrix_overhead`，已计入总 bpw。416 B 对应 6.5 bpw。超过该值不触发回退。|
|`xor_*.csv`|XOR 置位数、位宽与每一位的翻转数。直接 XOR、全局频率重排、16 个基座指数档重排三种 C4 用 16×16 块逐字节计费，逆表每张 272 项 × 2 B。三种 XOR+C4 只核算大小。|
|`pair_*.csv`|原始 16 位模差原版 C4 和双字节流 rANS，另测相邻 BF16 拼为 32 位后的成对差。`fixed` 按矩阵依次尝试 Fixed8、Wide9 与 U8S，包含封装和补齐。`u8s` 是独立 U8S 的内部字节。`*_failed_fraction` 按 512 权重块计，`fallback_weight_fraction` 按回退矩阵的元素数计。|
|`layout.csv`|T2 双流 rANS、BitX 双流 rANS、原版连续 256 值 C4、现有 C4Plane 和分级主码、Split 成对差。`t2_c4_flat` 与 `raw_c4_flat` 同为连续块，`t2_c4` 与 XOR+C4 同为 16×16 块。两种 T2 C4 的字节差来自补齐与扩展计数。|
|`exponents.csv`、`joint.csv`、`diagnostics.csv`|基座指数字段与跨差分指标的精确计数、模型合计、条件比例。small 表示基座绝对值小于 2⁻¹⁰。块分位数按 256 权重块一起统计，含空块。|
|`reference.csv`|以变号优先，其余按绝对 ULP 分箱。记录实际浮点权重之差、平方差、距离两个参考更近的元素个数。两者等距时均不计入。|
|`audit.csv`、`checks.csv`|张量和模型粒度的检查。无损回读成功才保存编码结果，控制模型不进入十份样本。|

`report.py` 检查每种算法的投影集合、长度及零值和变号数，逐矩阵交叉核对独立实现的 C4 计费、扩展、例外、慢块、C4Plane 长度，并比较分箱与独立浮点测量结果。`layers.py` 复核各模型均值并生成 SVG。
