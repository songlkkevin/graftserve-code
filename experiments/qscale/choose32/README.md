# Qwen3-32B 全参微调样本

只读 Hugging Face 元数据和固定版本的模型卡、配置、权重索引与训练状态。脚本不下载权重，也不执行模型仓库的代码。

## 复核固定样本

在装有 Python 3 和 requests 的机器上，从项目根目录执行以下命令。保留 Python 默认的断言检查。

```sh
src="$PWD/graftserve-code/experiments/qscale/choose32"
saved="$PWD/results/qscale/32"
work=$(mktemp -d)
cp "$saved/frame.csv" "$work/"
cd "$work"
python3 "$src/inspect32.py"
python3 "$src/freeze.py"
cmp models.json "$saved/models.json"
cmp alternates.json "$saved/alternates.json"
```

如需调查最新的候选集，在另一个空目录依次运行 `list32.py` 和 `sample.py`。Hub 上的仓库、版本和下载量会变化。`freeze.py` 的编号和人工复核结论仅适用于已归档的 `frame.csv`。

## 抽样与证据

1. 固定快照中，Hub 标为直接微调自 `Qwen/Qwen3-32B` 的仓库有 617 个，其中 226 个只含 32,762,123,264 个 BF16 参数。检查公开访问、唯一底模、原始模型文件，并排除标明适配器、合并、量化等形式的候选。要求同时标明 `llama-factory` 和 `full` 或等价的明确全参标签。得到 11 个账号下的 28 个候选。
2. 沿用 Qwen3-8B 调查的种子 `20261225`。先按小写账号名、再按同账号的完整仓库名分别计算带种子的 SHA-256 排序。每个账号最多一个主样本。账号排名 5 的首选缺训练状态，取次选。排名 7 的模型卡正文写作 `Qwen3/Qwen3-32B`，与元数据不符，且没有训练步数，予以排除。排名 8 的首选仅有发布者的全参标签，保留为 s10 并单列。
3. 对入选项核对底模声明、模型结构、BF16 类型、权重索引总字节数与分片列表。记录各分片在 Hub 公布的 SHA-256。s03 的公开训练配置还指定了全参 SFT 和官方底模的精确版本。另 8 项有全参标签和正训练步数。训练状态本身无法证明所有参数都参与更新，其余模型的 `base_revision` 只表示实验采用的底模版本。
4. 账号 DCAgent、DCAgent2、DCAgent3 可能关联，不能把十个账号视为十个独立团队。`alternates.json` 中 alt01 和 alt02 来自抽样框中的已有账号。alt03 由模型卡明确说明全参训练且未用 LoRA，有 3,208 步训练记录，缺少原抽样框要求的标签，另标 `outside_frame`。备选不参与主样本统计。
