# Qwen3 权重分布与差分容量调查

按固定样本统计 Qwen3-14B、32B 的全层权重与差分分布，并与 [8B 样本](../q8_survey/README.md) 对照。容量统计使用 [C 编码器](../q8_gpu/c/codec.cpp) 在 CPU 上逐矩阵打包和回读。

## 样本和范围

[14B](choose14/) 和 [32B](choose32/) 各按发布账号抽样。编号在每个规模内独立，s01 均为 yueqis 的 30K SFT。模型卡、训练器标签和训练配置是公开依据，梯度覆盖无法独立证明。同一团队可能用多个账号。完整抽样框与固定版本见 [results/qscale](../../../results/qscale/)。

全层统计实际码流长度，包含索引、短修正、完整修正、扩展、回退、对齐及保护区。基座另计 16 bpw。仅统计 Transformer 的七个线性权重，按行拼成 QKV、O、Gate/Up、Down 四个矩阵。没有 embedding、LM head 和归一化。ULP 统计仅诊断 BF16 有序距离，包含未变化元素，取最近秩，正负零相邻。编码仍采用成对加数。

|规模|层数|三层抽样对照的层号|每个变体的统计元素数|
|---|---:|---|---:|
|14B|40|0、20、39|13,212,057,600|
|32B|64|0、32、63|31,205,621,760|

## 在 sgpu03 上复现全层扫描

需要 Python 3.10+、NumPy、requests、g++，文件描述符上限至少 1024。下文从 graftserve-code 目录运行。使用专用空目录，工作盘存元数据和结果，缓存盘只放本次实验临时文件。若两个规模并发，四个检查点需要约 178 GiB，另留至少 65 GiB。空间紧张时可依次执行，核对完一个规模后释放它的基座暂存。

```bash
export QS_WORK=$(mktemp -d)
export QS_CACHE=$(mktemp -d /dev/shm/qs.XXXXXXXX)
export PYTHONPATH=$PWD/experiments/pair_delta
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SCAN_THREADS=16
g++ -shared -fPIC -O3 -march=native -std=c++17 -Iexperiments/pair_delta \
  experiments/q8_gpu/c/codec.cpp experiments/qscale/ulp.cpp -o "$QS_WORK/scan.so"
for size in 14 32; do
  mkdir -p "$QS_WORK/$size"
  cp "../results/qscale/$size/models.json" "$QS_WORK/$size/"
  WORKERS=14 python3 -Bu experiments/qscale/scan.py "$size" >"$QS_WORK/$size.scan.log" 2>&1 &
done
wait
```

可选地用 `stream.py SIZE base` 与 `stream.py SIZE s01 REPO COMMIT` 提前并行取首对权重，把两个进程的 PID 作为 `scan.py SIZE` 的后两个参数传入。正式扫描先等待各自的就绪标志。按 64 MiB 分块续传，每个分片按指定版本的完整 SHA-256 校验。每次只处理一个变体，所有矩阵逐位回读、输出 CSV 核验后才回收该变体的暂存。命令中断后可用同一工作目录重新执行。不要让多个任务共用同一套暂存。

## 只统计有序 ULP 分布

沿用 [14B](../../../results/qscale/14/shards.json) 和 [32B](../../../results/qscale/32/shards.json) 的版本和分片摘要，以各自的官方 Qwen3 模型为参考。每个权重的有向差为微调版的 BF16 单调序号减去参考序号。负数位模式逐位取反，非负数翻转最高位。统计绝对值时不回绕，正负零相距 1。保留不变权重，变号指符号位不同。仅有限值对参与分布。

从主仓库根目录执行。为本次统计新建独立目录，不能复用压缩率扫描的工作目录。扫描按分片校验 SHA-256，再比对历史 `matrices.csv` 的基座和目标矩阵摘要、变化数、P50、P90、P99、P99.9 和最大距离。32B S08 直接按归档的 256 个目标摘要核对全 NaN 字节串，跳过取数，在模型表中保留空分位数。S11 仅进入补样汇总。

```bash
src="$PWD/graftserve-code/experiments/qscale"
export QS_WORK=$(mktemp -d) QS_CACHE=$(mktemp -d /dev/shm/qs-ulp.XXXXXXXX)
export PYTHONPATH="$PWD/graftserve-code/experiments/pair_delta"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SCAN_THREADS=10 WORKERS=18
g++ -O3 -march=native -fPIC -shared -std=c++17 "$src/ulp.cpp" -o "$QS_WORK/ulp.so"
python3 -B "$src/test_ulp.py"
for size in 14 32; do
  python3 -Bu "$src/ulp_scan.py" "$size" >"$QS_WORK/$size.ulp.log" 2>&1 &
done
wait
python3 -B "$src/ulp_report.py" "$QS_WORK"
python3 -B "$src/ulp_plot.py" results/qscale/14 results/qscale/32
```

每个变体核对通过即释放该变体的临时权重。两组日志均显示 `COMPLETE` 后可释放本次 `QS_CACHE` 中的基座。保留 `QS_WORK` 中各模型的 CSV 和 NPZ，即可离线重新汇总，最后一步画图另需 Matplotlib。也可给汇总脚本加 `--size 14` 或 `--size 32` 单独运行。

每个规模独立输出以下文件。分位数取合并直方图累计数量首次达到指定比例的整数距离。百分数以该行范围内有限权重对数为分母，`flip_share_gt*` 列仅以相应尾部为分母。

* `ulp_models.csv` 和 `ulp_groups.csv` 分别列出完整线性权重和四类投影。汇总行 `original_valid` 为原抽样有效模型，`valid_plus_s11` 为 32B 另计备选的对照。
* `ulp_bins.csv` 的区间两端均包含，`pct` 是区间占比，`cdf_pct` 是截至该区间上界的累计占比。`ulp.png` 将部分相邻区间合并显示。
* `ulp_hist.csv.gz` 按模型逐个列出出现过的绝对距离及计数。缺失距离计 0。非零距离的 `negative` 和 `positive` 分别为有向差小于和大于零的数量，两者相加等于 `count`。`sign_flip` 另计符号位改变的数量。

## 8B、14B 和 32B 的经验 CDF

从主仓库根目录运行 `python3 -B graftserve-code/experiments/qscale/ulp_cdf.py`。脚本按各规模的 `ulp_hist.csv.gz` 汇总，核对每个模型和整组的分位数后，在 `results/qscale/` 生成 `ulp_cdf` 和 `ulp_cdf_sensitivity` 的 PNG、SVG。两图均排除 32B S08 和备选 S11，后者另排除 8B S01 和 32B S09。

8B 直方图仅含绝对距离频数。如需从上次扫描的逐投影 NPZ 重新提取，在归档所在机器执行 `python3 -B graftserve-code/experiments/q8_survey/export_dist.py "$SURVEY/ulp" > results/q8_survey/ulp_hist.csv.gz`。`$SURVEY/ulp` 需含 `s01` 至 `s10` 及 `out/ulp_matrices.csv`。

## 基座权重绝对值与大 ULP 的联合分布

沿用前述有序 ULP 扫描流程。使用独立的 `QS_WORK` 和 `QS_CACHE`，以本目录的 `ulp.cpp` 编译 `ulp.so`，在两条扫描命令中添加 `--by-magnitude`。旧的一维 ULP 直方图不包含原位置的基座数值，无法据此恢复联合分布。联合扫描同时生成一维结果，在报告时与已保存的逐个 ULP 计数、方向和变号数逐一比对。

```bash
for size in 14 32; do
  python3 -Bu "$src/ulp_scan.py" "$size" --by-magnitude >"$QS_WORK/$size.ulp.log" 2>&1 &
done
wait
python3 -B "$src/ulp_magnitude.py" "$QS_WORK"
python3 -B "$src/ulp_magnitude_plot.py"
```

汇总脚本需要同一批模型的 `ulp_models.csv` 和 `ulp_hist.csv.gz` 作校验。绘图只需两组汇总后的 `ulp_magnitude.npz` 和 Matplotlib。在 `results/qscale/ulp_magnitude.{png,svg}` 中，横轴是基座绝对值阈值 t，纵轴是每一组内严格小于 t 的位置占比。全体权重和大差分位置各自归一化，32B 同时给出 S09 单独和去除 S09 的曲线。

每个规模的 `ulp_magnitude.npz` 按模型名保存整数表。四个轴依次是基座绝对值的 BF16 位模式（清除符号位）、符号位是否改变、绝对距离的二进制位数（0 至 16）、统计量（0 为元素数，1 为绝对距离之和）。例如 `h[:117 << 7, :, 8:, 0].sum()` 就是基座绝对值小于 2⁻¹⁰ 且距离大于 127 的数量。工作目录中每个模型另外存有按矩阵和基座指数拆分的 `by_matrix`，矩阵顺序与该模型在 `matrices.csv` 中的顺序相同。

* `ulp_magnitude.csv` 的 `coverage_gt127_pct` 以全部大差分为分母，`gt127_given_small_pct` 以全部小权重为分母。`coverage_ulp_sum_pct` 按绝对 ULP 之和计算。`abs_base_given_gt127_p90` 是发生大差分的位置上基座绝对值的第 90 百分位，`weights_through_p90_pct` 表示基座权重不超过该分位点的比例，计入同值的全部元素。
* `ulp_exponents.csv` 按 BF16 的 8 位有偏指数逐档计数，与 8B 的分档口径一致。两张表中 `original_valid` 为原抽样有效模型，32B 的 `original_without_s09` 和 `valid_plus_s11` 分别去掉 S09 或加入 S11，均与原抽样对照。

## 小基座权重的空间局部性

从主仓库根目录运行。使用 Python 3.10+、NumPy 2（`bitwise_count`）和 requests，绘图另需 Matplotlib。8B 复用 `Q8_EXISTING/qwen3`，14B 和 32B 从现有的 `shards.json` 取同一版本的官方基座，合计约 95 GB。只读基座，无需另取微调权重。以下示例用独立的工作目录和缓存目录。

```bash
set -e
src="$PWD/graftserve-code/experiments/qscale"
export QS_WORK=$(mktemp -d) QS_CACHE=$(mktemp -d /dev/shm/qs-locality.XXXXXXXX)
export Q8_EXISTING="$HOME/mfs/zipllm-gksm-20261203/weights"
export PYTHONPATH="$PWD/graftserve-code/experiments/pair_delta:$PWD/graftserve-code/experiments/q8_survey"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B "$src/test_locality.py"
for size in 8 14 32; do
  if [ "$size" != 8 ]; then
    mkdir -p "$QS_WORK/$size"
    python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["base"]))' \
      "results/qscale/$size/shards.json" >"$QS_WORK/$size/base.json"
    python3 -Bu "$src/stream.py" "$size" base
  fi
  python3 -Bu "$src/locality.py" "$size" "$QS_WORK/raw"
  python3 -Bu "$src/locality_mlp.py" "$size" "$QS_WORK/raw"
done
python3 -B "$src/locality_report.py" "$QS_WORK/raw" --ulp-work gpu-runs/qscale-magnitude-1228
python3 -B "$src/locality_plot.py"
```

核验后可释放本次新建的 `QS_CACHE`。保留 `raw` 中的六个 NPZ 可离线汇总。若没有上一节逐矩阵的联合计数，省略 `--ulp-work` 即可跳过 `ulp_layers.csv`。绘图脚本只需 `results/qscale/locality/` 的 `windows.npz` 和 `layers.csv`。

按原始存储顺序分别扫描每层七个矩阵，行是输出通道，列是输入通道。以清除符号位后的 BF16 位模式严格小于 2⁻¹⁰ 对应的位模式为主，另测 2⁻¹²、2⁻¹⁴。逐规模核对既有指数表的元素数和小权重数。层号从零开始，1–5 层为观察到高密度后选取的对照范围。

* `summary.csv`、`lags.csv` 和 `layers.csv` 分别汇总整组及各投影、不同间距、各层的统计。h 沿同一行，v 沿同一列。对每个距离，分子是两端都小的位置对数乘二，分母是所有有效位置对中小权重的端点数，两个方向都计入且不跨边界。`isolated_pct` 是上下左右都没有小权重的比例，分母是全部小权重。`top10_pct` 在每个矩阵内选择小权重数最多的 10% 行或列（向上取整），然后汇总所选小权重的占比。
* 随机对照取精确期望。矩阵内打乱保留每个原始矩阵的总数，行内或列内打乱保留每一行或列的总数。有 s 个小权重、长度为 N 的范围内，给定一个位置小，另一个位置小的概率是 (s−1)/(N−1)。分别汇总期望的端点数及命中数后求比。
* `blocks.csv` 给出对齐、不重叠的块内小权重计数分位数。RMS 按各原始矩阵自身的均值中心化，按块数加权算均方根。矩阵内打乱时用超几何方差，整行与整列分别重排时用同一行、同一列、不同行且不同列这三类有序对被同一块选中的概率计算二阶矩。前者消除通道差异，后者保留每个通道的小权重数。
* `mlp.csv` 将同一下标的 Gate、Up 行与 Down 列配对，给出三个矩阵各通道小权重占比之间的 Pearson 相关。dense 指小权重占比至少一半的通道，coverage 是这些通道覆盖的该投影小权重比例。`windows.npz` 只保存第 2 层和中间层左上角 128×256 个位置的布尔掩码，数据图以外的统计使用全矩阵。
* `ulp_layers.csv` 逐层核对旧联合计数的 QKV、O、Gate/Up 和 Down 小权重数。以每个微调版本的每个位置为一次观测，分列小权重和大差分（绝对有序距离 >127）在各层所占的比例。32B 原抽样排除全 NaN 的 S08，未加入备选 S11。

## 大 ULP 的层间分布

从主仓库根目录读取 14B 和 32B 已归档的 `--by-magnitude` 结果，8B 使用 `results/q8_survey/ulp_matrices.csv`。脚本核对各模型的精确直方图，14B 和 32B 另核对上一节的逐层联合计数。重画图仅需 `results/qscale/locality/tail_layers.csv` 和 Matplotlib。

```bash
src=graftserve-code/experiments/qscale
python3 -B "$src/ulp_layer_profile.py" gpu-runs/qscale-magnitude-1228
python3 -B "$src/ulp_layer_plot.py"
```

`tail_layers.csv` 保存每个模型和合并组的逐层计数。绝对有序距离 D 大于 127 的位置计一次。`share_gt127_pct` 的分母是全组所有层的大差分数，`gt127_rate_pct` 的分母是该层全部权重数，`small_given_gt127_pct` 的分母是该层的大差分数。8B 的逐投影 CSV 缺少小权重联合计数及距离之和，相关列留空。

`tail_concentration.csv` 对每种计数单独汇总。gt31、gt127、gt1023 按超限位置计数。small 是基座绝对值小于 2⁻¹⁰ 的位置数，small_gt127 还要求 D > 127，sum_gt127 则累加所有 D > 127 位置的 D。best5 与 best10 在全部连续窗口中取最大贡献，起止层均计入，平局取最早一段。ranked_layers 允许按贡献降序选不相邻的层，contiguous_layers 要求选连续一段。两个指标都取达到 50% 或 90% 所需的最少层数。层号从 0 开始。

## 仅汇总压缩率

从主仓库根目录执行 `python3 -B graftserve-code/experiments/qscale/report.py "$QS_WORK" --cpu-only`。各规模在 `results/qscale/` 的子目录内已有固定版本的 `models.json` 和 `slices.json`。进行中的队列可额外加 `--partial`。输出 totals.csv 为各规模按元素加权的差分码率、相对 BF16 压缩倍数及低于 6.5 bpw 的计数。每个规模的 layers.csv 按层列出完整四投影及各自的码率。此模式不读取 GPU 计时。

### 全 NaN 样本与备选

原始十份 32B 中的 S08 在 256 个投影矩阵上均与同形状、每个 BF16 位模式都为 0x7fc0 的数组具有相同的 SHA-256。`report.py` 按每个矩阵的真实长度计算该摘要并标注。该检查能确认这个退化样本，不能证明其余权重都没有单个 NaN。保留原始记录，另列去掉该样本的汇总。S09 码率高仍照常计入。

为对照十份可用权重，选择 [预登记备选](../../../results/qscale/32/alternates.json) 中来自新账号的 alt03。它在原抽样框外，有全参声明和训练记录。S11 仅用于补样对照。将相同文件复制到 `$QS_WORK/32/alternates.json`，在 32B 原队列完成后使用同一基座缓存执行下列命令。

```bash
python3 -Bu graftserve-code/experiments/qscale/reserve.py
python3 -B graftserve-code/experiments/qscale/report.py "$QS_WORK" --cpu-only --reserve
```

totals.csv 中 original 表示原抽样，original_excluding_all_nan 排除 32B S08，excluding_all_nan_plus_alt03 在后者上加入 S11。各组独立报告。报告中的压缩倍数等于 16 除以该组合计 bpw，不含基座。

## 定长 ULP 主码与实包容量对照

在主仓库根目录运行 `python3 -B graftserve-code/experiments/qscale/fixed_ulp.py`，可用三份绝对 ULP 直方图和逐投影码流长度复算 [fixed_ulp.csv](../../../results/qscale/fixed_ulp.csv)。8B 的原始 C 长度来自 [S01 补测](../../../results/qscale/c_8b_s01.csv) 和 [S02–S10](../../../results/qscale/c_8b_s02_s10.csv)，后者沿用原实验的 `c90/bounds.csv`。14B、32B 读取各自的 `matrices.csv`。定长方案的码率按主码和 16 位例外值估算，未包含对齐、目录或保护区。
