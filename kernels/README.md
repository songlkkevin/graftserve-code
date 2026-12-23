# H20 上的无损 Decode 融合投影

给定同一根的若干模型，分别计算 `Y_i = X_i @ W_i.T`。每个模型使用自己的输入，允许不同的行数。在寄存器中逐块恢复 BF16 权重，直接交给 Tensor Core。常规路径不写出整份目标权重。现阶段是单卡微基准，尚未接入 vLLM。

## Direct12 基座与 U8S 差分

仅基座有请求，或基座和任意 1–4 个变体各有 1–8 行请求时，使用 [选择性 Decode](#基座和任意变体子集)。已有的固定四变体或五模型接口见[四变体联合布局](#四变体联合布局)。两者读取同一份权重。独立压缩对照 `direct12` 为每个模型各存一份 Direct12。分离码流继续用于其他活跃组合和历史实验。

### 基座和任意变体子集

在 H20 上从本目录运行 `make BUILD=validated subset`。基座占槽位 0，四个变体按打包顺序编号 1–4。每个投影只做一次离线转换。下面的三个命令共用同一个 `bank.data`。输出顺序与传入的列表一致。

```python
from pathlib import Path
from engine import Engine

engine = Engine(Path("validated"), order=1)
bank = engine.pack("u8s", base, [w1, w2, w3, w4], r12=True).joint()
base_only = bank.prepare_subset([x0], ids=[0])
pair = bank.prepare_subset([x0, x2], ids=[0, 2])
triple = bank.prepare_subset([x3, x0, x1], ids=[3, 0, 1])
(y_base,) = base_only()
y0, y2 = pair()
y3, y0_again, y1 = triple()
```

- `base` 和 `w1` 到 `w4` 是形状相同的连续 NumPy `<u2` 矩阵，保留 BF16 位模式。形状限制、旁路索引和字节布局见下文。仅离线过程需要原始分离码流。一次调用只读取一份基座和选中变体的主码与旁路值。
- `ids=[0]` 直接读取每个 2,816 B 权重块前 768 B 的 Direct12 主码，按需读取基座旁路，不加载变体主码和旁路。计量时 `base_only.weight_bytes == bank.sizes[0]`，常驻量仍为 `bank.size`。基座和变体可以继续共用这个缓冲区。
- 每个输入为当前 CUDA 设备上连续的 BF16 `[M_i,D]` 张量，每个槽位只出现一次，`1 ≤ M_i ≤ 8`。共享内存路径的输入须 16 字节对齐，其他输入及输出须 4 字节对齐。可传入 `out=[...]`，每个输出形状为 `[M_i,N]`，不可与其他输出、输入或权重重叠。槽位和行数固定时可以原地更新输入，在同一 CUDA 流上回放。捕获前先调用一次，保留命令及其缓冲区至执行结束。行数或槽位改变时重新准备命令，权重无需转换。
- [subset.py](subset.py) 只对指针描述符排序。每个变体的指针从联合缓冲区首地址偏移 `768 + 512 × (id−1)` 字节。相邻 16×32 权重块相距 2,816 字节。[subset.cu](subset.cu) 在寄存器里恢复一次基座片段，先算基座输出，再恢复各个变体。五模型在基座 5–8 行、其他各 1 行时对 Gate/Up 和 O 有专门路径，其余五模型用例调用同缓冲区的 v8。计时表的 `route` 逐投影标出真实路径。
- 分派由 K、投影形状和输入行数决定。最大行数向上取整到 `H ∈ {1,2,4,8}`。双路单行 Gate/Up 用 8 个 warp 分段点积并直读 X。其余双至四路 Gate/Up 用 20 或 23 个 warp 并行生成不同输出，必要时分段搬入 X。O、QKV、Down 按 D 切分，部分和在同一个线程块内按固定顺序用 FP32 归约。长短混合时，O 可为短输入只留一行共享空间。线上全局工作区 `cmd.scratch` 为零或 `2 × K × H × D` 字节，只用于重排当前请求的输入，时间已计入图回放。

**复现。** 以下 Bash 命令从父仓库根目录执行。使用单张 H20、CUDA 12.8、CUDA 版 PyTorch 和 NumPy。若已有缓存，可直接将 `weights` 指向切片目录。每次重新运行使用新目录，避免覆盖先前数据。

```bash
set -euo pipefail
project="$PWD"
src="$project/graftserve-code/kernels"
ref="$project/results/decode"
run=$(mktemp -d)
cp "$ref/slices.json" "$run/"
cd "$run"
export PYTHONPATH="$src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make -j3 -C "$src" BUILD="$run/validated" \
  NVFLAGS="-std=c++17 -arch=sm_90 -O3 -lineinfo -Xcompiler=-fPIC -Xptxas=-v" subset
python3 -B "$src/layers.py" fetch slices.json --cache weights
python3 -B -m unittest discover -s "$src"
for check in verify_subset verify_joint verify_bandwidth verify_gpu verify_width; do
  python3 -Bu "$src/$check.py" --build validated
done
for tool in memcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 41 \
    python3 -B "$src/verify_subset.py" --build validated --short --split
done

# 仅基座单列。默认行数为 1、2、4、8。也可传 --rows 1 2 3 4 5 6 7 8。
python3 -Bu "$src/diagnostics/launch_modes.py" --build validated --k 1 \
  --out base/launch.jsonl --warmup 20 --samples 101 --seeds 8531 8532 8533 8534 8535
python3 -B "$src/diagnostics/launch_modes.py" --report "$ref" base/launch.csv base/launch.jsonl

common=(--build validated --k 2 3 4 5)
report=()
measure_subset() {
  local series=$1 dir=$2
  shift 2
  python3 -Bu "$src/subset_bench.py" "${common[@]}" --out "$dir/results.jsonl" "$@"
  report+=("$series=$dir/results.jsonl")
}
measure_subset paired main5 --seeds 8501 8502 8503 8504 8505
measure_subset controls controls --controls --seeds 8501
measure_subset rotate rotq --families qwen3 --rotate --seeds 8601 8602 8603 8604 8605
measure_subset rotate rotl --families llama --rotate --seeds 8601 8602 8603 8604 8605
measure_subset stack stack --stack --warmup 30 --samples 301 --seeds 8701 8702 8703
measure_subset steady steady --projections gate_up --warmup 30 --samples 1001 --seeds 8801 8802 8803
python3 -B "$src/diagnostics/replay_drift.py" steady/results.jsonl "$ref" --width 101
```

默认等长行数为 1、2、4、8，另测基座 8 行、其余各 1 行及反向混合。可用 `--cases 01:1 02:1,2 031:4,1,7` 指定小网格。每层每个投影只建立一个常驻联合缓冲区，与对照共用同一组输入。构建、打包、校验和图捕获均在计时外。默认预热 20 轮、随机交替计时 101 轮。连续图的四组输入相互独立，未计算注意力、激活和残差。

长回放用全部 1,001 次计时判定。[replay_drift.py](diagnostics/replay_drift.py) 另对比同一条命令最前和最后的 101 个样本。在每个用例和种子内计算 P50 变化率，再取各组变化率的中位数。

**独立测量 DRAM。** 接上面的 Bash 环境。应用重放使用 Nsight Compute 的原始时钟及缓存状态，清缓存测量对每次 kernel 重放都清缓存。测量时保留完整 NVTX 区间，包含输入重排和 cuBLAS 的额外归约。硬件比值按各 kernel 的 DRAM 读写之和除以它们的耗时之和计算。95% 的计时标准仍使用整张图的 CUDA 事件和逻辑字节。

```bash
profile_subset() {
  local series=$1 dir=$2
  shift 2
  local opts=(--cache-control all) extra=()
  if [[ "$series" == app ]]; then
    opts=(--cache-control none --replay-mode application --app-replay-match grid)
    extra=(--app-replay)
  fi
  mkdir "$dir"
  ncu --nvtx --profile-from-start off "${opts[@]}" --clock-control none \
    --print-nvtx-rename kernel --page raw --csv --print-units base \
    --metrics "$(python3 -B "$src/counters.py")" --log-file "$dir/results.csv" \
    python3 -Bu "$src/subset_bench.py" "${common[@]}" --out "$dir/results.jsonl" \
    --counters "${extra[@]}" --seeds 8501 "$@"
  report+=("$series=$dir/results.jsonl")
}
profile_subset app appq --families qwen3
profile_subset app appl --families llama
profile_subset cold coldq --families qwen3 --rows 1 8 --controls
profile_subset cold coldl --families llama --rows 1 8 --controls
python3 -B "$src/subset_report.py" --reference "$ref" --out tables "${report[@]}"
```

[subset_report.py](subset_report.py) 对照 CPU 的各码流字节数、原始事件及 Nsight CSV 重新核算，检查构建指纹、组合完整性、种子、所有模型的输入输出、工作区和误差。输出 `timings.csv`（逐列取种子中位数）、`cases.csv`（逐用例逐种子）、`seeds.csv`（分组通过数）、`traffic.csv`（实测读写）和 `jobs.csv`（命令与校验值）。可单独对计时或计数归档运行，缺少的类别不出表。

**图启动诊断。** [graph_span.py](diagnostics/graph_span.py) 对同一投影依次使用中层、首层和末层的权重。固定每层的输入、输出地址和顺序，交替测 cuBLAS 和选择性投影各三种图边界。`individual` 对每次回放单独记录事件，逐样本求三段之和。`sequence` 用一对事件包住三次回放。`combined` 用一对事件包住一张含三次投影的图。每个 P50 都覆盖三层，单投影验收保留全部启动时间。

```bash
python3 -Bu "$src/diagnostics/graph_span.py" --out span/results.jsonl --build validated \
  --rotate --warmup 20 --samples 101 --seeds 8901 8902 8903 \
  --cases 01:1 01:8 02:1 02:8 023:8 0234:8 01234:8
python3 -B "$src/diagnostics/graph_span.py" --report span/results.jsonl "$ref" tables/span.csv
```

**直接提交和图回放。** 这张 H20 上单独执行一次投影，优先复用已准备的命令并直接调用 `cmd()`。嵌入更长的图时，在捕获期间调用同一命令即可，无需再为每个投影单独启动图。两种方式都应在输入和工作区仍有效时执行。并发流要准备互不重叠的输出和工作区。

[launch_modes.py](diagnostics/launch_modes.py) 保持同一条已准备的命令、同一 CUDA 流及同一组输入、输出和工作区。直接执行 `cmd()` 和回放已捕获的图各自配对同模式的 cuBLAS。两种模式都先逐位核对输出，再按随机顺序各测一次，每轮严格交替读取压缩权重和稠密权重。计时前创建事件池，每次投影各用一对事件。结果单列，不能与上面的五种子主表合并。

```bash
for family in qwen3 llama; do
  python3 -Bu "$src/diagnostics/launch_modes.py" "${common[@]}" --families "$family" \
    --out "launch-$family/results.jsonl" --warmup 20 --samples 101 --seeds 9601 9602 9603
done
python3 -B "$src/diagnostics/launch_modes.py" --report "$ref" tables/launch.csv \
  launch-qwen3/results.jsonl launch-llama/results.jsonl

for family in qwen3 llama; do
  python3 -Bu "$src/diagnostics/launch_modes.py" "${common[@]}" --families "$family" \
    --out "five-$family/results.jsonl" --warmup 20 --samples 101 --seeds 8501 8502 8503 8504 8505
done
python3 -B "$src/diagnostics/launch_modes.py" --report "$ref" tables/launch5.csv \
  five-qwen3/results.jsonl five-llama/results.jsonl
```

### 四变体联合布局

[joint.cu](joint.cu) 的每个 16×32 权重块由 512 B 基座低字节、256 B 基座高位和 4×512 B U8S 主码组成。旁路原值接在主码区后，指针改为与 lane 相关的相对索引。联合缓冲的字节数等于一份基座加四份差分。预读下一个块的同时恢复当前块，基座片段只解一次，变体在寄存器内按 ULP 恢复后执行 BF16 MMA、FP32 累加。

权重 `[N,D]` 支持 `D=4096` 且 `N` 为 16 的正整数倍，也支持 `[4096,12288]` 和 `[4096,14336]`。每个模型独立输入 1 至 8 行，基座可同时有请求。联合缓冲须小于 2 GiB，保证 28 位索引可寻址。基座加部分变体使用上文的 `prepare_subset`。仅部分变体有请求时，可使用分离布局的 `bank.select(...).prepare_decode(...)`。仅在离线转换期间需要两种布局共存。以下命令在父仓库根目录开始，使用 CUDA 12.8、C++17、Python 3.9+、NumPy 和 CUDA 版 PyTorch。

```sh
project="$PWD"
src="$project/graftserve-code/kernels"
run=$(mktemp -d)
cp "$project/results/decode/slices.json" "$run/"
cd "$run"
make -j3 -C "$src" BUILD="$run/build" joint
python3 -B -m unittest discover -s "$src"
python3 -B "$src/verify_joint.py" --build build
python3 -B "$src/layers.py" fetch slices.json --cache weights --family qwen3 --layer 18 --group gate_up
python3 -B "$src/bench.py" --joint --root r12 --methods u8s --order 1 --family qwen3 \
  --cases 1234:1 1234:8 1234:1,2,4,1 01234:1 --seed 7101 --warmup 20 --samples 101 \
  --out raw/demo/qwen3.jsonl
```

设置 `PYTHONPATH="$src"`。基座和四个目标均为连续 NumPy `<u2` 矩阵，保留 BF16 的原始位模式。在当前 CUDA 设备上提供连续的 BF16 输入和输出。直接从输入搬入共享内存的路径要求 16 字节对齐，包括 Gate/Up 和下表的五模型短行 O。其余输入和全部输出要求 4 字节对齐。首次调用在 CUDA Graph 捕获前完成，以设置动态共享内存上限。

```python
from pathlib import Path
from engine import Engine

engine = Engine(Path("build"), order=1)
joint = engine.pack("u8s", base, [w1, w2, w3, w4], r12=True).joint()
cmd = joint.prepare_decode([x1, x2, x3, x4])
y1, y2, y3, y4 = cmd()
cmd5 = joint.prepare_decode([x4, x0, x2, x3, x1], ids=[4, 0, 2, 3, 1])
y4, y0, y2, y3, y1 = cmd5()
```

联合接口的 `ids` 与命令行一致。1–4 对应传入的四个目标，0 表示基座。调用者顺序决定输出顺序。分离接口的 `select` 仍从 0 编变体序号。输入、输出和工作区由命令持有，可以原址更新输入并回放 CUDA Graph。保留命令和缓冲区至回放完成，跨流使用时由调用者同步。可传 `out=[...]`，其内存须彼此独立且不与输入或权重重叠。`joint.restore()` 仅用于完整导出校验。

每个命令按最大行数选择 `H ∈ {1,2,4,8}`，行数不足的模型只写出有效结果。两种执行方式共用同一权重布局。

| 投影 | 每线程块的工作 | 预留寄存器上限/线程 | 线上临时显存 |
|---|---|---:|---:|
| Qwen3 / Llama Gate/Up | 20 / 23 个 warp，各自产生 16 个输出通道 | 96 / 80 | 0 |
| QKV | 4 个 warp 沿 D 分段，合并为 16 个输出通道 | 96 | `2 × K × H × D` B |
| O，五模型且 H ≤ 4 | 4 组各 5 个 warp，共享激活，分组归约为 64 个通道 | 96 | 0 |
| Llama Down，五模型且 H ≤ 4 | 4 个 warp 沿 D 分段，每组 16 个通道 | 128 | `2 × K × H × D` B |
| O、Down 其余组合 | 四变体 6 个 warp，五模型 5 个 warp | 80 / 96 | `2 × K × H × D` B |

- Gate/Up 在同一个 kernel 中用 `cp.async` 将各模型的原始输入搬到共享内存，每行填充 16 B。通过 `ldmatrix.x2` 装入 MMA 操作数。H=8 时分两段，每个线程块最多用 164,480 B 共享内存。最后一个不满的线程块也要让所有 warp 参与同步。
- O 投影在五模型且 H ≤ 4 时，单个线程块将输入放入共享内存，20 个 warp 共同使用。所有 warp 读完后再将同一块内存用于四组独立的部分和。Down 在五模型且 H ≤ 4 时，Qwen3 每个变体连续做两次 MMA，Llama 为输入加载指定较低的 L1 驱逐优先级。两者只保留 H 行用于归约。
- 有线上临时显存的组合在每次回放时用一个 kernel 重排输入为 `[D/32,K,4H]` 个 `uint4`，再启动融合 kernel，在共享内存中按 warp 序号归约 FP32 部分和。最后一段可以较短。仅在计时外的同序稠密校验中给 D 末尾补零。上述工作区是跨 kernel 的输入缓冲。权重解码不需要全局临时矩阵。

**复测和导表。** 以下 Bash 命令沿用上面的工作目录。种子和计时参数对应 2026-12-23 的报告。权重只从锁定版本的 HTTPS 地址读取，已有本地权重时可加 `--weights /path/to/weights`。配对计时只比较联合路径与 cuBLAS。`--controls` 加入分离布局的共享实现、独立 Direct12，以及只服务四变体时的逐变体执行。`--rotate` 在同一进程轮换三个层。

```bash
set -e
python3 -B "$src/layers.py" fetch slices.json --cache weights
common=(--joint --root r12 --methods u8s --order 1)
short=(1234:1 1234:8 01234:1 01234:8)
cases=(1234:1 1234:2 1234:4 1234:8 1234:1,2,4,1 01234:1 01234:2 01234:4 01234:8 01234:1,1,2,4,1)
measure_joint() {
  local label=$1 seed=$2 warm=$3 samples=$4 family
  shift 4
  for family in qwen3 llama; do
    python3 -B "$src/bench.py" "${common[@]}" --family "$family" --seed "$seed" \
      --warmup "$warm" --samples "$samples" "$@" --out "raw/${label}_${seed}/$family.jsonl"
  done
}
for seed in 7101 7102 7103 7104 7105; do
  measure_joint paired_gate "$seed" 20 101 --cases "${cases[@]}"
done
for seed in 7301 7302 7303; do
  measure_joint controls "$seed" 20 101 --controls --cases "${cases[@]}"
done
for seed in 7201 7202 7203; do
  for projection in gate_up qkv o down; do
    measure_joint "rotate_$projection" "$seed" 20 101 --rotate --projection "$projection" --cases "${cases[@]}"
  done
done
for seed in 7401 7402 7403; do
  measure_joint steady "$seed" 150 2401 --cases "${short[@]}"
done
measure_joint mixed 7451 20 101 --rotate --controls --cases "${short[@]}"
for projection in qkv o down; do
  for seed in 7101 7102 7103 7104 7105; do
    measure_joint "paired_$projection" "$seed" 20 101 --projection "$projection" --cases "${cases[@]}"
  done
done

profile_joint() {
  local dir=$1 replay=$2 family
  shift 2
  local opts=(--cache-control none)
  local metrics
  metrics=$(python3 -B "$src/counters.py")
  case "$replay" in
    app) opts+=(--replay-mode application --app-replay-match grid) ;;
    cold) opts=(--cache-control all) ;;
    diag) metrics+=',sm__cycles_elapsed.avg.per_second,smsp__warps_active.avg.per_cycle_active,smsp__warps_eligible.avg.per_cycle_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__inst_executed.sum,lts__t_sectors_op_read.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,launch__registers_per_thread' ;;
  esac
  mkdir -p "$dir"
  for family in qwen3 llama; do
    ncu --nvtx --profile-from-start off "${opts[@]}" --clock-control none \
      --print-nvtx-rename kernel --page raw --csv --print-units base \
      --metrics "$metrics" --log-file "$dir/$family.csv" \
      python3 -B "$src/bench.py" "${common[@]}" --counters --family "$family" \
      "$@" --out "$dir/$family.jsonl"
  done
}
for projection in gate_up qkv o down; do
  profile_joint "raw/app_$projection" app --seed 7101 --projection "$projection" --cases "${cases[@]}"
done
for projection in gate_up qkv o down; do
  profile_joint "raw/cold_$projection" cold --seed 7101 --projection "$projection" --cases "${short[@]}"
done
for seed in 7102 7103; do
  profile_joint "raw/app_gate_up_$seed" app --seed "$seed" --projection gate_up --cases "${cases[@]}"
done
profile_joint raw/ncu diag --seed 7101 --controls --cases "${cases[@]}"
profile_joint raw/layers_ncu diag --seed 7201 --rotate --cases 1234:1 1234:8
python3 -B "$src/joint_report.py" --out joint --reference "$project/results/decode" \
  --paired raw/paired_* --rotate raw/rotate_* --controls raw/controls_* \
  --rotate_controls raw/mixed_* --steady raw/steady_* \
  --counters raw/ncu --rotate_counters raw/layers_ncu \
  --app_counters raw/app_* --cold_counters raw/cold_*
```

没有硬件计数权限时，跳过 `profile_joint` 及其调用，从导表命令中去掉四个以 `counters` 结尾的选项。每个种子分别计算 P50、P95 和有效带宽比 `eta`，再对各列取中位数。`meets_95` 记录过线种子数。硬件表按每组全部 kernel 的实际 DRAM 总读写字节和时长之和计算 `dram_ratio`。cuBLAS 调用产生的额外 split-K 归约也计入。优先读取 `app_counters`，它从头重跑应用，避免小矩阵在逐 kernel 重放时异常命中 L2。`cold_counters` 每次清空缓存，另两组逐 kernel 计数用于诊断。

**连续四投影。** 本地归档中的 `stacked7.py` 按 QKV、O、Gate/Up、Down 顺序回放同一张图。各投影独立生成激活，种子依次增加 100。两条路径都在计时前覆写输出并验证图回放。以下沿用上面的工作目录、矩阵缓存和 Bash 数组，`archive` 指向解压目录。校验脚本同时核对各投影的字节数、构建指纹和计时数据。单独检查原始归档只需在解压目录执行 `bash verify.sh`。

```bash
diag="$archive/results/diagnostics"
for seed in 7501 7502 7503; do
  for family in qwen3 llama; do
    PYTHONPATH="$src" python3 -B "$diag/stacked7.py" "${common[@]}" --family "$family" \
      --cases "${cases[@]}" --seed "$seed" --warmup 30 --samples 301 \
      --out "raw/stack_${seed}/$family.jsonl"
  done
done
python3 -B "$diag/verify_stack.py" raw "$diag/stacked7.py" raw/paired_gate_7101/qwen3.meta.json \
  joint/timings.csv joint/stack.csv
```

该 H20 上 PyTorch 2.1.2+cu121 自带的 cuBLAS 执行 BF16 基线时异常退出，计时及性能计数由同一私有目录的 cuBLAS 120803 完成。预加载该库时，Compute Sanitizer 曾在 cuBLASLt 初始化期间报 `cuCtxGetLimit` 参数错误。以下检查关闭私有库预加载，只把 FP32 参考放到 CPU，联合解码与同序稠密 MMA 均在 GPU 执行。原生 racecheck 另用匹配 CUDA 12.8 的 Compute Sanitizer 2025.1 执行。

```sh
(
  unset LD_PRELOAD LD_LIBRARY_PATH
  for tool in memcheck synccheck; do
    compute-sanitizer --tool "$tool" --kernel-regex kns=2gs5joint --error-exitcode 41 \
      python3 -B "$src/verify_joint.py" --build build --cpu-reference || exit 1
  done
)
```

### 最小复现

从 **GraftServe 父仓库** 开始，设置独立的工作目录。需要 Python 3.9+、NumPy、C++17、CUDA、cuBLAS、CUDA 版 PyTorch。真实权重由 [models.json](../compression/models.json) 锁定版本。脚本只从本地权重或固定版本的 HTTPS 地址读指定范围，逐个切片校验长度和 SHA-256。已有分片时，给 `layers.py fetch` 加上 `--weights /path/to/weights`，其下为模型短名目录。

```sh
project="$PWD"
src="$project/graftserve-code/kernels"
run=$(mktemp -d)
cp "$project/results/decode/slices.json" "$run/"
cd "$run"
make -j2 -C "$src" BUILD="$run/build" all width hopper
python3 -B "$src/layers.py" fetch slices.json --cache weights --family qwen3 --layer 18 --group gate_up
python3 -B "$src/verify_width.py" --build build
python3 -B "$src/bench.py" --root r12 --methods u8s --groups 4 5 --splits 4 --unrolls 2 \
  --prefetch --block --order 1 --pack-x --matched --cases 1234:1 1234:8 01234:1 01234:8 \
  --seed 2331 --samples 101 --warmup 20 --out raw/demo.jsonl
```

H20 实测环境为驱动 535.247.01、NVCC 12.8.61、PyTorch 2.6.0a0、cuBLAS 120803。使用 CUDA 12.8 编译带寄存器上限的 `width.so`。`pack.so` 仅在 CPU 打包，`decode.so` 提供稠密校验、cuBLAS 和旧实现。`hopper.so` 供 16/32 行的 SM90a WGMMA 对照使用。只跑 1 至 8 行时可以省略 `hopper`。

### 直接调用

在工作目录设置 `PYTHONPATH="$src"`。传入形状相同的连续 NumPy `<u2` 矩阵，保存原始 BF16 位模式。每个输入是同卡连续的 CUDA BF16 张量，形状为 `[M_i,D]`。

```python
from pathlib import Path
from engine import Engine

engine = Engine(Path("build"), order=1)
bank = engine.pack("u8s", base, [w1, w2, w3, w4], r12=True)
cmd = bank.prepare_decode([x1, x2, x3, x4])
y1, y2, y3, y4 = cmd()
with_base = bank.select([-1, 0, 1, 2, 3]).prepare_decode([x0, x1, x2, x3, x4])
y0, y1, y2, y3, y4 = with_base()
```

`select` 使用从 0 开始的变体下标，`-1` 表示基座。命令行使用下表的模型编号。命令持有输入、输出和工作区，可在原地址更新输入后重复调用或捕获 CUDA Graph。输出缓冲每次复用。改变地址、形状或活跃模型集合后重新准备命令。仅在需要完整 BF16 权重时使用 `bank.restore(1,1)`。

[选参](widths.py)只使用输入形状与基座是否在线。常见 1 至 8 行按一个线程块处理同一输出条带的所有参与者，沿 D 分 4 个 warp。四个变体在 2 至 8 行时由 [paired_linear](width.cu) 合并两个相邻的 K=16 输入片段，工作区仍为每模型 `8 × D × 2` 字节。单行直接用原始输入。基座有请求时复用已解码片段，保留每个模型自己的输入输出。其他宽度、分组和尾块由通用实现处理。

### 完整复测

GPU 只需十个模型各三层的 210 个切片。全层容量另用 CPU 读取十个完整模型。以下工作目录接续最小复现。压缩率测试可以独立运行，拷回 `widths.csv` 即可。文件已存在时另取输出名。

```sh
python3 -B "$src/layers.py" fetch slices.json --cache weights
python3 -B -m unittest discover -s "$src"
compute-sanitizer --tool memcheck --error-exitcode 9 python3 -B "$src/verify_width.py"
compute-sanitizer --tool synccheck --error-exitcode 9 python3 -B "$src/verify_width.py" --methods u8s
python3 -B "$src/r12_suite.py" --out raw/pinned
python3 -B "$src/r12_suite.py" --out raw/pinned --profile

CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B "$src/width_rates.py" --weights /path/to/weights --workers 24 \
  --library build/pack.so --output widths.csv
python3 -B "$src/r12_report.py" --raw raw/pinned --rates widths.csv --profile \
  --reference "$project/results/decode" --out r12
```

`--profile` 要求有 Nsight Compute 计数权限。缺少权限时跳过采集并去掉导表命令中的同名参数。用 `--dry-run` 检查运行计划。完整导表要求 44 个计时任务，启用计数器另需 10 个任务。`--matched` 同轮记录 cuBLAS、BF16 根与相同差分、先前的压缩根实现和逐模型独立 Direct12。`--standalone` 专测输出完整 BF16 矩阵的用时，计入写回，并与设备内拷贝比较。拷贝不发射 SM kernel 时保留计时，访存字段留空。

各表按十进制字节计。`widths.csv` 的 `target=all` 汇总四个变体并且只计一份基座。`workloads.csv` 枚举每族 31 个非空请求集合。计时表的 `primary` 表示预先选定的配置，`widths` 任务对所有位宽固定 G2 S4 U2，其余四变体小批量任务使用 G4 S4 U2。`repeats.csv` 分别对五个种子的统计量取中位数，读加速比请直接看 `speedup`。独立的 `traffic.csv` 保存计数器实测，不能用 profiler 耗时替换 CUDA event 结果。

可选对照需要下文固定版本的 ZipServ 和 `make zipserv`。使用相同的四个主库执行。每个模型单独解码并投影的 `separate` 用 G1 S4 U4，`materialize` 每次完整写回 BF16 后调用 cuBLAS。后者的逻辑读写量包括写回与重读，工作区含完整稠密权重。ZipServ 使用 split 8，小于 8 行时在图内补齐输入。

```sh
python3 -B "$src/r12_suite.py" --comparisons --out raw/comp
python3 -B "$src/r12_suite.py" --comparisons --out raw/comp --profile
python3 -B "$src/r12_report.py" --raw raw/pinned --comparisons raw/comp --rates widths.csv \
  --reference "$project/results/decode" --profile --out r12
```

### 首轮 CUDA 12.1 环境说明

首轮 WorkBuddy 环境使用 NVCC 12.1.105、PyTorch 2.1.2+cu121。平台自带 cuBLAS 在独立 BF16 测试中触发 SIGFPE。该轮把 12.6.4.1 装在私有目录，仅对测试进程预加载。第二轮 H20 沿用预装库。复现首轮特定组合时，可先在工作目录安装，再在下面命令所在的子 shell 内设置环境变量。

```sh
python3 -m pip install --no-deps --target "$run/cu126" nvidia-cublas-cu12==12.6.4.1
cb="$run/cu126/nvidia/cublas/lib"
export LD_PRELOAD="$cb/libcublasLt.so.12:$cb/libcublas.so.12"
```

## 配置和码流

`1234:1` 表示四个变体各一行。`1234:1,2,4,1` 是不等长输入。模型编号按下表排列。

| 家族 | 0 根 | 1 | 2 | 3 | 4 | 轮换层 |
|---|---|---|---|---|---|---|
| qwen3 | 官方后训练版 | Dolci | Guard | Agent | Shisa | 18、0、35 |
| llama | Instruct | Guard | Hermes | Twin | OpenScholar | 16、0、31 |

`--family llama` 切换家族。默认选择表中第一层及 `gate_up`。也可指定 `--projection down|qkv|o` 或 `--layer`。根参与时用 `0123:1` 等组合。`12341234:1` 重复模型，分配独立的输入、权重和码流副本，标记为合成负载。所有方法限制在每模型 1 至 32 行、最多 8 个参与者。普通矩阵 N 和 D 均须为 16 的倍数，元素数不超过 2²⁹。GPU 解码仅接收可信、已验证的码流，不把外部字节直接当作设备地址。

[pack.cpp](pack.cpp) 将权重按 MMA 的 A 操作数顺序重排。每个 16×16 tile 分给 32 个 lane，每个 lane 持有 8 个 BF16。基础变换见 [t2.hpp](../compression/t2.hpp)。两个同号值的有序 ULP 差经过符号定向后等于原始位模式之差。字节路径直接减位模式，加偏置，越界和跨符号时保存原值。没有对浮点残差做近似乘法。

| 参数 | 物理布局和代价 |
|---|---|
| `c4` | 复用 CPU C4 四种选档规则。每 256 个元素一块，位图、异常和普通位串。GPU 缓冲末尾另计 12 B 读保护区。 |
| `u8` / `u8p` / `u8v` | 每 8 个值一组，分别用掩码加半组原值、组内指针加整组原值、交错相邻 tile 的指针布局。 |
| `u8s` | 每 4 个值一个 32 位字。普通值为同号 ULP 差 + 128。小于 2²⁸ 的字保留给 8 B 旁路地址，冲突也走原值。按 warp 实际加载顺序排旁路。 |
| `u4s` 至 `u7s`、`u9s` 至 `u11s` | 每四值一组，沿用同号有偏差分。4 至 7 位用每 4096 个权重的局部偏移表。9 至 11 位保留绝对旁路地址。额外高位按独立位平面存储。 |
| `u8sc` | 紧凑旁路对照。每 2048 个权重一个局部偏移。四值指数都适合 Direct12 时，标记存 16 位符号和指数信息，旁路存 4 B 低字节，其他情况旁路存 8 B 原值。 |
| `ans` / `ans1` | 前者对 ZigZag 结果分高低字节建表，后者使用单个定向字节表，零码为原值。每 4096 元素重启，与整模型 rANS-64 的 32768 元素分块有区别。 |
| `ans2` / `ans4` / `ans8` | 分别联合编码 2 个字节、4 个高半字节、8 个高 2 位，后两种的低位使用定宽旁路。 |
| `ans8r` | 每 lane 两个交替的 32 位状态，每个状态最多编码八个联合符号。不补码，若状态溢出就把罕见符号改为原值。表、初态、低位和旁路都计费。 |
| `a8` | 共享根按每元素 8 位预测值和独立校正区分开保存。变体只读前缀，以区间中点为 ULP 参考，沿用四值旁路。服务根本身时再读低位和异常，精确恢复全部位。 |
| `direct12` | 独立压缩每个模型，不共享根。指数 112 至 127 的 BF16 省去四个常量位，超范围或标记冲突时保存 8 个原值。实际开销高于 12 bpw。 |
| `zip` | 对每个原始矩阵调用上游 ZipServ 的三位图压缩、还原和矩阵乘 API。 |

`--root bf16` 是默认路径。`--root r12 --methods u8s` 仅压缩共享根，对每个变体仍读差分。`--root zip` 用 [zip_root.cuh](zip_root.cuh) 直接消费 ZipServ 上游打包的根，允许 `c4 u8s ans1 ans4`。两者都和 `direct12` 或 `zip` 的独立压缩对照分开。

- `--groups G` 是同一线程块同时处理的模型数。K 是请求中的模型数。`--splits S` 沿输入维 D 切分。`--unrolls U` 是内循环展开数。普通熵编码要求 D 可被 256S 整除。
- `--order 1` 使同一根 tile 的各模型 CTA 在网格中相邻，便于 L2 复用。`0` 先遍历单模型的 tile。位 1 还可切换全局分片的遍历顺序。
- `--block` 优先在 CTA 内归约，`--pack-x` 开启可用的输入重排。具体启用条件和降级规则见 [metrics.py](metrics.py)。实际 G、S、U、block、pack_x 以结果为准。
- `--prefetch` 为定长路径提前发出多笔独立加载。`--tile-n 32|64` 可让多个输出条带复用 X。`--wg --tile-n 64 --groups 1 --splits 1 --unrolls 4 8 --block` 用 [hopper.cu](hopper.cu) 的 SM90a WGMMA 和异步搬运，直接读取原始 X。
- `--controls` 加入逐模型同码流启动和先还原全矩阵再调用 cuBLAS 的对照。`--rotate` 在每次 graph 回放后换层，每层内随机化候选顺序。

## 首轮 H20 计时与三层抽样

延续上面的工作目录。完整数据为十个模型、各取三层、每层七个线性矩阵，约 12 GB。仅验证压缩率时可在 CPU 主机单独执行以下命令，无需构建 CUDA 库。若已经有完整权重，可用 `layers.py index slices.json --weights /path/to/weights` 重建索引。

```sh
make -C "$src" BUILD="$run/build" "$run/build/pack.so"
python3 -B "$src/layers.py" fetch slices.json --cache weights
CUDA_VISIBLE_DEVICES="" python3 -B "$src/rates.py" slices.json weights rates-raw.csv \
  --workers 5 --include-roots --methods c4 ans ans1 ans2 ans4 ans8 u8 u8p u8s a8 ans8r direct12
```

完整 H20 套件额外用到 [ZipServ 固定版本](https://github.com/xxyux/ZipServ/tree/f69cea959005222bed64fc847bc3fcdcca32a904)。H20 实验只改编译目录里一处 CPU BF16 位拷贝以适配 CUDA 12.1。上游 GPU 内核保持原样。封装检查七个高频指数连续，为预取补两个 8 B 哨兵，同一进程使用该投影各模型的共享内存上限。小于 8 行的输入补到 8 行，复制与实际调用在计时内，输出取有效行视图。每个任务独立进程，避免跨投影复用上游静态启动参数。

```sh
git clone https://github.com/xxyux/ZipServ.git "$run/ZipServ"
git -C "$run/ZipServ" checkout --detach f69cea959005222bed64fc847bc3fcdcca32a904
make -C "$src" BUILD="$run/build" ZIP="$run/ZipServ" all zipserv hopper
python3 -B -m unittest discover -s "$src"
python3 -B "$src/verify_gpu.py"
compute-sanitizer --tool memcheck --error-exitcode 8 python3 -B "$src/verify_gpu.py"
python3 -B "$src/suite.py" --out raw/frozen
python3 -B "$src/suite.py" --out raw/counters --profile --jobs \
  cross wide reuse0 reuse1 codec rotate_gate_up rotate_qkv rotate_down rotate_o root0123 pairs stress bitmap r12
python3 -B "$src/suite.py" --out raw/trials --trials
python3 -B "$src/decode_report.py" --out . --complete raw/frozen raw/counters --rates rates-raw.csv
python3 -B "$src/decode_report.py" --out . --complete --trials raw/trials --rates rates-raw.csv
```

`--profile` 需要 Nsight Compute 和性能计数器权限，可与计时分开运行。不具备权限时可省略该命令，导表时只传 `raw/frozen`。仅看运行命令可加 `--dry-run`。只测主用例可用 `--family qwen3 --jobs repeat1221 cross`，导表时去掉 `--complete`。不同 CUDA 版本、参数结构或重新编译可能改变指令调度。重放原始数据比使用当前源码重跑更适合审计既有结论。

## 全部线性层的 CPU 字节数

父仓库的 `rates.csv` 和 `capacity.csv` 覆盖 Qwen3 的 36 层和 Llama 的 32 层。需要完整的十个本地模型及上面固定版本的 ZipServ 源码。只在 CPU 上运行时，先按最小复现设置 `src`、`run` 并进入工作目录，执行上面的两条 Git 命令即可。每个分片校验长度和 SHA-256。OpenScholar 需要支持 `weights_only=True, mmap=True` 的 PyTorch。两次测量使用同一组 Gate/Up、Down、QKV、O 行序。

```sh
weights="$HOME/mfs/zipllm-gksm-20261203/weights"
make -C "$src" BUILD="$run/build" ZIP="$run/ZipServ" "$run/build/pack.so" zip-cpu
(
  export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  python3 -B "$src/linear.py" --weights "$weights" --workers 4 --output cpu_linear.csv
  python3 -B "$src/linear.py" --weights "$weights" --workers 4 --zip-only --output cpu_zip.csv
)
python3 -B "$src/decode_report.py" --out . --all-layers --rates cpu_linear.csv cpu_zip.csv
```

要交叉核对 H20 缓冲区，在最后一条命令的 `--rates` 前加 `--complete raw/frozen raw/counters`，再单独用 `--complete --trials raw/trials` 复核扩展算子。把 `rates-raw.csv` 一并放到 `--rates` 后可检查三层抽样与全层结果是否一致。

`make zip-cpu` 从固定版本生成仅含主机端打包函数的头文件，以 16 位整数拷贝 BF16，并用 [zip_cpu.cpp](zip_cpu.cpp) 逐个读回三张位图、符号尾数、例外和偏移表。Qwen3 第 2 层 Gate/Up 的七个最高频指数不连续，调用[上游连续区间选择](https://github.com/xxyux/ZipServ/blob/f69cea959005222bed64fc847bc3fcdcca32a904/kernel_benchmark/utils.h#L566-L679)。这个补充分支只做过 CPU 验证。仍无法表达的指数区间会输出空值。

## 历史同构建复测

下面的 `--confirm` 保留早期对照的复现方法，当前主线使用上文的 `r12_suite.py`。历史对照在同一中层 Gate/Up 的四变体单行、8 行和不等长请求上，交替执行 cuBLAS、预取 S4 U8 的 U8S / A8 / Direct12 以及 ZipServ split 8。每个家族 5 个种子，每种子 101 个样本。

```sh
python3 -B "$src/suite.py" --out raw/confirm --confirm
python3 -B "$src/suite.py" --out raw/confirm --confirm --profile --jobs match1221
python3 -B "$src/decode_report.py" --out . --complete --confirm raw/confirm
```

报表以 `confirm_` 为前缀。导表脚本按命令行重建预期算子，检查输入顺序、形状、模型、分块、采样数、逻辑字节和配套硬件记录。主实验和复测各自要求相同的源码与动态库摘要。调优扫描允许独立构建。

## 读结果

`*.jsonl` 保存每次 CUDA event 数据，`*.meta.json` 保存参数、环境、代码和动态库摘要。每个候选独立捕获一整组投影。图内包含在线重排、解压、乘加、必要的归约和输出。图外包含加载、压缩、上传、分配、图捕获和校验。检查还原后 BF16 的 16 位位模式，再与相同分片顺序的稠密 MMA 及关闭 TF32 的 FP32 结果比较。跨归约路径要求相对 L2 ≤ 0.004，最大绝对误差 ≤ 0.01 × max|参考输出| + 10⁻⁶。ZipServ 的 split 部分和为 BF16，独立做容差检查。

- `timings.csv` 按整组记录 P50、P95、加速比、逻辑字节、十进制 TB/s、目标时间和 η。时间单位为 µs。`resident` 是当前请求所需的权重与索引字节，`scratch` 是显式额外张量的峰值，不含库内部工作区和测量框架。模型指针及行数由内核参数传递，没有另建显存调度表。
- `traffic.csv` 独立汇总 NVTX 范围内所有 kernel 的 DRAM 字节。DRAM 和 SM 百分比按时长加权。采集时不强制清缓存或锁频。只用计时轮的 CUDA Graph 时间作比较。
- `repeats.csv` 是五个种子各自统计量的中位数，保留逐轮胜数、速度区间和最坏误差。`offline.csv` 是离线打包与上传的墙钟时间，含逐位检查的项目有单独标志。
- `rates.csv` 每行一组真实投影和目标。CPU 码流字节数乘 8 再除以元素数得到 bpw。C4 的 GPU 读保护区另外计费。`catalog.csv` 统计实测 GPU 缓冲区。
- `capacity.csv` 按投影列出五模型常驻字节（`_all`）和根无请求时四个变体活跃的权重字节（`_four`）。`mixed_direct` 为使用 Direct12 的变体编号，其余变体使用 A8。该混合策略只有字节估算。`a8_pairs_smaller`、`a8_triples_smaller` 分别是 6 个双变体和 4 个三变体组合中，A8 比独立 Direct12 少读的组合数。
- `trial_*.csv` 单列后来增加的 Direct12、A8、寄存器 rANS、预取、宽条带和 WGMMA。各轮均配同轮 cuBLAS。调优扫描不能代替固定配置的独立重复。
