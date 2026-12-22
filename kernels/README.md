# H20 上的无损 Decode 融合投影

给定同一根的若干模型，分别计算 `Y_i = X_i @ W_i.T`。每个模型使用自己的输入，允许不同的行数。在寄存器中逐块恢复 BF16 权重，直接交给 Tensor Core。常规路径不写出整份目标权重。现阶段是单卡微基准，尚未接入 vLLM。

## Direct12 基座与 U8S 差分

在线主线为 `--root r12 --methods u8s --prefetch --block --pack-x --order 1`。基座和变体差分都无损。独立压缩对照 `direct12` 为每个模型各存一份 Direct12，没有共享差分。首轮其他布局保留用于复现。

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
