# H20 上的无损 Decode 融合投影

给定同一根的若干模型，分别计算 `Y_i = X_i @ W_i.T`。每个模型使用自己的输入，允许不同的行数。在寄存器中逐块恢复 BF16 权重，直接交给 Tensor Core。常规路径不写出整份目标权重。现阶段是单卡微基准，尚未接入 vLLM。

## 代码导航

| 目录 | 职责 |
| --- | --- |
| [decode/](decode/) | [统一入口和分派](decode/dispatch.py)、[按槽位读取](decode/selective.cu)（含仅基座）、[固定四变体](decode/full.cu) |
| [codec/](codec/) | [CPU 打包](codec/pack.cpp)、[联合布局转换](codec/layout.cu)、GPU 上的 [Direct12](codec/direct12.cuh) 和 [U8S](codec/u8s.cuh) 解码 |
| [baselines/](baselines/) | [cuBLAS](baselines/cublas.cu)、[同序 Dense MMA](baselines/dense.cu)、[独立 Direct12](baselines/direct12.cu)、[ZipServ](baselines/zipserv.cu) |
| [common/](common/) | Python 和 CUDA 共用的问题描述、流操作、矩阵片段和归约工具 |
| [benchmarks/](benchmarks/) | 权重切片、计时、硬件计数和报告 |
| [tests/](tests/) | CPU 单测、GPU 逐位校验和 CUDA Graph 回放 |

## 构建和测试

在本目录使用 C++17、Python 3.9+ 和 NumPy。GPU 部分已按 H20、CUDA 12.8 和 CUDA 版 PyTorch 配置。切换分支后请使用独立的构建目录，旧版 `decode.so` 的接口不同。

```bash
make test-cpu
make -j3
make test
```

构建产物保留原文件名。`pack.so` 提供 CPU 编解码，`decode.so` 提供三种内置对照，`joint.so` 包含联合布局转换和固定四变体路径，`subset.so` 包含按槽位读取的路径。`make test` 运行 CPU 测试和三个 GPU 检查脚本，使用合成输入，无需下载模型。ZipServ 单独构建。可通过 `BUILD=/绝对路径` 指定输出目录。

## Direct12 基座与 U8S 差分

### 基座和任意变体子集

在本目录运行 Python，或将本目录加入 `PYTHONPATH`。每个投影调用一次 `engine.pack`，传入一份基座和四份**目标权重**。打包器计算差分并组装联合缓冲区。槽位 0 代表基座，1–4 对应变体的打包顺序。

```python
from decode import Engine

engine = Engine()
bank = engine.pack(base, [w1, w2, w3, w4])
cmd = bank.prepare_decode([x0, x2, x3], ids=[0, 2, 3])
y0, y2, y3 = cmd()

base_only = bank.prepare_decode([x0])
pair = bank.prepare_decode([x2, x0], ids=[2, 0])
four = bank.prepare_decode([x1, x2, x3, x4])
five = bank.prepare_decode([x0, x1, x2, x3, x4])
(y_base,) = base_only()
y2, y0 = pair()
```

这五个命令共用同一个 `bank.data`。输出顺序跟随输入顺序。省略 `ids` 时，1、4、5 个输入分别对应 `[0]`、`[1,2,3,4]`、`[0,1,2,3,4]`。**基座加三个变体时必须显式传入槽位**，例如 `ids=[0,1,2,4]`。2 或 3 个输入也要显式指定槽位。

| 激活的槽位 | 自动选择的计算路径 |
| --- | --- |
| 仅基座 | Selective 的 K=1 特化 |
| 基座与 1–3 个变体 | Selective |
| 仅四个变体 | Full |
| 基座与四个变体 | 按投影和行数选择 Selective 特化或 Full |

共支持 17 种槽位集合。无基座请求且只激活 1–3 个变体时，`prepare_decode` 会报错。旧分离布局见 `decompress-kernel` 分支。

- `base` 和 `w1` 到 `w4` 是形状相同的连续 NumPy `<u2` 矩阵，保留 BF16 位模式。形状限制、旁路索引和字节布局见下文。仅离线过程需要原始分离码流。一次调用只读取一份基座和选中变体的主码与旁路值。
- `ids=[0]` 直接读取每个 2,816 B 权重块前 768 B 的 Direct12 主码，按需读取基座旁路，不加载变体主码和旁路。计量时 `base_only.weight_bytes == bank.sizes[0]`，常驻量仍为 `bank.size`。基座和变体可以继续共用这个缓冲区。
- 每个输入为当前 CUDA 设备上连续的 BF16 `[M_i,D]` 张量，每个槽位只出现一次，`1 ≤ M_i ≤ 8`。共享内存路径的输入须 16 字节对齐，其他输入及输出须 4 字节对齐。可传入 `out=[...]`，每个输出形状为 `[M_i,N]`，不可与其他输出、输入或权重重叠。槽位和行数固定时可以原地更新输入，在同一 CUDA 流上回放。捕获前先调用一次，保留命令及其缓冲区至执行结束。行数或槽位改变时重新准备命令，权重无需转换。
- [selective.py](decode/selective.py) 只对指针描述符排序。每个变体的指针从联合缓冲区首地址偏移 `768 + 512 × (id−1)` 字节。相邻 16×32 权重块相距 2,816 字节。[selective.cu](decode/selective.cu) 在寄存器里恢复一次基座片段，先算基座输出，再恢复各个变体。五模型在基座 5–8 行、其他各 1 行时对 Gate/Up 和 O 有专门路径，其余五模型用例调用同缓冲区的 v8。计时表的 `route` 逐投影标出真实路径。
- 分派由 K、投影形状和输入行数决定。最大行数向上取整到 `H ∈ {1,2,4,8}`。双路单行 Gate/Up 用 8 个 warp 分段点积并直读 X。其余双至四路 Gate/Up 用 20 或 23 个 warp 并行生成不同输出，必要时分段搬入 X。O、QKV、Down 按 D 切分，部分和在同一个线程块内按固定顺序用 FP32 归约。长短混合时，O 可为短输入只留一行共享空间。线上全局工作区 `cmd.scratch` 为零或 `2 × K × H × D` 字节，只用于重排当前请求的输入，时间已计入图回放。

### 四变体联合布局

[联合布局](codec/layout.cu)的每个 16×32 权重块由 512 B 基座低字节、256 B 基座高位和 4×512 B U8S 主码组成。旁路原值接在主码区后，指针改为与 lane 相关的相对索引。联合缓冲的字节数等于一份基座加四份差分。预读下一个块的同时恢复当前块，基座片段只解一次，变体在寄存器内按 ULP 恢复后执行 BF16 MMA、FP32 累加。

权重 `[N,D]` 支持 `D=4096` 且 `N` 为 16 的正整数倍，也支持 `[4096,12288]` 和 `[4096,14336]`。每个模型独立输入 1 至 8 行，基座可同时有请求。联合缓冲须小于 2 GiB，保证 28 位索引可寻址。离线转换完成后即可释放中间码流。

### 对照和离线测量

| 用途 | 调用 |
| --- | --- |
| 固定四变体路径，可附带基座 | `bank.prepare_full(xs, ids=ids)` |
| BF16 性能基准 | `engine.dense(weights, xs, cublas=True)` |
| 同序 Dense MMA 逐位参考 | `from baselines.reference import dense_reference` 后调用 `dense_reference(engine, weights, xs, cmd.parts)` |
| 独立 Direct12 消融 | `engine.pack_independent(base, [w1, w2, w3, w4])` |
| 上游 ZipServ | `python3 -B -m benchmarks.bench --methods zip` |

独立 Direct12 需要单独打包。其 `independent.select([-1, 1]).prepare_decode([x0, x2])` 使用基座和第二个变体，`-1` 代表基座，目标下标从 0 开始。Dense MMA 与融合算子按同一顺序归约，cuBLAS 另与 FP32 参考计算误差。

需要分开计量打包和联合布局转换时，先调用 `streams = engine.pack_streams(base, [w1, w2, w3, w4])`，再调用 `bank = streams.joint()`。在线执行只需保留 `bank` 和准备好的命令。

## 真实权重测试

以下 Bash 命令从父仓库根目录执行。模型版本由 [models.json](../compression/models.json) 固定。示例仅取 Qwen3 第 18 层的 O 投影。已有本地权重分片时，可在 `fetch` 加 `--weights /path/to/checkpoints`。

```bash
set -euo pipefail
src="$PWD/graftserve-code/kernels"
ref="$PWD/results/decode"
run=$(mktemp -d)
cd "$run"
export PYTHONPATH="$src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cp "$ref/slices.json" .
make -j3 -C "$src" BUILD="$run/build"
python3 -B -m benchmarks.layers fetch slices.json --cache weights --family qwen3 --layer 18 --group o

python3 -Bu -m benchmarks.subset_bench --families qwen3 --projections o \
  --k 1 2 3 4 5 --rows 1 8 --controls --out subset/results.jsonl
python3 -B -m benchmarks.subset_report --reference "$ref" --out tables controls=subset/results.jsonl

python3 -Bu -m benchmarks.bench --family qwen3 --projection o --controls \
  --cases 1234:1 01234:1,2,4,8,1 --out joint/qwen3.jsonl
python3 -B -m benchmarks.joint_report --reference "$ref" --out fixed --controls joint

python3 -Bu -m benchmarks.launch_modes --families qwen3 --projections o \
  --cases 0:1 02:4 --out eager/test.jsonl
python3 -B -m benchmarks.launch_modes --report "$ref" eager/launch.csv eager/test.jsonl
```

- `--controls` 增加独立 Direct12，Subset 的五模型用例还会测固定 Joint。默认计时为预热后的 CUDA Graph 回放。直接提交和图回放用 [launch_modes.py](benchmarks/launch_modes.py) 分开计分。
- 测试两族全套切片时，去掉 `fetch` 的层、模型族和投影筛选。Subset 可用 `--rotate` 轮换中、首、末层，用 `--stack` 在一张图内执行四个独立投影。真实模型服务还需计入注意力、激活和调度。
- 用 `python3 -B -m benchmarks.rates slices.json weights rates.csv --include-roots` 重建完整切片的 CPU 码流尺寸。全层核对用 `python3 -B -m benchmarks.linear --weights /path/to/checkpoints --output rates.csv`。把新表和 `slices.json` 放在同一目录后可作为 `--reference`。报告也可直接使用父仓库既有的宽表及 `r12/placements.csv`。
- 算子逻辑读写量为活跃权重码流字节加上 BF16 输入和输出字节。硬件读写使用单独的 Nsight Compute 测量，保留各命令的全部 NVTX 区间。

```bash
mkdir profile
ncu --nvtx --profile-from-start off --cache-control none --clock-control none \
  --print-nvtx-rename kernel --page raw --csv --print-units base \
  --metrics "$(python3 -B -m benchmarks.counters)" --log-file profile/results.csv \
  python3 -Bu -m benchmarks.subset_bench --families qwen3 --projections o \
  --k 1 2 --rows 1 8 --counters --out profile/results.jsonl
python3 -B -m benchmarks.subset_report --reference "$ref" --out hardware profile=profile/results.jsonl
```

## ZipServ 对照

使用 [xxyux/ZipServ](https://github.com/xxyux/ZipServ/tree/f69cea959005222bed64fc847bc3fcdcca32a904) 的固定版本。适配文件写入构建目录。上游按 token 档位缓存启动参数，因此不同层和投影分进程运行。小于 8 行的输入补至 8 行，计时包含补行复制。

```bash
make -C "$src" BUILD="$run/build" ZIP=/path/to/ZipServ zipserv zip-cpu
python3 -B -m benchmarks.layers fetch slices.json --cache weights --family qwen3 --layer 18 --group gate_up
python3 -Bu -m benchmarks.bench --methods zip --projection gate_up \
  --cases 1234:1 1234:8 --out zip/qwen3.jsonl
```

## 历史实验

清理前的打包器、分离布局、早期 CUDA 实现、参数扫描和诊断工具保存在本仓库 `decompress-kernel` 分支的 `20f335e`。用 `git show decompress-kernel:kernels/README.md` 查看当时的复现命令。更早的联合布局 v7 硬件表用对应 v7 归档中的校验脚本。
