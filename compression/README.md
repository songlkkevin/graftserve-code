# 同族 BF16 权重的无损差分

[清单](models.json)固定两族各五个模型的版本、分片长度和 SHA-256。每族独立编码 20 个有向模型对。反向重新测量，跳过自己到自己以及跨族配对。只输出一张 CSV，编码和还原均在 CPU 内存中进行。

## 从 GraftServe 主仓库复核

使用 Python 3.9+、NumPy。编译和单元测试需要 C++17。读取 OpenScholar 还需支持 `mmap=True, weights_only=True` 的 PyTorch。

```sh
src=graftserve-code/compression
python3 -B "$src/report.py" results/compression.csv
python3 -B -m unittest discover -s "$src"
```

[报表脚本](report.py)检查全部模型对和 BitX 的双向对称性。按整模型 bpw 还原差分字节数，每族遍历 5 个星形、500 棵多层分支树和 120 条有向链，分别选择四条边之和最小的方案。只计差分，相同大小的 BF16 根不影响排序。若根也独立压缩，需按候选根另加其实际字节数。

单目标恢复另算。固定参考 A、目标 C，枚举中间模型 B，检查 `D(A,B) + D(B,C) − D(A,C)`。如果所有结果都为正，任意多跳路径都可逐段缩短，直到只剩直连。这项比较假设没有可复用的中间权重。

## 从权重重新测量

按清单中的短名把分片放在 `$weights/<模型名>/`。[评测脚本](benchmark.py)逐族校验所有权重并以内存映射读取。并行度按可用内存调整，原实验在 1 TiB 内存机器上使用 64 个线程。

```sh
src=graftserve-code/compression
weights="$HOME/mfs/zipllm-gksm-20261203/weights"
out=$(mktemp -d)
c++ -O3 -std=c++17 -fPIC -shared "$src/codec.cpp" -o "$out/codec.so"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B "$src/benchmark.py" --weights "$weights" --library "$out/codec.so" \
  --workers 8 --output "$out/compression.csv"
cmp results/compression.csv "$out/compression.csv"
```

## 读表和计费

`reference` 是已持有的权重，`target` 是要恢复的权重。各列为 `8 × 编码字节数 / 权重元素数`，越小越好。相对 BF16 的压缩倍数为 `16 / bpw`。`linear` 覆盖每层 Q/K/V/O、Gate/Up/Down，`whole` 还包括词嵌入、输出头和按 BF16 原样存放的归一化向量。

| [编码](codec.cpp) | 变换与计费 |
|---|---|
| `t2_ans` | 将 BF16 位模式映射到单调整数，目标减参考后按 16 位取模，再做 ZigZag。高、低字节分别编码。 |
| `t2_c4` | 对同一 T2 码按矩阵选取双档位宽 (0,4)、(0,8)、(2,6) 或 (4,8)。每 256 个权重一块，实际计入矩阵头、偏移目录、位图、异常计数、异常位置和原值、字节补齐。 |
| `bitx_ans` | 按 [BitX](https://github.com/ds2-lab/ZipLLM/blob/612924f36f0723a048211e6abe228258a08de0f8/src/bitx/bitx_bytes.rs) 将异或结果拆成指数与符号加尾数两路，使用与 T2 相同的熵编码。 |

两种 ANS 都用 rANS-64。每矩阵每路计 8 KiB 查表开销，每 32,768 个权重计 64 个 32 位状态、一个 32 位偏移及实际输出的 16 位码字。尾部按原字节计。逐符号校验解码、状态和流边界，再检查 BF16 位模式。C4 的普通值各档定长，块总长度随档位和异常值数量变化。
