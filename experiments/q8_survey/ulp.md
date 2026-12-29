# 有序 BF16 差分和按基座指数选后缀

只在 sgpu03 CPU 运行。每次处理一个模型，最多八个线程。模型计分范围为 Qwen3-8B 的 36 层 × QKV、O、Gate/Up、Down 共 144 个投影，每个模型有 6,945,767,424 个线性权重。以官方 Qwen3-8B 为参考，计差分流，不含共享基座。旧的 Qwen3 Guard 只用于交叉验证。

## 复现

在包含 `survey_io.py` 的远端调查目录中建立子目录 `ulp/`，放入 `ulp.cpp`、`ulp.py`、`ulp_batch.sh` 和项目的 `compression/t2.hpp`。历史 Guard 交叉验证另需旧实验的 `ulp.csv` 和 `c4plane.csv`，复算本次十份样本无需这两份对照。在此子目录执行以下命令。

```bash
export PYTHONPATH=.. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -shared -fPIC ulp.cpp -o libulp.so
python3 -B ulp.py --self-test
timeout 3h bash ulp_batch.sh
python3 -B ulp.py --summarize s{01..10} --dest out
```

`ulp_batch.sh` 每 15 秒检查基座及下一个目标的就绪标志。也可以用 `python3 -B ulp.py --measure s01` 单独重跑。脚本在每个模型子目录逐投影缓存直方图和计费记录，完整码流只在内存保留到回读通过。汇总命令只依赖这些缓存和 NumPy。

## 口径

- BF16 原始位模式按 `t2.hpp` 映射为单调编号。绝对 ULP 是目标与基座两个编号的直接距离，`zero`、`gt*`、`sign_flip` 均为元素数，正零和负零编码不同。编码用模 65536 的有向编号差经 ZigZag 得到符号 z。分位数取经验累积分布首次达到指定比例的位置。
- `entropy` 统计 z 的零阶熵，`entropy_lo` 和 `entropy_hi` 分别统计其低、高字节的边缘熵。`entropy_exp16` 以基座指数为条件，BF16 的 8 位有偏指数截到 110 至 125 共 16 档。所有熵先逐投影计算，再按权重数加权。其余分位数由原始直方图合并后计算。
- `c4_bytes` 和 `plane_bytes` 用原始 BFX1 和 `pair_delta/c4plane.cpp` 的精确计费公式，均按 16×16 执行，包括例外位置、目录、补齐和各自格式的头尾。四组位宽按照 (0,4)、(0,8)、(2,6)、(4,8) 顺序逐投影选档。原版和分离版在本次新样本只计算长度。Guard 的 144 个投影与已有实包逐一核对，档位、扩展数、例外数、超过 32 个例外的块数及两种格式长度均一致。
- `packed_bytes` 是本次实包长度。对每个基座指数档，将从 0 起的 z 划为若干连续区间，每段长度为 2 的幂。每个权重都有定长主码，指定区间和 0–10 位后缀长度，另留主码表示完整 16 位 z。动态规划在截止值不超过 1024、区间数不超过 2^w−1 的范围内最大化省下的后缀位数。逐投影比较 w=1–6，选择主码、后缀和表合计最小者，选择阶段忽略逐块补齐。即使差分跨符号或超出 1023 也能完整表示。
- 新格式写入 128 B 矩阵头、16 张各 2^w 个 32 位表项的码表、固定地址主码和 32 位块偏移（含终点）。一个 16×32 块内按两个 MMA 片段、32 个 lane、每 lane 八个值排列，后缀流逐块补齐到 4 B，矩阵尾留 128 B 读保护，主区段和总长度按 128 B 对齐。CPU 回读只用序列化字段和基座解码，再与目标逐位比较。以基座指数查表及定位变长后缀都有数据依赖，尚未验证 GPU 吞吐或时延。

## 结果表

`ulp_matrices.csv`、`ulp_groups.csv`、`ulp_models.csv` 分别按投影、模型内投影类型和完整模型汇总，`all` 是合计。`tag_width` 为逐投影主码位宽或其加权均值。`side_start` 为后缀前的字节数，`suffix_bits` 是后缀净位数，`side_bytes` 已含逐块补齐，`side_bytes_p*` 为每个 512 权重块的后缀字节数分位，`side_over512` 是后缀超过 512 B 的块数。码率一律用 8 × 总字节 / 总权重。

`ulp_tiles.csv` 对真实 16×16 和 16×32 片段分别给出事件数分布。事件为差分零、距离大于 7/31/127、变号或 C4 例外。每行各分位值是单块的事件个数。`empty`、`full` 和 `gt32` 分别为事件数等于 0、等于块大小和超过 32 的块数。`dispersion` 衡量局部聚集，对投影 m 使用其自身事件率 pₘ，块大小为 B，事件数为 x。分子为所有块的 (x−Bpₘ)² 之和，分母为所有块的 Bpₘ(1−pₘ) 之和。分母为零则留空。约等于 1 时与投影内部独立伯努利采样的方差接近，大于 1 表示波动更大。该比值消除了投影间均值差异，仍可能包含通道或行列异质性。

## 固定格式，比较三种变换

`prefix_extra.py` 使用同一份 `ulp.cpp`，只替换符号映射和逆映射。默认的 0 为有序编号模减再 ZigZag，1 为 BF16 原始 16 位模式模减再 ZigZag，2 为直接按位异或。两种减法方向均为目标减基座。三者共用 16 档基座指数、候选主码宽度、区间优化、MMA 顺序、完整后缀区、字节对齐、逐位回读和计费规则。每种输入独立拟合码表和位宽，矩阵头预留字标记变换，无额外字节。这里的 XOR 直接输入整字，和拆字节、换熵编码器的方案分开比较。此结论仅针对这一种固定主码格式。

在 `ulp/` 同级创建 `prefix_extra/`，放入 `ulp.cpp`、`ulp.py`、`t2.hpp`、`prefix_extra.py`、`prefix_batch.sh`。在该目录执行以下命令。交叉验证用到 `../ulp/test/00_qkv.npz`。两种新增变换依次处理每个投影，最多八个 CPU 线程。

```bash
export PYTHONPATH=.. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for t in 0 1 2; do
    g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -shared -fPIC \
        -DPREFIX_TRANSFORM="$t" ulp.cpp -o "prefix_$t.so"
done
python3 -B prefix_extra.py --self-test
# 如果已有 Guard 权重和 ../ulp/test/ 下的缓存，追加 --guard 对比第一个投影
timeout 3h bash prefix_batch.sh
python3 -B prefix_extra.py --summarize s{01..10} --dest out
```

`prefix_matrices.csv` 按 `model,layer,group,elements` 与 `ulp_matrices.csv` 对齐。`prefix_models.csv` 给出模型和总体汇总。新增列用 `raw_` 和 `xor_` 区分两条对照，`bytes` 和 `bpw` 分别对应 T2 表的 `packed_bytes`、`packed_bpw`。其余后缀和 T2 表含义相同。`escapes` 统计显式 16 位 z 的数目，含选择区间之外的全部值，`side_over512` 统计补齐后侧流超过 512 B 的 16×32 块数，均包含在实际字节内。
