# Qwen3-8B 的 Direct12 基座与 C 差分

这是实验用的打包器和融合 Decode 算子。现有 `kernels/` 的服务入口保持不变。以下命令从 `graftserve-code` 根目录运行。

## 两条执行路径

|请求|构建选项|打包与解码|
|---|---|---|
|基座和一个 FT|`compact`|[flat.cpp](direct12/flat.cpp) 和 [compact.cuh](direct12/compact.cuh) 按矩阵选择 8 位或 9 位成对索引，容量不足时退回 U8S。|
|2–4 个 FT，基座请求可选|`mapped-c`|[mapped.cpp](direct12/mapped.cpp) 和 [group_c.cu](direct12/group_c.cu) 使用 [单表路径](direct12/mapped_fast.cuh)，容量不足时保留 [原始 C](c/codec.cpp)。|

多 FT 入口是 [Bank.direct12_c](multi/bank_multi.py)。每个投影打包一份基座和四份差分。调用 `bank.prepare_decode(xs, ids=ids)` 时，0 表示基座，1–4 表示固定的 FT 槽。切换活跃子集仅更换描述符。未请求基座输出时仍需读取基座。单 FT 和多 FT 构建有各自的打包和回退规则。

## CPU 校验

需要 C++17、Python 3 和 NumPy。使用合成权重，覆盖逐位回读、修正容量边界和活跃子集。输出写入临时目录。

```bash
set -e
D=experiments/q8_gpu/direct12
M=experiments/q8_gpu/multi
P=experiments/pair_delta
export PYTHONPATH="$PWD/kernels:$PWD/$P:$PWD/experiments/qscale:$PWD/experiments/q8_survey:$PWD/$D:$PWD/$M"
T=$(mktemp -d)
c++ -std=c++17 -O2 -I"$P" -fPIC -shared experiments/q8_gpu/c/codec.cpp -o "$T/codec.so"
python3 -B experiments/q8_gpu/c/check.py "$T/codec.so"
c++ -std=c++17 -O2 -I"$P" "$D/flat.cpp" "$D/test_flat.cpp" -o "$T/flat"
"$T/flat"
c++ -std=c++17 -O2 -I"$P" "$D/test_mapped.cpp" -o "$T/mapped"
"$T/mapped"
c++ -std=c++17 -O2 -I"$P" -DGS_MAPPED_EXTRA=0 -DGS_MAPPED_BALANCED "$D/test_mapped.cpp" -o "$T/expanded"
"$T/expanded"
python3 -B "$D/test_directory.py"
python3 -B "$D/test_fragments.py"
python3 -B "$D/test_subsets.py"
python3 -B "$M/test_multi.py"
```

## H20 构建与验证

在有 CUDA、cuBLAS、PyTorch 和 GNU 命令行工具的 Linux 环境中执行。每次使用新的输出目录。以下示例沿用上面的 `D`、`M`、`P` 和 `PYTHONPATH`。

```bash
make -C kernels BUILD="$PWD/build" "$PWD/build/pack.so" "$PWD/build/decode.so"
c++ -std=c++17 -O3 -I"$P" -shared -fPIC experiments/q8_gpu/c/codec.cpp -o experiments/q8_gpu/c/codec.so
mkdir -p g109/build
c++ -std=c++17 -O3 -Ikernels -I"$P" -shared -fPIC "$P/codec.cpp" -o g109/build/native.so
bash "$D/pair_tiles.sh" single-build compact
bash "$D/pair_tiles.sh" multi-build mapped-c
CUDA_VISIBLE_DEVICES="" python3 -B "$D/check_compact.py" single-build/gpu.so
CUDA_VISIBLE_DEVICES="" python3 -B "$D/check_subsets.py" multi-build/gpu.so --mapped-c
```

默认多 FT 采用标签 208、209、211。构建前设置 `GS_MAPPED_EXTRA=0` 可启用扩展修正区 213 和 215，另设 `GS_MAPPED_BALANCED=1` 启用 [共享内存槽位分配](direct12/mapped_banks.hpp)。改变打包配置后需重新生成对应的矩阵清单。

真实权重测试还需准备本地权重切片、`slices.json` 和 `abc_slices.json`。单 FT 的 [验证脚本](direct12/validate_fragments.sh) 还读取 `fullidx.json`。多 FT 的 [验证脚本](direct12/validate_subsets.sh) 还读取 `cd12manifest.json`。这些外部数据和历史跑分未随源码提交。

在准备好样本的 H20 容器中，仅测试常规组 S02、S04、S06、S07 时，指定空闲设备编号 `CARD`，使用以下命令。脚本会独立构建并检查输入摘要。

```bash
bash "$D/validate_subsets.sh" ordinary-run "${CARD:?}" build mapped-c
bash "$D/validate_subsets.sh" ordinary-run "$CARD" ordinary mapped-c
```

[计时入口](multi/bench_multi.py) 默认覆盖全部 2–4 个 FT 子集，分别测有、无基座请求的情况。比较四投影连续计时时取 `span`。共享基座只计一次，cuBLAS 只计算有请求的模型。旧实验中的其他编码选项不在这次 C 方案的提交范围内。
