# 在一张 H20 上看清 vLLM 的 Prefill 与 Decode

目标是找出 BF16 推理每一步发射的 kernel，区分 Linear、Attention、其他算子与主机调度，然后挑出值得优化的矩阵形状。这里测单模型，模型并发数始终是 1。批量 B 表示同一模型的序列数。

## 给 WorkBuddy 的第一轮任务

在服务器上选一张已分配、空闲的 H20。沿用平台给出的 `CUDA_VISIBLE_DEVICES`，不要抢用其他任务的卡。使用已有的 CUDA PyTorch、vLLM V1 和支持 Qwen3 的 Transformers 环境。脚本按 vLLM V1 的同步 `LLMEngine.step()` 接口编写，建议使用 v0.13 或更高版本。先记录环境和失败日志，再决定是否需要换版本。

克隆到新目录，或在 GitHub 下载本分支的 ZIP 并进入解压目录。后者直接执行最后一行。

```bash
git clone --depth 1 --branch codex/h20-vllm-profile https://github.com/songlkkevin/graftserve-code.git h20-profile
cd h20-profile
bash tools/h20.sh pilot --dummy-qwen3
```

如果有完整的 Qwen3-8B 权重目录，优先将上面的 `--dummy-qwen3` 换成 `--model /实际路径/Qwen3-8B`。目录应包含匹配的 config.json、权重和分片索引。只在网络和缓存允许时使用 Hub ID。随机权重模式会在本地生成 Qwen3-8B 配置，关掉 Hub 联网，使用 vLLM 的 dummy loader。两种模式都用可复现的随机 token ID，跳过分词。随机权重适合观察稠密计算的形状和启动序列，不能用于精度、压缩或真实权重性能结论。[配置来源](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) · [vLLM 加载选项](https://docs.vllm.ai/en/stable/cli/bench/latency/)

首次运行只做 pilot。让 WorkBuddy 报告退出码、GPU、vLLM 和 PyTorch 版本、Attention 后端、两阶段的耗时和前五个 kernel，以及最后的 `Download` 路径和 SHA-256。失败时保留日志，先不要启动批量扫描。全程不向服务器写入 GitHub 凭证，平台端不推送任何文件。

脚本支持单独运行，也可以在已有父仓库内把额外下载的分支解压到 `gpu-runs/h20-profile/`，然后运行下列 WorkBuddy 命令。此时父仓库负责打包，实际采集代码以包内 `results/environment.txt` 中的两个脚本哈希为准。

```text
/gpu-run bash gpu-runs/h20-profile/tools/h20.sh pilot --dummy-qwen3
```

## 读懂输出

Pilot 在 eager 模式跑 B=1、输入长度 S=512。关掉前缀缓存、异步调度和多进程 EngineCore，采用单卡 BF16、贪心采样与固定输出长度。默认 GPU 显存预算为 60%，可通过 `--gpu-memory-utilization` 修改。预热两批后，先在未开启 profiler 的情况下计时五批，最后另跑一批抓取两份 PyTorch trace。

一次 Prefill 完整处理 S 个 token 并采样首个输出，随后八次 Decode 各追加一个 token，共输出九个。脚本检查每次 step 的请求数和累计 token 数。遇到分块、抢占或版本差异而不满足时直接报错，不能把失败的窗口拿来比较。

| 包内文件 | 核对内容 |
| --- | --- |
| `run.txt`、`run.log`、`results/environment.txt`、`results/vllm-*/config.json` | 退出码、实际后端、卡和软件版本、运行参数、脚本哈希 |
| `wall_ms_per_step.json` | 每批的首轮 step 耗时、后续步骤合计除以步数，单位 ms。只在阶段边界同步，含引擎和主机开销，不含排队、分词、网络及请求提交 |
| `prefill-kernels.csv`、`decode-kernels.csv` | 按模块和完整 GPU kernel 名汇总，按总时长降序。先看 us_per_step，再看 calls 和 median_us |
| `*-scopes.csv` | 按模块统计关联到的 GPU kernel 时长。四组 Linear 可分别查看。通过同线程上的 CPU 发射范围和 CUDA correlation ID 关联，未匹配项保留为 unassigned |
| `*-launch.csv` | 主机端 CUDA Runtime / Driver 的发射 API 耗时，分层看待。二者可能嵌套，不能直接相加 |
| `prefill.json`、`decode.json` | PyTorch 的原始 Chrome trace。可用 Perfetto 检查顺序、stream、grid、block、调用关联及空隙 |

各表的 share_pct 分母是本表所有事件时长之和。多 stream 重叠、CPU 与 GPU 异步、采集开销都会使它偏离墙钟占比。一个 GPU kernel 名可能服务多个矩阵，一次 CUDA Graph replay 也能提交许多 kernel。自动编译模式不打逐模块标签，unassigned 属于预期现象。若 eager 也大量未匹配，请从时间线核对发射调用和输入形状，不按名字猜归属。[PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) · [vLLM CUDA Graph](https://docs.vllm.ai/en/stable/design/cuda_graphs/)

## 对照一层 Qwen3-8B

一次前向依次经过归一化、QKV、Q/K 归一化与 RoPE、KV 写入和 Attention、O、残差与归一化、Gate/Up、SiLU 乘法和 Down。实际融合会改变边界。全模型有 36 层，层外另有 embedding、最终归一化、LM head 和采样。[vLLM 的 Qwen3 定义](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3.py)

| 模块 | 输入宽度 → 输出宽度 | 单层 BF16 权重 |
| --- | ---: | ---: |
| qkv_proj | 4096 → 6144 | 48 MiB |
| o_proj | 4096 → 4096 | 32 MiB |
| gate_up_proj | 4096 → 24576 | 192 MiB |
| down_proj | 12288 → 4096 | 96 MiB |

四组投影每层 368 MiB，36 层合计 12.9375 GiB。理想情况下每步读一遍这些权重。真实 DRAM 读量要看计数器。每步约有 144 次逻辑投影调用，实际 GPU kernel 次数可能受融合、拆分与后端选择影响。

- **Prefill** 在无缓存、无分块的这组实验里有 M=B×S 行。同一块权重可用于多个输入行，GEMM 常利用 Tensor Core、共享内存和流水线。FlashAttention 类算法按块更新 softmax 统计量和输出，避免将完整注意力分数矩阵写回显存。[NVIDIA 矩阵乘法](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) · [FlashAttention](https://arxiv.org/abs/2205.14135)
- **Decode** 每条序列每步输入一个新 token，M=B。B=1 数学上是 GEMV，可能由小 M 的 GEMM 实现。长上下文下，Attention 还要扫描历史 KV。Qwen3-8B 每个历史 token 的 BF16 KV 有 36×2×8×128×2 = 147456 字节，跨层共 144 KiB。B=8、每条已有 4096 个 token 时，历史 KV 有 4.5 GiB。按页寻址和分块计算可以一起使用，部分实现会拆分 KV 再归并。[Flash-Decoding](https://pytorch.org/blog/flash-decoding/) · [后端选择](https://docs.vllm.ai/en/latest/design/attention_backends/)

### 读 kernel 源码时看哪里

对 Gate/Up 来说，输入是 M×4096，输出是 M×24576。若只算 BF16 输入和权重各读一遍、输出写一遍，算术强度在 M=1 时约为 1 FLOP/B，在 M=512 时约为 447 FLOP/B。权重相同，适合的线程分工随 M 变化。

- 小 M 实现可以让一个 block 负责几个输出通道，线程沿 4096 这一维向量化读取，在寄存器累加，先做 warp 内归约，再合并各 warp 的部分和。可以阅读 [vLLM 的小 M 实现示例](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py)。查看[分派代码](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/utils.py)和服务器 trace 才能确定它是否被选中。另一条常见路径是 PyTorch linear 调用 [cuBLAS 或 cuBLASLt](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/CUDABlas.cpp)。
- 大 M 实现通常让一个 block 计算一块二维输出，沿输入宽度逐块推进，让载入的一块权重服务多行输入。H20 属于 [Hopper](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html)。可参考 [FlashAttention-3](https://tridao.me/blog/2024/flash3/) 的 TMA 异步搬运、WGMMA 计算和 warp 分工。具体指令取决于所选实现。
- 用一个数量级例子校验结果。假定可持续读取 3 TB/s，192 MiB 的 Gate/Up 权重从显存读一次约需 67 微秒。这个带宽是假设值。对实机数据要核对权重是否分片、是否命中缓存以及是否有多个 kernel 参与。将权重字节数除以时间得到的是有效带宽，DRAM 实际流量请用 Nsight Compute 验证。

## 第二轮与后续定位

换成同一份真实权重，保证软件版本、GPU 和环境一致。以下命令按需单独执行。每次运行会单独打包。

```bash
MODEL=/实际路径/Qwen3-8B
bash tools/h20.sh pilot --model "$MODEL" --batch 1 --prompt-len 512
bash tools/h20.sh trace --model "$MODEL" --batch 1 --prompt-len 512
bash tools/h20.sh time  --model "$MODEL" --batch 1 --prompt-len 512
bash tools/h20.sh time  --model "$MODEL" --batch 8 --prompt-len 512
bash tools/h20.sh time  --model "$MODEL" --batch 1 --prompt-len 4096
```

1. pilot 提供 eager 归因。trace 允许 vLLM 自动编译和选图，检查日志和 cudaGraphLaunch 确认是否实际使用了图。两者仍为受控同步引擎。需要比较 eager 和自动路径的延迟时，在 time 的同一命令上加或去掉 `--eager`。
2. time 只计时，默认预热 5 批、记录 20 批，每批 32 次 Decode。B=1 和 B=8 固定 S 看权重复用，固定 B 改变 S 看历史 KV 的影响。挑差异明显的点再执行同参数 trace。改变 B 也会改变 Prefill 的总行数。固定 M 的额外对照可用 B=8、S=512 与 B=1、S=4096。
3. 如有 Nsight Systems，用下列命令将完整启动和预热排除在外。默认允许图执行，将各图节点展开。要获得逐模块 NVTX 标记可加 `--eager`。在 `cuda_gpu_kern_sum` 查看 GPU 时间，在 `cuda_api_sum` 查看主机调用。用 `cuda_kern_exec_sum` 区分发射、排队及执行，图模式可能缺少一对一映射。注意 Nsight 表头时间单位。[NVIDIA 报告说明](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) · [vLLM profiling](https://docs.vllm.ai/en/stable/contributing/profiling/)

```bash
bash tools/h20.sh nsys-decode  --model "$MODEL" --batch 1 --prompt-len 512
bash tools/h20.sh nsys-prefill --model "$MODEL" --batch 1 --prompt-len 512
```

4. 只有在 Gate/Up 确实是热点且可访问 GPU 性能计数器时，再执行下一行。它在 eager Decode 的第一个 `gs.gate_up_proj` 范围中采一个匹配 kernel，先确认命中的是目标矩阵乘。观察 DRAM 实际读字节、带宽利用率、SM 吞吐、寄存器开销和 occupancy。Nsight Compute 可能重放 kernel，计时结论取自上面的 time。若遇到 ERR_NVGPUCTRPERM，保留此前结果和错误日志即可。[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · [重放机制](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

```bash
bash tools/h20.sh ncu-gate --model "$MODEL" --batch 1 --prompt-len 512
```

## 手动带回

下载 `Download` 后面的 .tar.gz 到开发机父仓库的 `gpu-runs/`，单独运行时保留终端中的 SHA-256。只需传回一个包即可分析一轮。原始 trace、日志、SQLite 和 profiler 报告保留在本地，检查其中的文件路径和主机信息。正式归档时挑选脱敏参数、脚本版本、汇总 CSV 与结论，记录用的是真实还是随机权重。服务器无需 Git 写权限。
