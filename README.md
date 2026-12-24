# graftserve-code

[压缩评测](compression/README.md)包含三种无损差分编码、模型清单、两两评测与选根比较。

[Decode 融合投影](kernels/README.md)通过 `Engine.pack` 将 Direct12 基座和四份 U8S 差分放入同一缓冲区。调用 [`bank.prepare_decode`](kernels/decode/dispatch.py) 即可执行仅基座、基座加任意变体子集或固定四变体的投影。保留 cuBLAS BF16、同序 Dense MMA、独立 Direct12 和可选 ZipServ 对照。早期在线算子与复现工具保存在 `decompress-kernel` 分支。
