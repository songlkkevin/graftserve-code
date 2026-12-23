# graftserve-code

[压缩评测](compression/README.md)包含三种无损差分编码、模型清单、两两评测与选根比较。

[Decode 融合投影](kernels/README.md)使用共享 Direct12 基座和四份 U8S 差分，覆盖仅基座、基座加任意变体子集和固定四变体。保留 cuBLAS BF16、同序 Dense MMA、独立 Direct12 和可选 ZipServ 对照。早期在线算子与复现工具保存在 `decompress-kernel` 分支。
