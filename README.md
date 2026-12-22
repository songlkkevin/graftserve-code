# graftserve-code

[压缩评测](compression/README.md)包含三种无损差分编码、模型清单、两两评测与选根比较。

[Decode 融合投影](kernels/README.md)当前使用共享 Direct12 基座和 U8S 差分。包含 CPU 打包、H20 融合算子、自动选参、逐位校验和计时复现，另保留 rANS 与 ZipServ 对照。
