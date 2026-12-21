# Index Q/W 与稀疏 MQA TopK

2026-12-15，基于 DeepGemm-Ascend 7fd57a4。目标 a5_16_200 的 Ascend950DT，dav-3510。复杂度 complex，harness.review=auto，harness.test_gate=off，按配置跳过额外黑白盒门禁。采用仓库原生 pybind 扩展及 JIT 结构，与 index_prolog 一致。

- [x] 新入口与 pybind 注册已构建，保留原 QW 和稀疏接口。
- [x] 数学与语义复核完成，明确逐头 BF16 舍入、压缩列、同分与补位。
- [x] 设计、存储和同步复核完成，UB 峰值 242176 B，交接前排空旧信号。
- [x] CPU 参考、原算子串联、非法输入、meta 编译和 msprof 配对用例已补齐。
- [x] 实现与 Reg API 复核完成，使用原有 UB 地址和同步封装。
- [x] 2026-12-16 完成扩展强制重建和独立 JIT 缓存回归，50 项通过。不同核数与缩放另核对 80 组。
- [x] 两批计时均完成，已记录[测量结果及限制](verification_950dt.md)。六种规模均有增益，尚未达到 1.5×。
