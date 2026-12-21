# 分页 QW 与稀疏 TopK 验证状态

2026-12-16。基线 a45e8fe，目标 Ascend950DT_9582，dav-3510。按项目配置采用 complex、harness.review=auto、harness.test_gate=off。沿用仓库的 Pybind 与设备 JIT 结构。跳过额外黑白盒门禁。

- [x] 复用原 QW 校验和分页 Sparse MQA 的元数据及快照管理。
- [x] 数学、语义、存储、信号和 Reg API 已复核，补充页间距与带符号零排序规则。
- [x] 新增入口使用原有 BF16 写回，分页 FIRST 和 REUSE 共用计算主体。降低动态 UB 后重新核对 8 头写回地址及同步。
- [x] 11 项设备及接口用例通过，使用独立对象目录和新 JIT 缓存完成 39 项回归。
- [x] 5、6 号卡三批 [msprof 配对结果](verification_950dt.md) 已按 FIRST、REUSE 和两个请求分组复核。独立算子测量，未接入整模。
