# index_prolog_mqa_logits_topk

- Ascend950DT_9582 / dav-3510，复杂度 complex，harness.review=auto，test_gate=off。
- [x] 独立工作区和原有 pybind / JIT 入口核对。
- [x] 定义与设计评审。
- [x] 实现、精度和回归验证。
- [x] 干净重建及性能验证。

## 评审记录

- 数学与语义复核覆盖相对位置、BF16 逐头累加、空行及候选同分规则。
- 已核对 UB 上界、跨核同步和 Reg API。四行调度分支同样完成静态复核。
- 按仓库配置跳过额外黑白盒测试门禁。

## 验收

- 全新主机构建与设备 JIT 缓存上，23 个算子测试和 1 个计时脚本测试通过。14 项原接口回归通过，未运行需外部 DeepSelect 的对照测试。
- 8 组各 30 对测量，每对均验证任务顺序和设备流，归档回放与原始汇总一致。性能结果见 [README](README.md)。
