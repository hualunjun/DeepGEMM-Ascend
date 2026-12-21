# 验证记录

- 验证机默认 GCC 12 缺少标准库 format。隔离验证目录复用该机已有的 fmt 转接头，仅在该副本将 csrc/utils/format.hpp、csrc/jit_kernels/gemm_config.hpp 的 formatter 特化放入 fmt 命名空间，并限定 std 类型名。仓库保留原 C++20 依赖。CANN 9.3 JIT 使用仓库设备头。
- CANN 的 Reg::Cast 使用引用模板参数。将函数内 trait 改为 static constexpr 后，JIT 编译通过。缩放和取整合并在一个 VF 中。
- pytest 在首次建立设备上下文之前查询架构会触发 ACL 107002。先绑定当前可见设备，再查询架构。
- 设计评审提出 3 号信号跨阶段复用风险。进入全局交接前先做本地 PIPE_ALL，阶段交接使用独立的 6 号信号。
