# IndexerPrologueQw 仿真回放

在装有 CANN 9.3 和 Ascend950DT CA 模型的环境中加载 DeepGEMM JIT 生成的 `kernel.o`。每次运行启动 32 个混合核，并记录指定核的指令和流水线事件。此回放可在没有物理卡的容器中执行。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash scripts/profiling/indexer_prologue_qw/simulate.sh "$ELF" 96 0 /tmp/ipqw-t96-q
bash scripts/profiling/indexer_prologue_qw/simulate.sh "$ELF" 96 16 /tmp/ipqw-t96-w
bash scripts/profiling/indexer_prologue_qw/simulate.sh "$ELF" 4096 0 /tmp/ipqw-t4096
```

将 `ELF` 设为当前算子实际加载的 JIT ELF 绝对路径，每次使用新的输出目录。T=96 的核 0 执行 Q，核 16 执行 W。T=4096 的核 0 覆盖 Q 和 W 两个阶段。脚本记录 ELF 和回放程序的 SHA256，保存 `record.log`、`report.log`、原始记录和 `report/`。

输入使用全 1 的 BF16 和 FP8 权重及激活、单位 E8M0 尺度、单位旋转、W 缩放因子 1/32。回放逐元素校验输出的 Q 字节 0x66、Q 尺度字节 135 和 FP32 W 值 160。该输入适合检查完整执行和指令调度。原仓的随机数值、物理布局与尾部行测试见[精度测试](../../../tests/test_indexer_prologue_qw.py)。

实板性能对比使用 [msprof 基准](../../../tests/bench_indexer_prologue_qw.py) 的 `Task Duration(us)`。
