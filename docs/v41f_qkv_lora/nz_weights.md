# V41F QKV LoRA 的 FP8 NZ 权重

`deep_gemm.experimental.v41f_qkv_lora` 按每个权重张量的实际存储格式选择 JIT 内核。原有 ND 调用保持不变。更新代码后需要重新构建 Python 扩展，主机端负责识别格式和检查物理尺寸。

## 在加载权重时转换

```python
import deep_gemm
import torch_npu


def to_nz(pair):
    weight, mx_scale = pair
    return torch_npu.npu_format_cast(weight, 29), mx_scale


# case 是现有 ND 调用使用的关键字参数字典。
case["qkv_weight"] = to_nz(case["qkv_weight"])
case["q_b_weight"] = to_nz(case["q_b_weight"])

# 在图捕获前用实际布局预热。后续 Decode 复用同一份权重。
deep_gemm.experimental.v41f_qkv_lora(**case)
```

两组权重可分别选择 ND 或原生 `FRACTAL_NZ`，也可以仅执行其中一次转换。格式 29 保留二维逻辑形状。FP8 数据的物理排列为 `[K/32, N/16, 16, 32]`。

| 参数 | FP8 E4M3FN 逻辑形状 | int16 MX 尺度形状 |
|---|---|---|
| `qkv_weight` | [1792, 5120] | [1792, 80] |
| `q_b_weight` | [32768, 1280] 或 [36864, 1280] | [32768, 20] 或 [36864, 20] |

- 保持尺度为原来的列主序布局，步长为 `(1, N)`。输入激活、位置编码、Q 输出和 KV 缓存的布局均不变。
- 对完整的权重矩阵调用格式转换。切分模型时先在 ND 上完成分片，再分别转 NZ。入口会拒绝有存储偏移或物理行距不符的 NZ 视图。
- 权重更新后需同步更新对应的 NZ 数据和尺度。图回放使用捕获时绑定的地址。更换布局或地址后需重新捕获。
- 比较不同布局时，固定权重和大工作集轮换的缓存命中情况不同。优先按实际部署的权重复用方式选择，并计入转换成本。

## 复测

在具备 32 个 Cube 核的目标 NPU 上，使用已构建的本仓扩展运行以下命令。

```bash
python tests/experimental/test_v41f_qkv_lora_nz.py
python tests/experimental/bench_v41f_qkv_lora_nz.py --m 96 --passes 6 --samples 48 --csv nz.csv
```

精度测试先用独立计算验证 ND 输出，再将三种含 NZ 的组合与 ND 的 Q 和整个 KV 缓存逐字节比较。测试还覆盖图回放、尾块、多批次分块及非法物理视图。

CSV 中的 `layout` 依次表示降维、升维权重。各轮按正序和逆序交替测量四种布局。`kernel_us` 为预先转换权重后的设备任务时间，取各轮均值的中位数。固定模式在一轮内重复使用一对权重，轮换模式遍历 24 对同值、不同地址的权重。保留完整 KV 写入。

`pack_us` 为对应权重各自转换耗时中位数之和。`resident_stream_us` 与 `repack_stream_us` 使用 NPU 事件，分别计时固定权重直接调用和每次都转换两组权重再调用。流上的调度空隙会计入事件时间，应在相同计时口径下比较。
