"""Mega Gate 精度泛化测试：200 条随机用例。

Part A（100 条）：只泛化 bs，其余固定为 IQuest-Q1 配置
                  （E=256, topk=8, K=3072, scoring=softmax, scaling=1.0）。
Part B（100 条）：随机泛化 E / topk / K / scoring / scaling / bias / mask /
                  physical_map / ep_rank / shared / bs（**不含 sink**）。

判定口径（tie-aware，与 fp32 参考对比）：
  · 索引集合一致；并列导致的换位，只要被换掉的 logit 差距 <= 1e-4 即视为通过；
  · 输出权重 == 用「输出索引」从参考 score 里 gather 出来的权重，因此天然免疫并列换位；
  · softmax 模式下 Σ权重 == scaling × (1 − sink_p)，normalize 模式下 == scaling；
  · mask 行输出 idx=-1 / w=0；shared 槽位 id == E+i 且权重 1.0（仅在 normalize 组合）；
  · 每 10 条抽 1 条做 5 次确定性检查。

用法：
  python3 mega_gate_precision_200.py              # 跑全部 200 条
  python3 mega_gate_precision_200.py A            # 只跑 Part A
  python3 mega_gate_precision_200.py B 50         # 只跑 Part B 的前 50 条
"""

import json
import random
import sys

import torch
import torch.nn.functional as F

import deep_gemm
from deep_gemm.testing.disable_fallback import disable_cpu_fallback

K_GRID = (128, 256, 512, 1024, 2048, 3072, 4096, 5120, 7168)
E_GRID = (4, 8, 16, 32, 64, 96, 128, 192, 256, 320, 384, 512)
TOPK_GRID = (1, 2, 4, 6, 8, 12, 16, 24, 32)
SCALING_GRID = (1.0, 0.5, 2.5, 3.0)
# 小批、非 128/256 整数倍、跨 wave 规模等各种边界
BS_EDGE = (1, 2, 3, 5, 7, 8, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129,
           191, 200, 255, 256, 257, 333, 383, 384, 511, 512, 513, 777, 1000, 1024,
           1025, 1536, 2047, 2048, 2049, 3000, 3072, 4095, 4096, 5000, 6000, 6144, 8192)

TIE_TOLERANCE = 1e-4
WEIGHT_TOLERANCE = 1e-4
SCORE_TOLERANCE = 1e-5


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.cpu().double(), y.cpu().double()
    denominator = (x * x + y * y).sum()
    return 0.0 if denominator == 0 else (1 - 2 * (x * y).sum() / denominator).item()


def build_case_a(index: int) -> dict:
    rng = random.Random(1000 + index)
    num_tokens = BS_EDGE[index] if index < len(BS_EDGE) else rng.randint(1, 8192)
    return dict(name=f'A{index:03d}', num_tokens=num_tokens, num_experts=256, num_topk=8,
                hidden=3072, scoring_func='softmax', scaling=1.0, use_shared=False,
                num_shared=0, num_sink=0, bias=False, mask=False, physical_map=False, ep_rank=0)


def build_case_b(index: int) -> dict:
    rng = random.Random(90000 + index)
    hidden = rng.choice(K_GRID)
    num_experts = rng.choice(E_GRID)
    num_topk = min(rng.choice(TOPK_GRID), num_experts)
    # softmax 打分只能配 softmax 权重；sqrtsoftplus / identity 可配 normalize 或 softmax
    scoring = rng.choice(('sqrtsoftplus', 'identity', 'softmax', 'softmax'))
    num_shared = 0
    if scoring != 'softmax' and rng.random() < 0.15:
        # kernel 约束：num_topk % num_shared == 0 且 num_experts % (num_topk / num_shared) == 0
        for candidate in (rng.choice((1, 2)), 1):
            for topk_candidate in range(num_topk - num_topk % candidate, 0, -candidate):
                if topk_candidate >= candidate and num_experts % (topk_candidate // candidate) == 0:
                    num_shared, num_topk = candidate, topk_candidate
                    break
            if num_shared:
                break
    # sink 不在本算子的泛化范围内（且 sink 列要求 32B 对齐，小 E 会触发设备 panic），这里恒为 0。
    num_sink = 0
    if num_topk + num_shared > 32:  # kernel 侧 num_physical_topk <= 32
        num_shared = 0
        num_topk = min(num_topk, 32)
    return dict(
        name=f'B{index:03d}',
        num_tokens=rng.choice((rng.randint(1, 64), rng.randint(1, 1024), rng.randint(1, 8192))),
        num_experts=num_experts, num_topk=num_topk, hidden=hidden,
        scoring_func=scoring, scaling=rng.choice(SCALING_GRID),
        use_shared=num_shared > 0, num_shared=num_shared, num_sink=num_sink,
        bias=rng.random() < 0.3, mask=rng.random() < 0.25,
        physical_map=num_shared == 0 and rng.random() < 0.25,
        ep_rank=rng.randint(0, 3),
    )


def make_inputs(cfg: dict, seed: int):
    torch.manual_seed(seed)
    num_tokens, hidden, num_experts, num_sink = (
        cfg['num_tokens'], cfg['hidden'], cfg['num_experts'], cfg['num_sink'])
    # 权重行数 = 可选专家 + sink，再按 16 行对齐；Q1 这类不越界时不会产生补零行
    num_rows = (num_experts + num_sink + 15) // 16 * 16
    weight = torch.zeros((num_rows, hidden), dtype=torch.bfloat16, device='npu')
    weight[:num_experts] = torch.randn((num_experts, hidden), dtype=torch.bfloat16, device='npu').mul_(hidden ** -0.5)
    if num_sink:
        weight[num_experts] = torch.randn((hidden,), dtype=torch.bfloat16, device='npu').mul_(hidden ** -0.5)

    inputs = dict(
        x=torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='npu'),
        weight=weight,
        bias=torch.randn((num_rows,), dtype=torch.float32, device='npu') if cfg['bias'] else None,
        mask=(torch.rand(num_tokens, device='npu') > 0.3) if cfg['mask'] else None,
    )
    physical_map = logical_count = None
    if cfg['physical_map']:
        # 身份映射，并给前 min(E,32) 个专家各加一个物理副本
        physical_map = torch.full((num_rows, 33), -1, dtype=torch.int32, device='npu')
        logical_count = torch.ones((num_rows,), dtype=torch.int32, device='npu')
        physical_map[:, 0] = torch.arange(num_rows, dtype=torch.int32, device='npu')
        duplicates = min(num_experts, 32)
        physical_map[:duplicates, 1] = num_experts + torch.arange(duplicates, dtype=torch.int32, device='npu')
        logical_count[:duplicates] = 2
    return inputs, physical_map, logical_count


def run_kernel(cfg: dict, inputs, physical_map, logical_count):
    weight_mode = 'normalize' if cfg['scoring_func'] == 'sqrtsoftplus' else ''
    return deep_gemm.bf16_mega_gate(
        inputs['x'], inputs['weight'], cfg['num_topk'],
        use_shared_as_routed=cfg['use_shared'], num_shared_experts=cfg['num_shared'],
        routed_scaling_factor=cfg['scaling'], ep_rank=cfg['ep_rank'],
        scoring_func=cfg['scoring_func'], num_experts=cfg['num_experts'], num_sink=cfg['num_sink'],
        weight_mode=weight_mode, mask=inputs['mask'], bias=inputs['bias'],
        to_physical_map=physical_map, logical_count=logical_count)


def run_reference(cfg: dict, inputs):
    """fp32 参考：aclnn_bf16_gemm_nt 给出真 fp32 logits，再按文档语义复刻路由。"""
    num_experts, num_sink, topk = cfg['num_experts'], cfg['num_sink'], cfg['num_topk']
    logits = torch.empty((inputs['x'].shape[0], inputs['weight'].shape[0]),
                         dtype=torch.float32, device=inputs['x'].device)
    deep_gemm.aclnn_bf16_gemm_nt(inputs['x'], inputs['weight'], logits)

    full_score = F.softplus(logits).sqrt() if cfg['scoring_func'] == 'sqrtsoftplus' else logits
    score = full_score[:, :num_experts]
    # 注意：sink 列在 num_experts 之后，必须从完整张量切，不能从已经截断的 score 切。
    sink_score = full_score[:, num_experts:num_experts + num_sink]
    ranking = score if inputs['bias'] is None else score + inputs['bias'][:num_experts]
    indices = torch.topk(ranking, topk, dim=-1).indices
    return dict(logits=logits, score=score, sink_score=sink_score, indices=indices)


def expected_weights(cfg: dict, score: torch.Tensor, sink_score: torch.Tensor,
                     selected: torch.Tensor):
    """给定选中索引，算出应有的权重（与 kernel 的归一化口径一致）。"""
    topk, num_experts, num_sink = cfg['num_topk'], cfg['num_experts'], cfg['num_sink']
    values = score.gather(1, selected[:, :topk].clamp(min=0).long())
    if cfg['scoring_func'] == 'sqrtsoftplus':
        return values / (values.sum(dim=1, keepdim=True) + 1e-20) * cfg['scaling'], None
    maximum = values.max(dim=1, keepdim=True).values
    if num_sink:
        sink_value = sink_score.max(dim=1, keepdim=True).values
        maximum = torch.maximum(maximum, sink_value)
        extra = torch.exp(sink_value - maximum)
    else:
        extra = torch.zeros_like(maximum)
    exponential = torch.exp(values - maximum)
    denominator = exponential.sum(dim=1, keepdim=True) + extra
    return exponential / denominator * cfg['scaling'], (1.0 - extra / denominator) * cfg['scaling']


def to_logical(topk_idx: torch.Tensor, cfg: dict, physical_map):
    """把物理专家号反解成逻辑号；没有物理映射时原样返回。"""
    if physical_map is None:
        return topk_idx
    size = max(int(physical_map.max().item()), physical_map.shape[0]) + 1
    inverse = torch.full((size,), -1, dtype=torch.int64, device=topk_idx.device)
    inverse[physical_map[:, 0].long()] = torch.arange(physical_map.shape[0], dtype=torch.int64,
                                                      device=topk_idx.device)
    for row in range(min(cfg['num_experts'], 32)):
        inverse[physical_map[row, 1].long()] = row
    valid = topk_idx >= 0
    return torch.where(valid, inverse[topk_idx.clamp(min=0).long()], topk_idx)


def check_case(cfg: dict) -> dict:
    inputs, physical_map, logical_count = make_inputs(cfg, seed=(0 if cfg['name'][0] == 'A' else 500) + int(cfg['name'][1:]))
    topk_idx, topk_weights = run_kernel(cfg, inputs, physical_map, logical_count)
    reference = run_reference(cfg, inputs)
    problems: list[str] = []

    topk, num_shared = cfg['num_topk'], cfg['num_shared']
    num_physical = topk + num_shared
    num_tokens = cfg['num_tokens']
    if tuple(topk_idx.shape) != (num_tokens, num_physical) or \
            tuple(topk_weights.shape) != (num_tokens, num_physical):
        return dict(cfg=cfg, ok=False, problems=[f'输出形状 {tuple(topk_idx.shape)} 与预期不符'])

    active = torch.ones(num_tokens, dtype=torch.bool, device='npu')
    if inputs['mask'] is not None:
        active = inputs['mask']
        masked_rows = ~active
        if not torch.all(topk_idx[masked_rows] == -1):
            problems.append('mask 行的 idx 不是 -1')
        if not torch.all(topk_weights[masked_rows] == 0):
            problems.append('mask 行的权重不是 0')

    selected = to_logical(topk_idx, cfg, physical_map)
    ours = selected[:, :topk].sort(dim=1).values
    theirs = reference['indices'].sort(dim=1).values
    mismatched = (ours != theirs).any(dim=1) & active
    bad_rows = 0
    for row in mismatched.nonzero().flatten().tolist():
        mine = set(selected[row, :topk].tolist())
        other = set(reference['indices'][row].tolist())
        swapped = list(mine - other) + list(other - mine)
        if not swapped:
            continue
        spread = (reference['logits'][row][swapped].max()
                  - reference['logits'][row][swapped].min()).item()
        if spread > TIE_TOLERANCE:
            bad_rows += 1
    if bad_rows:
        problems.append(f'{bad_rows} 行选到了不同的专家集合')

    expected, expected_sum = expected_weights(cfg, reference['score'], reference['sink_score'], selected)
    weight_error = (topk_weights[:, :topk].float() - expected).abs()
    weight_error = weight_error[active].max().item() if active.any() else 0.0
    if weight_error > WEIGHT_TOLERANCE:
        problems.append(f'权重最大偏差 {weight_error:.2e}')

    if expected_sum is not None:
        sum_error = (topk_weights[:, :topk].float().sum(dim=1, keepdim=True) - expected_sum).abs()
        sum_error = sum_error[active].max().item() if active.any() else 0.0
        if sum_error > SCORE_TOLERANCE:
            problems.append(f'Σw 与 1-sink_p 偏差 {sum_error:.2e}')

    for slot in range(num_shared):
        column = topk + slot
        expected_ids = torch.where(active,
                                   torch.full((num_tokens,), cfg['num_experts'] + slot,
                                              dtype=torch.int64, device='npu'),
                                   torch.full((num_tokens,), -1, dtype=torch.int64, device='npu'))
        if not torch.equal(topk_idx[:, column], expected_ids):
            problems.append(f'shared 槽位{slot} 的 id 不符')
            break
        expected_weight = active.float()
        if (topk_weights[:, column] - expected_weight).abs().max().item() > SCORE_TOLERANCE:
            problems.append(f'shared 槽位{slot} 的权重不是 1.0')
            break

    deterministic = None
    if int(cfg['name'][1:]) % 10 == 0:
        baseline = (topk_idx.clone(), topk_weights.clone())
        deterministic = True
        for _ in range(5):
            again_idx, again_weights = run_kernel(cfg, inputs, physical_map, logical_count)
            deterministic &= bool(torch.equal(again_idx, baseline[0])) and \
                bool(torch.equal(again_weights.view(torch.int32), baseline[1].view(torch.int32)))
        if not deterministic:
            problems.append('5 次运行结果不一致')

    return dict(cfg=cfg, ok=not problems, problems=problems,
                weight_error=weight_error, deterministic=deterministic)


def main() -> int:
    disable_cpu_fallback()
    part = (sys.argv[1] if len(sys.argv) > 1 else 'AB').upper()
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    cases = []
    if 'A' in part:
        cases += [build_case_a(index) for index in range(100)]
    if 'B' in part:
        cases += [build_case_b(index) for index in range(100)]
    if limit is not None:
        cases = cases[:limit]

    results, failures = [], []
    for position, cfg in enumerate(cases, 1):
        try:
            result = check_case(cfg)
        except Exception as error:  # noqa: BLE001 - 单条失败不应中断整轮
            import traceback
            result = dict(cfg=cfg, ok=False,
                          problems=[f'{type(error).__name__}: {str(error).splitlines()[0][:160]}'],
                          traceback=traceback.format_exc()[-1200:])
        results.append(result)
        if not result['ok']:
            failures.append(result)
        detail = '' if result['ok'] else f" <- {'; '.join(result['problems'])[:130]}"
        print(f"[{position:3}/{len(cases)}] {cfg['name']} {'PASS' if result['ok'] else 'FAIL'} "
              f"T={cfg['num_tokens']}, E={cfg['num_experts']}, k={cfg['num_topk']}, H={cfg['hidden']}, "
              f"{cfg['scoring_func']}, scale={cfg['scaling']}, shared={cfg['num_shared']}, "
              f"sink={cfg['num_sink']}{detail}", flush=True)

    print(f'\n===== 汇总：{len(cases) - len(failures)}/{len(cases)} 通过 =====')
    for failure in failures:
        print(' FAIL:', json.dumps(failure['cfg'], ensure_ascii=False), '->', failure['problems'])
    with open('/tmp/mega_gate_precision_200.json', 'w') as handle:
        json.dump(results, handle, ensure_ascii=False, indent=1)
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
