"""Unfused reference for the packed FP4 input modes of MegaMoE."""

import deep_gemm
import torch
import torch.distributed as dist

from generators import _FP4_VALUES, ceil_to_ue8m0


def _decode(pair):
    data, sf = pair
    scale = torch.exp2(sf.view(torch.uint8).float() - 127).repeat_interleave(32, dim=-1)
    raw = data.view(torch.uint8).int()
    indices = torch.stack((raw % 16, raw // 16), dim=-1).flatten(-2)
    values = torch.tensor(_FP4_VALUES, device=data.device, dtype=torch.float32)[indices.long()]
    return values * scale


def _expert(x, l1, l2, route, clamp, fp4):
    gate, up = (x @ _decode(l1).T).bfloat16().float().chunk(2, dim=-1)
    gate = gate.clamp(max=clamp)
    value = torch.nn.functional.silu(gate) * up.clamp(-clamp, clamp)
    if route is not None:
        value = value * route[:, None]
    groups = value.unflatten(-1, (-1, 32))
    scale = ceil_to_ue8m0(groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4) / (6 if fp4 else 448))
    normalized = groups / scale
    if fp4:
        normalized = normalized.bfloat16().float()
        mag = normalized.abs()
        # Midpoints alternate between rounding down and up (ties to even).
        code = torch.zeros_like(mag, dtype=torch.int32)
        for i, mid in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
            code += (mag >= mid) if i % 2 else (mag > mid)
        lut = torch.tensor(_FP4_VALUES[:8], dtype=torch.float32, device=x.device)
        quant = lut[code.long()] * normalized.sign()
    else:
        quant = normalized.to(torch.float8_e4m3fn).float()
    return ((quant * scale).flatten(-2) @ _decode(l2).T).bfloat16().float()


def shared_fp8_reference(x, l1, l2, clamp):
    """Unfused shared expert using two standalone MXFP8 GEMMs."""
    rows, hidden = x[0].shape
    gate_up = torch.empty((rows, l1[0].size(0)), device=x[0].device, dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt(x, l1, gate_up, recipe=(1, 1, 32))
    gate, up = gate_up.float().chunk(2, dim=-1)
    values = (torch.nn.functional.silu(gate.clamp(max=clamp)) * up.clamp(-clamp, clamp)).unflatten(-1, (-1, 32))
    scales = ceil_to_ue8m0(values.abs().amax(-1).clamp_min(1e-4) / 448)
    activation = (values / scales.unsqueeze(-1)).flatten(-2).to(torch.float8_e4m3fn)
    packed_scales = (scales.view(torch.int32) // 2**23).to(torch.uint8).contiguous().view(torch.int16)
    y = torch.empty((rows, hidden), device=x[0].device, dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt((activation, packed_scales), l2, y, recipe=(1, 1, 32))
    return y.float()


def _combine_mxfp8_roundtrip(values):
    """Quantize BF16 Linear2 results by group exponent, then decode into FP32."""
    groups = values.unflatten(-1, (-1, 32))
    # The input is BF16 widened to FP32, so the biased exponent has the same bits.
    exponent = groups.abs().amax(-1, keepdim=True).view(torch.int32) // (1 << 23)
    code = (exponent - 8).clamp_min(0)
    scale = torch.exp2(code.float() - 127)
    scaled = torch.where(code == 0, 0.0, groups / scale)
    quant = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    decoded = torch.where(exponent == 255, float('nan'), quant * scale)
    return decoded.flatten(-2)


def fp4_reference(case):
    """Gather test tokens, compute each rank's experts, and sum route contributions."""
    group = case.buffer.group
    x = _decode(case.x)
    if x.size(0) == 0:  # The benchmark matrix uses equal token counts on all ranks.
        return x

    def gather(t):
        if group.size() == 1:
            return t
        parts = [torch.empty_like(t) for _ in range(group.size())]
        dist.all_gather(parts, t.contiguous(), group=group)
        return torch.cat(parts)

    inputs = gather(x)
    indices, weights = gather(case.topk_idx), gather(case.topk_weights.float())
    out = torch.zeros_like(inputs)
    num_local = case.buffer.num_experts // group.size()
    for i in range(num_local):
        rows, slots = (indices == group.rank() * num_local + i).nonzero(as_tuple=True)
        if rows.numel():
            l1 = tuple(t[i] for t in case.l1_weights)
            l2 = tuple(t[i] for t in case.l2_weights)
            values = _expert(inputs[rows], l1, l2, weights[rows, slots], case.activation_clamp, case.buffer.linear2_fp4)
            if case.combine_quant_mode:
                values = _combine_mxfp8_roundtrip(values)
            out.index_add_(0, rows, values)
    if group.size() > 1:
        dist.all_reduce(out, group=group)
    out = out.narrow(0, group.rank() * x.size(0), x.size(0))
    if case.buffer.num_shared_experts:
        if case.buffer.shared_w8a8:
            out = out + shared_fp8_reference(case.shared_x, case.shared_l1_weights, case.shared_l2_weights,
                                            case.activation_clamp)
        else:
            out = out + _expert(x, case.shared_l1_weights, case.shared_l2_weights, None,
                                case.activation_clamp, case.buffer.linear2_fp4)
    return out
