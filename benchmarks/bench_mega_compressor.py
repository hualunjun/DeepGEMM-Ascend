"""Compare mega_compressor to the DeepInfer C2 main-KV path on identical inputs."""

import torch


def _torch_record(x, width, cutoffs):
    """Grouped FP4/E4M3 or FP8/UE8M0 encoding when the native format is unavailable."""
    rows = x.shape[0]
    groups = x.float().view(rows, -1, 16 if width == 288 else 32)
    amax = groups.abs().amax(-1)
    if width == 288:
        scale = (amax * (1.0 / 6)).clamp_(2**-9, 448).to(torch.float8_e4m3fn)
        scaled = groups * scale.float().reciprocal().unsqueeze(-1)
        magnitude = torch.bucketize(scaled.abs(), cutoffs, out_int32=True)
        sign = (scaled.contiguous().view(torch.int32) >> 28) & 8
        codes = (magnitude | sign).view(rows, -1, 2)
        payload = (codes[..., 0] | (codes[..., 1] << 4)).byte()
        return torch.cat((payload, scale.view(torch.uint8)), dim=1)
    scale = amax.clamp_min_(1e-4) * (1.0 / 448)
    exp = ((scale.contiguous().view(torch.int32) - 1) >> 23) + 1
    inverse = ((254 - exp) << 23).view(torch.float32)
    payload = (groups * inverse.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat((payload.view(rows, 512), exp.byte()), dim=1)


def _cutoffs():
    # bucketize(right=False) must select the upper even code on these exact midpoints.
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
    mids[1::2] = torch.nextafter(mids[1::2], torch.full_like(mids[1::2], -float('inf')))
    return mids


def _check_rms_and_state(case, fused, small):
    """Independent two-rounding oracle for the finite dyadic benchmark inputs."""
    # Every BF16 product and intermediate projection sum in these cases is exact
    # in FP32: after removing the common power of two the sum is at most 5120*16^2.
    projection = case.x.cpu().float() @ case.weight.cpu().float().T
    original_state = case.initial_state.cpu().view(-1, 1024)
    history = original_state.index_select(0, case.history_ids.cpu())
    pairs = torch.cat((projection, history), dim=0).index_select(0, case.pairs.cpu()).view(-1, 2, 1024)
    scores, kv = pairs.double().split(512, dim=-1)
    weights = scores.softmax(dim=1)
    products = weights * kv
    pooled = products.sum(1)

    # DeepInfer's Ascend kernel accumulates the exp-weighted numerator with FMA
    # then multiplies by 1/sum(exp). ATen softmax normalizes the weights first.
    # Bound the FP32 exp/div/mul/add error *before* rounding to BF16. This also
    # covers cancellation, for which an error relative to abs(pooled) is invalid.
    eps32 = torch.finfo(torch.float32).eps
    p_error = 12 * eps32 * products.abs().sum(1)
    pl = (pooled - p_error).bfloat16().double()
    ph = (pooled + p_error).bfloat16().double()
    # The D512 reduction in the SIMT kernel has at most 16 sequential FMAs and
    # five warp-tree additions. Budget 32 FP32 roundings for RMS plus sqrt/div.
    absmin = torch.minimum(pl.abs(), ph.abs()).masked_fill((pl <= 0) & (ph >= 0), 0)
    absmax = torch.maximum(pl.abs(), ph.abs())
    eps = case.fused_args['norm_eps']
    rlo = (absmax.square().mean(1, keepdim=True) * (1 + 32*eps32) + eps).rsqrt()
    rhi = (absmin.square().mean(1, keepdim=True) * (1 - 32*eps32) + eps).rsqrt()
    gamma = case.fused_args['norm_weight'].cpu().double()
    ideal_pool = pooled.bfloat16().double()
    ideal = (ideal_pool * (ideal_pool.square().mean(1, keepdim=True) + eps).rsqrt() * gamma).bfloat16()
    a, b = pl * gamma, ph * gamma
    a, b = torch.minimum(a, b), torch.maximum(a, b)
    low = torch.minimum(a*rlo, a*rhi)
    high = torch.maximum(b*rlo, b*rhi)
    low = (low - 4*eps32*low.abs()).bfloat16().double()
    high = (high + 4*eps32*high.abs()).bfloat16().double()

    targets = case.targets.cpu()
    padding = torch.ones(fused.shape[0], dtype=torch.bool)
    padding[targets] = False
    if fused.dtype != torch.bfloat16 or fused.shape != small.shape or small.dtype != fused.dtype:
        raise AssertionError('RMSNorm output shape or dtype mismatch')
    cross = ~torch.isclose(fused.float(), small.float(), rtol=0.008, atol=1e-5)
    report = {'pairwise_outside_rtol_008': int(cross.sum()),
              'max_abs_pairwise': (fused.float() - small.float()).abs().max().item(),
              'pool_coordinates_at_bf16_boundary': int((pl != ph).sum())}
    for name, output in [('fused', fused), ('small_ops', small)]:
        if torch.count_nonzero(output[padding]):
            raise AssertionError(f'{name}: nonzero RMSNorm padding')
        y = output[targets].double()
        report[name + '_diff_from_fp64_rounded'] = int((y != ideal).sum())
        invalid = ~torch.isfinite(y) | (y < low) | (y > high)
        if invalid.any():
            row, col = torch.nonzero(invalid, as_tuple=False)[0].tolist()
            raise AssertionError(
                f'{name}: {invalid.sum().item()} RMSNorm coordinates outside independent '
                f'BF16 bounds; row={int(targets[row])}, channel={col}, y={y[row,col].item()}, '
                f'allowed=[{low[row,col].item()}, {high[row,col].item()}], '
                f'raw_pool={pooled[row,col].item()}, {report}'
            )
    # Keep the original cross-check: disagreement outside its tolerance is
    # accepted only if the new kernel exactly equals the independently rounded
    # FP64 oracle at that coordinate, in addition to both bounds checks above.
    unresolved = cross[targets] & (fused[targets] != ideal)
    if unresolved.any():
        r, c = torch.nonzero(unresolved)[0].tolist()
        raise AssertionError(f'RMS mismatch at [{int(targets[r])},{c}]: fused={fused[targets[r],c].item()}, '
                             f'small_ops={small[targets[r],c].item()}, independent={ideal[r,c].item()}')
    expected_ring = original_state.clone()
    updates = projection if case.state_source is None else projection.index_select(0, case.state_source.cpu())
    expected_ring.index_copy_(0, case.state_dest.cpu().flatten().long(), updates)
    for ring in (case.fused_args['state_cache'], case.state):
        torch.testing.assert_close(ring.cpu().view_as(expected_ring), expected_ring, rtol=0, atol=0)
    report['pairwise_examples'] = [
        {'output_row': int(targets[r]), 'channel': c, 'pooled_fp64': pooled[r, c].item(),
         'fused': fused[targets[r], c].item(), 'small_ops': small[targets[r], c].item(),
         'independent': ideal[r, c].item(), 'allowed': [low[r, c].item(), high[r, c].item()]}
        for r, c in torch.nonzero(cross[targets])[:8].tolist()
    ]
    return report


def _select_store(width, cache, slots):
    import torch_npu

    fp4 = width == 288
    device = cache.device
    diagnostics = {}

    def native(x):
        value, scale = torch_npu.npu_dynamic_mx_quant(
            x, axis=-1, dst_type=296 if fp4 else torch.float8_e4m3fn,
            round_mode='rint', block_size=16 if fp4 else 32, scale_alg=3 if fp4 else 1,
            max_low_bound=6 * 2**-9 if fp4 else 1e-4,
        )
        payload = value.view(torch.uint8).reshape(x.shape[0], -1)
        sf = scale.view(torch.uint8).reshape(x.shape[0], -1)
        # Native DynamicMxQuant gives zero groups a zero scale byte.
        signed = sf.view(torch.int8)
        signed.masked_fill_(signed == 0, 1 if fp4 else 105)
        return torch.cat((payload, sf), dim=1)

    def scaled_groups(x):
        values = x.float().view(x.shape[0], 32, 16)
        quant_scale = (values.abs().amax(-1) * (1.0 / 6)).clamp_(2**-9, 448).to(torch.float8_e4m3fn)
        scaled = values * quant_scale.float().reciprocal().unsqueeze(-1)
        return scaled, quant_scale.view(torch.uint8)

    def native_padded_nvfp4(x):
        # Some runtimes expose only physical block32. Padding duplicates the
        # group16 maximum exactly; accept this path only when the emitted scale
        # bytes and nibbles match the E4M3/NVFP4 records on the edge-case probe.
        padded = torch.nn.functional.pad(x.view(x.shape[0], 32, 16), (0, 16)).flatten(1)
        packed, sf = torch_npu.npu_dynamic_mx_quant(
            padded, axis=-1, dst_type=296, round_mode='rint', block_size=32, scale_alg=3,
            max_low_bound=6 * 2**-9,
        )
        data = packed.view(torch.uint8).view(x.shape[0], 32, 16)[:, :, :8]
        scales = sf.view(torch.uint8).reshape(x.shape[0], 32)
        scales.masked_fill_(scales == 0, 1)
        return torch.cat((data.reshape(x.shape[0], 256), scales), dim=-1)

    def native_cast(x):
        scaled, sf = scaled_groups(x)
        packed = torch_npu.npu_dtype_cast(scaled.reshape(x.shape[0], 512), torch.float4_e2m1fn_x2)
        return torch.cat((packed.view(torch.uint8).reshape(x.shape[0], 256), sf), dim=-1)

    def native_mx_pack(x):
        scaled, sf = scaled_groups(x)
        # Each hardware block contains 16 scaled values and 16 sentinels. With
        # amax exactly 6, MX's shared scale is exactly 1.0, so the native FP4
        # instruction directly rounds the FP32 inputs to E2M1 without BF16 double rounding.
        padded = torch.nn.functional.pad(scaled.clamp_(-6, 6), (0, 16), value=6)
        packed, _ = torch_npu.npu_dynamic_mx_quant(
            padded.flatten(1), axis=-1, dst_type=296, round_mode='rint', block_size=32, scale_alg=2,
        )
        data = packed.view(torch.uint8).view(x.shape[0], 32, 16)[:, :, :8]
        return torch.cat((data.reshape(x.shape[0], 256), sf), dim=-1)

    # Check exact packing as well as the minimum scale, at setup time on this stack.
    probe = torch.randn((64, 512), generator=torch.Generator().manual_seed(313)).bfloat16()
    probe[0].zero_()
    probe[1] = torch.arange(-256, 256).float().div(128)
    probe[2].zero_()
    probe[2, :8] = torch.tensor([-0.0, .25, .75, 1.25, 1.75, 2.5, 3.5, 6.])
    probe[2, 32:64] = 2**-20
    cutoffs = _cutoffs()
    probe_device = probe.to(device)
    expected = _torch_record(probe, width, cutoffs)
    probe_slots = torch.arange(probe.shape[0], dtype=torch.int32, device=device)
    probe_cache = torch.empty((1, probe.shape[0], 1, width), device=device, dtype=torch.uint8)

    def try_store(name, fn):
        try:
            probe_cache.fill_(0xA5)
            fn(probe_device, probe_cache, probe_slots)
            result = probe_cache.view_as(expected).cpu()
            if torch.equal(result, expected):
                return True
            r, c = torch.where(result != expected)
            diagnostics[name] = (f'{len(r)} byte differences, first [{r[0]}, {c[0]}]: '
                                 f'got {result[r[0],c[0]].item()}, expected {expected[r[0],c[0]].item()}')
        except (ImportError, AttributeError, TypeError, RuntimeError, ValueError, AssertionError) as exc:
            diagnostics[name] = str(exc)[:500]
        return False

    candidates = []
    if fp4:
        # DeepInfer's production main-cache store includes both NVFP4 quantization
        # and physical scatter in a single small operator.
        try:
            from deepinfer import PLATFORM
            from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
            if PLATFORM.is_npu:
                candidates.append(('deepinfer-store-nvfp4', store_kv_cache))
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            diagnostics['deepinfer-store-nvfp4'] = str(exc)[:500]

    def scatter(encode):
        def store(x, dest, index):
            torch_npu.npu_scatter_nd_update_(dest.view(-1, width), index.view(-1, 1), encode(x))
        return store

    candidates.append(('native-nvfp4' if fp4 else 'native-mxfp8', scatter(native)))
    if fp4:
        candidates.extend([('native-nvfp4-padded32', scatter(native_padded_nvfp4)),
                           ('native-e2m1-cast', scatter(native_cast)),
                           ('native-e2m1-mxpack', scatter(native_mx_pack))])
    cutoffs = cutoffs.to(device)

    def decomposed(x):
        return _torch_record(x, width, cutoffs)

    candidates.append(('group16-e2m1' if fp4 else 'group32-e4m3', scatter(decomposed)))
    for name, fn in candidates:
        if try_store(name, fn):
            return lambda x: fn(x, cache, slots.flatten()), name, diagnostics
    raise RuntimeError(f'Unfused {width}-byte cache encoders failed: {diagnostics}')


class DeepInferSmallOps:
    """Single-rank C2 main-KV operations used by DeepInfer's V4 Compressor."""

    def __init__(self, case, starts, compressed_prefix):
        from deepinfer.model_executor.layers.tilelang_ops.cache_common import get_kv_cache_format
        from deepinfer.model_executor.layers.tilelang_ops.compress import (
            compress_and_update_state_decode, compress_and_update_state_prefill,
        )
        from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
            CastArgs, KVCacheOutArgs, NormArgs, RopeArgs, fused_norm_rope_cast_store_kvcache,
        )

        self.case = case
        self.decode = compress_and_update_state_decode
        self.prefill = compress_and_update_state_prefill
        self.transform = fused_norm_rope_cast_store_kvcache
        args = case.fused_args
        batch, self.seq, _ = args['x'].shape
        device = case.x.device

        def ids(values):
            return torch.tensor(values, dtype=torch.int32, device=device)

        self.block = args['state_block_table']
        if case.prefill:
            self.cu_q = ids([b * self.seq for b in range(batch + 1)])
            cu_k = [0]
            mapping = []
            for b, start in enumerate(starts):
                cu_k.append(cu_k[-1] + start + self.seq)
                mapping.extend([b] * (compressed_prefix[b + 1] - compressed_prefix[b]))
            self.cu_k = ids(cu_k)
            self.mapping = ids(mapping)
        else:
            self.block = self.block.repeat_interleave(self.seq)
            self.context_lens = ids([start + j + 1 for start in starts for j in range(self.seq)])
        layout = get_kv_cache_format(case.cache)
        self.cast = CastArgs.from_cache_format(layout)
        self.norm = NormArgs(args['norm_weight'], args['norm_eps'])
        self.rope = RopeArgs(args['positions_c'], args['cos_sin_cache'], 64, False, offset=448)
        self.out = KVCacheOutArgs(case.cache, args['slot_mapping_store_ca'],
                                  out=case.output.unsqueeze(1), out_stage='norm', layout=layout)

    def project(self):
        # ReplicatedLinear.apply_weight_bf16, with just Gate and A from the main-KV path.
        c = self.case
        c.dg.bf16_gemm_nt(c.x, c.weight, c.proj, None)
        return c.proj

    def compress(self, projected):
        score, latent = projected.chunk(2, dim=-1)
        c = self.case
        if c.prefill:
            return self.prefill(score, latent, c.state, self.block, self.mapping, self.cu_q,
                                self.cu_k, c.fused_args['cu_compressed_seqlens'], 2)
        return self.decode(score, latent, c.state, self.block, self.context_lens,
                           max_seqlen_q=self.seq, compress_ratio=2)

    def normalize_and_store(self, pooled):
        self.transform(pooled.unsqueeze(1), norm_args=self.norm, rope_args=self.rope,
                       cast_args=self.cast, out_args=self.out)
        return self.case.output

    def run(self):
        return self.normalize_and_store(self.compress(self.project()))


class MegaCompressorBenchmark:
    """Weights, static index maps and allocations are shared across invocations."""

    def __init__(self, batch, seq, width, prefill, baseline='deepinfer'):
        import deep_gemm
        import torch_npu

        if width not in (288, 528) or batch <= 0 or seq <= 0:
            raise ValueError('expected positive B/S and a 288- or 528-byte main-cache record')
        self.dg, self.npu = deep_gemm, torch_npu
        self.width, self.prefill = width, prefill
        hidden, dim, ring, page_size = 5120, 512, 8, 64
        total = batch * seq
        device = torch.device('npu')
        starts = [0 if prefill else 8192 + b % 2 for b in range(batch)]
        gen = torch.Generator().manual_seed(4101)

        def data(shape, scale):
            # Dyadic BF16 samples keep the two FP32 GEMM paths directly comparable.
            v = torch.randint(-16, 17, shape, dtype=torch.int16, generator=gen)
            return v.to(torch.bfloat16).mul_(scale).to(device)

        def ids(values, dtype=torch.int32):
            return torch.tensor(values, dtype=dtype, device=device)

        x = data((batch, seq, hidden), 1 / 16)
        wkv, wg = data((dim, hidden), 1 / 256), data((dim, hidden), 1 / 256)
        self.x = x.view(total, hidden)
        self.weight = torch.cat((wg, wkv), dim=0)
        self.proj = torch.empty((total, 2 * dim), device=device, dtype=torch.float32)
        gamma = data((dim,), 1 / 64) + 1
        self.initial_state = data((batch, ring, 2, dim), 1 / 8).float()
        self.state = self.initial_state.clone()
        self.state_flat = self.state.view(-1, 2 * dim)
        # RoPE tables are FP32. Dyadic coefficients avoid ambiguity from FMA ordering
        # when verifying the final BF16 rotation and packed bytes.
        time = torch.arange(max(starts) + seq + 1, dtype=torch.float32)
        phase = time[:, None] * (10000 ** (-torch.arange(32, dtype=torch.float32) / 32))
        trig = torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16().float().to(device)
        self.cos, self.sin = (v.repeat_interleave(2, dim=-1) for v in trig.chunk(2, -1))

        history, pairs, targets, positions, slots, output_prefix = [], [], [], [], [], [0]
        state_source, state_dest = [], []
        pages_per_seq = (seq // 2 + page_size * 2 - 1) // page_size
        pages = batch * pages_per_seq
        for b, start in enumerate(starts):
            for j in range(seq):
                pos = start + j
                if (pos + 1) % 2:
                    if not prefill:
                        positions.append(0)
                        slots.append(-1)
                    continue
                current = b * seq + j
                if j == 0:
                    prev = total + len(history)
                    history.append(b * ring + (start - 1) % ring)
                else:
                    prev = current - 1
                pairs.extend((prev, current))
                targets.append(len(positions))
                positions.append(pos - 1)
                compressed_index = pos // 2
                page = b * pages_per_seq + (compressed_index // page_size - (start // 2) // page_size)
                slots.append((pages - 1 - page) * page_size + compressed_index % page_size)
            if prefill and len(positions) == output_prefix[-1]:
                positions.append(0)
                slots.append(-1)
            output_prefix.append(len(positions))
            for j in range(max(0, seq - ring), seq):
                state_source.append(b * seq + j)
                state_dest.append(b * ring + (start + j) % ring)

        self.valid = len(targets)
        if self.valid == 0:
            raise ValueError('performance case must produce at least one compressed row')
        self.contiguous_pairs = not history and pairs == list(range(total))
        self.history_ids = ids(history, torch.long)
        self.pairs = ids(pairs, torch.long)
        self.state_source = ids(state_source, torch.long) if len(state_source) != total else None
        self.state_dest = ids(state_dest).view(-1, 1)
        self.store_slots = ids([slots[i] for i in targets]).view(-1, 1)
        self.targets = ids(targets, torch.long)
        self.output_is_compact = targets == list(range(len(positions)))
        self.positions = ids([positions[i] for i in targets], torch.long)
        self.output = torch.empty((len(positions), dim), device=device, dtype=torch.bfloat16)
        self.cache = torch.empty((pages, page_size, 1, width), device=device, dtype=torch.uint8)
        self.fused_args = dict(
            x=x, wkv=wkv, wgate=wg, state_cache=self.initial_state.clone(), norm_weight=gamma,
            start_pos=ids(starts), positions_c=ids(positions), slot_mapping_store_ca=ids(slots),
            cos_sin_cache=trig, cmp_kv_cache=torch.empty_like(self.cache),
            state_block_table=ids(range(batch)), cmp_ratio=2, norm_eps=1e-6,
            cu_compressed_seqlens=ids(output_prefix) if prefill else None,
        )
        if baseline == 'deepinfer':
            self.deepinfer = DeepInferSmallOps(self, starts, output_prefix)
            self.small_ops = self.deepinfer.run
            self.quant_backend = 'deepinfer-fused-nvfp4' if width == 288 else 'deepinfer-fused-mxfp8'
        elif baseline == 'decomposed':
            self.store, self.quant_backend, self.quant_diagnostics = _select_store(width, self.cache, self.store_slots)
            self.small_ops = self.decomposed_ops
        else:
            raise ValueError(f'Unknown benchmark baseline: {baseline}')
        self.reset()

    def reset(self):
        self.fused_args['state_cache'].copy_(self.initial_state)
        self.state.copy_(self.initial_state)
        self.cache.fill_(0xA5)
        self.fused_args['cmp_kv_cache'].fill_(0xA5)

    def fused(self):
        return self.dg.mega_compressor(**self.fused_args)

    def decomposed_ops(self):
        self.dg.aclnn_bf16_gemm_nt(self.x, self.weight, self.proj)
        if self.contiguous_pairs:
            pairs = self.proj.view(-1, 2, 1024)
        else:
            rows = self.proj
            if self.history_ids.numel():
                history = self.state_flat.index_select(0, self.history_ids)
                rows = torch.cat((rows, history), dim=0)
            pairs = rows.index_select(0, self.pairs).view(-1, 2, 1024)
        scores, kv = pairs.split(512, dim=-1)
        pooled = (scores.softmax(dim=1) * kv).sum(dim=1).bfloat16()
        norm = self.npu.npu_rms_norm(pooled, self.fused_args['norm_weight'], self.fused_args['norm_eps'])[0]
        cos = self.cos.index_select(0, self.positions).view(self.valid, 1, 1, 64)
        sin = self.sin.index_select(0, self.positions).view_as(cos)
        tail = norm[:, -64:].float().view_as(cos)
        rotated = self.npu.npu_rotary_mul(tail, cos, sin, rotary_mode='interleave')
        transformed = torch.cat((norm[:, :-64], rotated.view(self.valid, 64).bfloat16()), dim=-1)
        self.store(transformed)
        updates = self.proj if self.state_source is None else self.proj.index_select(0, self.state_source)
        self.npu.npu_scatter_nd_update_(self.state_flat, self.state_dest, updates)
        if self.output_is_compact:
            return norm
        self.output.zero_()
        return self.output.index_copy_(0, self.targets, norm)

    def check(self):
        """Check each complete output including skipped rows, writable state and cache bytes."""
        self.reset()
        fused = self.fused().cpu()
        small = self.small_ops().cpu()
        self.rms_diagnostics = _check_rms_and_state(self, fused, small)
        targets, pos, slots = self.targets.cpu(), self.positions.cpu(), self.store_slots.cpu().flatten().long()
        trig = self.fused_args['cos_sin_cache'].cpu().index_select(0, pos)
        cos, sin = trig.chunk(2, dim=-1)
        for norm, cache in ((fused, self.fused_args['cmp_kv_cache']), (small, self.cache)):
            rows = norm.index_select(0, targets)
            a, b = rows[:, -64::2].float(), rows[:, -63::2].float()
            tail = torch.stack((a*cos - b*sin, a*sin + b*cos), dim=-1).flatten(1).bfloat16()
            transformed = torch.cat((rows[:, :-64], tail), dim=1)
            expected = torch.full(cache.shape, 0xA5, dtype=torch.uint8).view(-1, self.width)
            expected.index_copy_(0, slots, _torch_record(transformed, self.width, _cutoffs()))
            torch.testing.assert_close(cache.cpu().view_as(expected), expected, rtol=0, atol=0)
        self.reset()


def make_benchmark_case(batch, seq, width, prefill, baseline='deepinfer'):
    return MegaCompressorBenchmark(batch, seq, width, prefill, baseline)
