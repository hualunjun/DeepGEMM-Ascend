"""Check native FP8 FRACTAL_NZ input independently for each QKV LoRA projection."""
import torch
import torch_npu

import deep_gemm
from test_v41_flash import (
    assert_bitwise_equal, check_qkv_reference, check_replay, init_qkv_case, make_qkv_case,
)


def as_nz(pair):
    data, scales = pair
    return torch_npu.npu_format_cast(data, 29), scales


def weight_layouts(case):
    wa, wb = case['qkv_weight'], case['q_b_weight']
    nz_a, nz_b = as_nz(wa), as_nz(wb)
    return {
        'nd_nd': dict(qkv_weight=wa, q_b_weight=wb),
        'nd_nz': dict(qkv_weight=wa, q_b_weight=nz_b),
        'nz_nd': dict(qkv_weight=nz_a, q_b_weight=wb),
        'nz_nz': dict(qkv_weight=nz_a, q_b_weight=nz_b),
    }


def check_layouts(case):
    # Always use ND weights for the standalone GEMMs in the reference.
    expected = {}
    for layout, weights in weight_layouts(case).items():
        for fmt, (data, _) in zip(layout.split('_'), weights.values()):
            assert (str(torch_npu.get_npu_format(data)) == 'FRACTAL_NZ') == (fmt == 'nz')
        case['q'].fill_(float('nan'))
        case['cache'].fill_(0x35)
        deep_gemm.experimental.v41f_qkv_lora(**(case | weights))
        if layout == 'nd_nd':
            check_qkv_reference(case)
            expected = {key: case[key].cpu() for key in ('q', 'cache')}
        else:
            for key, value in expected.items():
                assert_bitwise_equal(case[key], value)


def test_qkv_nz(shapes=((1, 32768), (95, 36864), (96, 32768), (96, 36864), (128, 32768),
                        (160, 36864), (256, 32768), (513, 36864)), rounds=3):
    cache = {}
    for m, n in shapes:
        case = make_qkv_case(m, n)
        init_qkv_case(case, weight_cache=cache)
        check_layouts(case)
        print(f'M={m} N={n} all weight layouts match ND', flush=True)
        if m == 96 or m > 256:
            nz = case | weight_layouts(case)['nz_nz']
            check_replay(nz, deep_gemm.experimental.v41f_qkv_lora, lambda _: check_qkv_reference(case),
                         ('q', 'cache'), 'qkv_nz', rounds)


def test_qkv_nz_views():
    case = make_qkv_case(96, 32768)
    init_qkv_case(case)
    for key in ('qkv_weight', 'q_b_weight'):
        weight, sf = case[key]
        n, k = weight.shape
        padded = torch_npu.npu_format_cast(weight.new_empty((n + 16, k)), 29)
        for start in (0, 16):
            # A contiguous logical view does not imply the right physical NZ row pitch.
            view = padded.narrow(0, start, n)
            assert view.is_contiguous() and str(torch_npu.get_npu_format(view)) == 'FRACTAL_NZ'
            try:
                deep_gemm.experimental.v41f_qkv_lora(**(case | {key: (view, sf)}))
            except RuntimeError as error:
                assert 'FRACTAL_NZ' in str(error), str(error)
            else:
                raise AssertionError(f'{key} accepted an NZ view with incompatible storage')


if __name__ == '__main__':
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    test_qkv_nz()
    test_qkv_nz_views()
