"""Compatibility CLI. The original NPU mode uses CPU selection without DeepSelect."""
import argparse


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--device', choices=['cpu', 'npu'], default='cpu')
    args, rest = parser.parse_known_args()
    if args.device == 'npu':
        import golden_mqa_topk_npu as npu
        npu.main(rest, cpu_select=True)
    else:
        import golden_mqa_topk_cpu as cpu
        cpu.main(rest)


if __name__ == '__main__':
    main()
