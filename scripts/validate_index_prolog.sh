#!/usr/bin/env bash
# Run from a DeepGEMM checkout with CANN, PyTorch and torch_npu configured.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
device=${1:-0}
out=$(mktemp -d "${TMPDIR:-/tmp}/index-prolog.XXXXXXXX")
echo "Index_prolog artifacts in $out"
cd "$repo"
export DG_USE_LOCAL_VERSION=0 DG_JIT_CACHE_DIR="$out/jit"
"${CXX:-c++}" -O2 -std=c++20 tests/test_index_prolog_plan.cpp -o "$out/check-plan"
"$out/check-plan"
python3 tests/test_bench_index_prolog.py

# Isolate the extension, headers and JIT cache from any installed build.
python3 - "$out/lib" <<'PY'
from pathlib import Path
import shutil
import sys
shutil.copytree("deep_gemm", Path(sys.argv[1]) / "deep_gemm",
                ignore=shutil.ignore_patterns("*.so", "__pycache__", "envs.py"))
PY
python3 setup.py build_ext --force --build-lib "$out/lib" --build-temp "$out/obj" 2>&1 | tee "$out/build.log"
cd "$out"
export PYTHONPATH="$out/lib:$repo/tests${PYTHONPATH:+:$PYTHONPATH}"
python3 - "$device" "$repo" <<'PY' 2>&1 | tee "$out/accuracy.log"
from pathlib import Path
import sys
import pytest
import torch
import torch_npu

torch.npu.set_device(int(sys.argv[1]))
import deep_gemm
assert Path(deep_gemm.__file__).resolve().is_relative_to(Path.cwd() / "lib")
assert torch.npu.is_available()
print(deep_gemm.__file__, torch.npu.get_device_name(int(sys.argv[1])))
tests = Path(sys.argv[2]) / "tests"
raise SystemExit(pytest.main(["-q", "-rs", str(tests / "test_index_prolog.py"),
                              str(tests / "test_indexer_prologue_qw.py"), str(tests / "test_index_prolog_k.py")]))
PY
python3 "$repo/tests/bench_index_prolog.py" --device "$device" --out "$out/perf" 2>&1 | tee "$out/perf.log"
