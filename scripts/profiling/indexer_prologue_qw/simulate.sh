#!/usr/bin/env bash
# Usage: bash simulate.sh /path/to/JIT/kernel.o T mix_core new_output_dir
set -euo pipefail
if (( $# != 4 )); then
    echo "usage: $0 kernel.o tokens core output_dir" >&2
    exit 2
fi
elf=$(realpath "$1")
tokens=$2
core=$3
[[ $tokens =~ ^[1-9][0-9]*$ && $core =~ ^(0|[1-9][0-9]*)$ ]] &&
    (( tokens <= 262144 && core < 32 )) || { echo "tokens must be 1..262144 and core 0..31" >&2; exit 2; }
toolkit=${ASCEND_HOME_PATH:?Source the matching CANN environment before running this script}
command -v npusim >/dev/null
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$(dirname "$4")"
mkdir "$4"
output=$(cd "$4" && pwd)
mkdir -p "$output/launcher/log/ub_log" "$output/launcher/run_log"
c++ -O2 -std=c++17 -I"$toolkit/include" "$here/replay.cpp" -L"$toolkit/lib64" -lascendcl -o "$output/launcher/replay"
mapfile -t kernels < <(nm -g "$elf" | awk '$2 == "T" && $3 ~ /indexer_prologue_qw_impl.*_mix_aic$/ {sub(/_mix_aic$/, "", $3); print $3}')
if (( ${#kernels[@]} != 1 )); then
    echo "expected exactly one indexer_prologue_qw_impl mixed kernel in $elf" >&2
    exit 1
fi
sha256sum "$elf" "$output/launcher/replay" >"$output/identity.sha256"
cd "$output/launcher"
unset ASCEND_VISIBLE_DEVICES ASCEND_RT_VISIBLE_DEVICES
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
printf -v app '%q ' "$output/launcher/replay" "$elf" "${kernels[0]}" "$tokens" 32
npusim record -s Ascend950DT -n "$core" --sim_mode ca --feature-list bubble --timeout 3600 \
    -o "$output" "$app" 2>&1 | tee "$output/record.log"
record=$(find "$output" -maxdepth 4 -type d -name record -print -quit)
[[ -n $record ]] || { echo "npusim did not produce a record directory" >&2; exit 1; }
npusim report -e "$record" -n "$core" -o "$output/report" --feature-list bubble \
    --object-file "$elf" 2>&1 | tee "$output/report.log"
