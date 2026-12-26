#!/usr/bin/env bash
# Run from the module root. Extra arguments go to clang (e.g. a cross sysroot).
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc=${CC:-clang}
case "$("$cc" "$@" -dumpmachine)" in
    x86_64*) set -- "$@" -mavx2 -mf16c
             dot=(-mfma -mavx512f -mavx512bw -mavx512vnni -mprefer-vector-width=512) ;;
    aarch64*|arm64*) dot=(-march=armv8-a+dotprod) ;;
    *) echo "Expected amd64 or arm64" >&2; exit 1 ;;
esac
for unit in MX SIMD DOT EQUAL; do
    opts=()
    src=kernels
    if [[ "$unit" == DOT ]]; then
        opts=("${dot[@]}")
        src=dot
    elif [[ "$unit" == EQUAL ]]; then
        src=equal
    fi
    "$cc" "$@" "${opts[@]}" -O1 -fprofile-instr-generate -fcoverage-mapping -fcoverage-mcdc \
        -D"$unit" -UNDEBUG "testdata/coverage/$src.c" -o "$tmp/$unit"
    LLVM_PROFILE_FILE="$tmp/$unit.raw" ${RUNNER:+"$RUNNER"} "$tmp/$unit"
done
"${LLVM_PROFDATA:-llvm-profdata}" merge -sparse "$tmp/"*.raw -o "$tmp/all.profdata"
args=("$tmp/MX" -object "$tmp/SIMD" -object "$tmp/DOT" -object "$tmp/EQUAL" -instr-profile="$tmp/all.profdata")
"${LLVM_COV:-llvm-cov}" report "${args[@]}" -show-mcdc-summary csrc | tee "$tmp/report"
# Check exact missed counts. Rounded percentages can hide a missed path.
awk '$1=="TOTAL" && NF==16 {
        pass=1
        for (i=2;i<=14;i+=3) if ($i<=0 || $(i+1)!=0) pass=0
     }
     END {exit !pass}' "$tmp/report"
