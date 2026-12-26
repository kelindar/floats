#!/usr/bin/env bash
# Run from the module root. Extra arguments go to clang (e.g. a cross sysroot).
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc=${CC:-clang}
units=(MX SIMD DOT EQUAL LMSEARCH LMENCODE)
case "$("$cc" "$@" -dumpmachine)" in
    x86_64*) set -- "$@" -mavx2 -mf16c
             units+=(LMSEARCH_WIDE LMENCODE_WIDE LMSEARCH_VBMI)
             dot=(-mfma -mavx512f -mavx512bw -mavx512vnni -mprefer-vector-width=512) ;;
    aarch64*|arm64*) dot=(-march=armv8-a+dotprod) ;;
    *) echo "Expected amd64 or arm64" >&2; exit 1 ;;
esac
args=("$tmp/MX")
for unit in "${units[@]}"; do
    opts=()
    case "$unit" in
        MX|SIMD) src=kernels ;;
        DOT) src=dot ;;
        EQUAL) src=equal ;;
        LMSEARCH_VBMI) src=lmsearch_vbmi; opts=("${dot[@]}" -mavx512vbmi) ;;
        LMSEARCH*) src=lmsearch ;;
        LMENCODE*) src=lmencode ;;
    esac
    if [[ "$unit" == DOT || "$unit" == *_WIDE ]]; then
        opts=("${dot[@]}")
    fi
    "$cc" "$@" "${opts[@]}" -O1 -fprofile-instr-generate -fcoverage-mapping -fcoverage-mcdc \
        -D"$unit" -UNDEBUG "testdata/coverage/$src.c" -o "$tmp/$unit"
    LLVM_PROFILE_FILE="$tmp/$unit.raw" ${RUNNER:+"$RUNNER"} "$tmp/$unit"
    if [[ "$unit" != MX ]]; then args+=(-object "$tmp/$unit"); fi
done
"${LLVM_PROFDATA:-llvm-profdata}" merge -sparse "$tmp/"*.raw -o "$tmp/all.profdata"
args+=(-instr-profile="$tmp/all.profdata")
"${LLVM_COV:-llvm-cov}" report "${args[@]}" -show-mcdc-summary csrc | tee "$tmp/report"
# Check exact missed counts. Rounded percentages can hide a missed path.
awk '$1=="TOTAL" && NF==16 {
        pass=1
        for (i=2;i<=14;i+=3) if ($i<=0 || $(i+1)!=0) pass=0
     }
     END {exit !pass}' "$tmp/report"
