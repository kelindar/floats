#!/usr/bin/env bash
# Copyright (c) Roman Atachiants and contributors. All rights reserved.
# Licensed under the MIT license. See LICENSE file in the project root

# Run from the module root. Extra arguments go to clang (e.g. a cross sysroot).
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc=${CC:-clang}
units=(PACKED SIMD DOT EQUAL Q Q_WIDE)
case "$("$cc" "$@" -dumpmachine)" in
    x86_64*) set -- "$@" -mavx2 -mf16c
             dot=(-mfma -mavx512f -mavx512bw -mavx512vnni -mprefer-vector-width=512) ;;
    aarch64*|arm64*) dot=(-march=armv8-a+dotprod) ;;
    *) echo "Expected amd64 or arm64" >&2; exit 1 ;;
esac
args=("$tmp/PACKED")
for unit in "${units[@]}"; do
    opts=()
    case "$unit" in
        PACKED|SIMD) src=kernels ;;
        DOT) src=dot ;;
        EQUAL) src=equal ;;
        Q*) src=qkernel ;;
    esac
    if [[ "$unit" == DOT || "$unit" == *_WIDE ]]; then
        opts=("${dot[@]}")
    fi
    if [[ "$unit" == DOT ]]; then opts+=(-fno-math-errno); fi
    if [[ "$unit" == Q* ]]; then opts+=(-fno-math-errno -ffp-contract=off -Wno-psabi); fi
    "$cc" "$@" "${opts[@]}" -O1 -fprofile-instr-generate -fcoverage-mapping -fcoverage-mcdc \
        -D"$unit" -UNDEBUG "testdata/coverage/$src.c" -o "$tmp/$unit"
    LLVM_PROFILE_FILE="$tmp/$unit.raw" ${RUNNER:+"$RUNNER"} "$tmp/$unit"
    if [[ "$unit" != PACKED ]]; then args+=(-object "$tmp/$unit"); fi
done
"${LLVM_PROFDATA:-llvm-profdata}" merge -sparse "$tmp/"*.raw -o "$tmp/all.profdata"
args+=(-instr-profile="$tmp/all.profdata")
"${LLVM_COV:-llvm-cov}" report "${args[@]}" -show-mcdc-summary internal | tee "$tmp/report"
# Check exact missed counts. Rounded percentages can hide a missed path.
# Some architectures have no compound decisions eligible for MC/DC.
awk '$1=="TOTAL" && NF==16 {
        pass=1
        for (i=2;i<=14;i+=3) if ((i<14 && $i<=0) || $(i+1)!=0) pass=0
     }
     END {exit !pass}' "$tmp/report"
