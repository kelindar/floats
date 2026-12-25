#!/usr/bin/env bash
# Run from the module root. Extra arguments go to clang (e.g. a cross sysroot).
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc=${CC:-clang}
case "$("$cc" "$@" -dumpmachine)" in
    x86_64*) set -- "$@" -mavx2 -mf16c ;;
    aarch64*|arm64*) ;;
    *) echo "Expected amd64 or arm64" >&2; exit 1 ;;
esac
for unit in MX SIMD; do
    "$cc" "$@" -O1 -fprofile-instr-generate -fcoverage-mapping -fcoverage-mcdc \
        -D"$unit" -UNDEBUG testdata/coverage/kernels.c -o "$tmp/$unit"
    LLVM_PROFILE_FILE="$tmp/$unit.raw" ${RUNNER:+"$RUNNER"} "$tmp/$unit"
done
"${LLVM_PROFDATA:-llvm-profdata}" merge -sparse "$tmp/"*.raw -o "$tmp/all.profdata"
args=("$tmp/MX" -object "$tmp/SIMD" -instr-profile="$tmp/all.profdata")
"${LLVM_COV:-llvm-cov}" report "${args[@]}" -show-mcdc-summary csrc | tee "$tmp/report"
# Require complete function, line and MC/DC counts. Keep region/branch
# diagnostics visible, including Clang's vector conditional expressions.
awk '$1=="TOTAL" && NF==16 && $5>0 && $6==0 && $8>0 && $9==0 && $14>0 && $15==0 {pass=1}
     END {exit !pass}' "$tmp/report"
