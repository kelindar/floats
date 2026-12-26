#!/bin/sh
# Copyright (c) Roman Atachiants and contributors. All rights reserved.
# Licensed under the MIT license. See LICENSE file in the project root

# From the floats repository root, pass a clean GGML source checkout.
set -eu
ggml=${1:?usage: sh testdata/ggml/verify.sh /path/to/ggml}
rev=1b7fc2e968acd728a254926a97e673ce375e0942
test "$(git -C "$ggml" rev-parse HEAD)" = "$rev"
git -C "$ggml" diff --quiet HEAD -- src include
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -std=gnu11 -O2 -ffp-contract=off -ffunction-sections -fdata-sections \
    -I"$ggml/include" -I"$ggml/src" testdata/ggml/reference.c \
    "$ggml/src/ggml-quants.c" -Wl,--gc-sections -lm -o "$tmp/ref"
"$tmp/ref" > "$tmp/blocks.bin"
cp "$tmp/blocks.bin" testdata/ggml/blocks.bin
for tags in '' noasm; do
    FLOATS_GGML_OUTPUT="$tmp/go.bin" go test -tags "$tags" -count=1 -run '^TestGGML$' .
    "$tmp/ref" "$tmp/go.bin" > "$tmp/decoded.bin"
    cmp "$tmp/blocks.bin" "$tmp/decoded.bin"
done
