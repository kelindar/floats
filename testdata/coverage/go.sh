#!/usr/bin/env bash
# Copyright (c) Roman Atachiants and contributors. All rights reserved.
# Licensed under the MIT license. See LICENSE file in the project root

# Run from the module root on amd64 with AVX2, F16C, FMA and AVX-512F/BW/VNNI.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for tags in '' noasm; do
    profile="$tmp/${tags:-native}.out"
    go test -tags="$tags" -coverpkg=./... -coverprofile="$profile" .
    awk 'NR>1 && $(NF-1)>0 && $NF==0 {print "Uncovered", $0; missed=1}
         END {exit missed || NR<2}' "$profile"
done
go test testdata/coverage/check_go{,_test}.go
go run testdata/coverage/check_go.go
