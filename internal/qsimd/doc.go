// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Package qsimd contains generated SIMD kernels for GGML Q4 and Q8 blocks and mixed-format pairs.
// Callers must check CPU features, validate lengths and handle tails.
// Pointers are borrowed for the duration of a call.
package qsimd

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qops.c -s _amd64 -a amd64 -p qsimd -O3 -m avx2,f16c --compiler-option=-fno-fast-math,-Wno-psabi,-ffp-contract=off,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qops.c -s _arm64 -a arm64 -p qsimd -O3 --compiler-option=-fno-fast-math,-ffp-contract=off,-fno-unroll-loops
//go:generate gofmt -w qops_amd64.go qops_arm64.go
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel.c -s _amd64 -a amd64 -p qsimd -O3 -m avx2,f16c --compiler-option=-fno-fast-math,-fno-math-errno,-Wno-psabi,-ffp-contract=off,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel.c -s _wide_amd64 --function-suffix Wide -a amd64 -p qsimd -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni --compiler-option=-fno-fast-math,-fno-math-errno,-ffp-contract=off,-fno-unroll-loops,-mprefer-vector-width=512
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel.c -s _arm64 -a arm64 -p qsimd -O3 --compiler-option=-fno-fast-math,-fno-math-errno,-ffp-contract=off,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/qkernel_dot_arm64.c -a arm64 -p qsimd -O3 --compiler-option=-fno-fast-math,-ffp-contract=off,-fno-unroll-loops,-march=armv8-a+dotprod
//go:generate gofmt -w qkernel_amd64.go qkernel_arm64.go qkernel_wide_amd64.go qkernel_dot_arm64.go
