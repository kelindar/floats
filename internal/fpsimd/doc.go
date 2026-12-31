// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Package fpsimd contains generated SIMD kernels for FP4, FP8 and FP16.
// Callers must check CPU features, validate lengths and handle tails.
// Pointers are borrowed for the duration of a call.
package fpsimd

//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/simd_amd64.c -p fpsimd -a amd64 -O3 -m avx2,f16c --compiler-option=-fno-fast-math,-fno-unroll-loops
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/simd_arm64.c -p fpsimd -a arm64 -O3 --compiler-option=-fno-fast-math,-fno-unroll-loops
//go:generate gofmt -w simd_amd64.go simd_arm64.go
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/packed.c -s _amd64 -a amd64 -p fpsimd -O3 -m avx2,f16c --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/packed.c -s _arm64 -a arm64 -p fpsimd -O3 --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/dot_amd64.c -p fpsimd -a amd64 -O3 -m avx2,f16c,fma,avx512f,avx512bw,avx512vnni --compiler-option=-fno-fast-math,-fno-math-errno,-mprefer-vector-width=512
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/dot_arm64.c -p fpsimd -a arm64 -O3 --compiler-option=-fno-fast-math,-march=armv8-a+dotprod
//go:generate gofmt -w packed_amd64.go packed_arm64.go dot_amd64.go dot_arm64.go
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/equal.c -s _amd64 -a amd64 -p fpsimd -O3 -m avx2,f16c --compiler-option=-fno-fast-math
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/equal.c -s _arm64 -a arm64 -p fpsimd -O3 --compiler-option=-fno-fast-math
//go:generate gofmt -w equal_amd64.go equal_arm64.go
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/float32.c -s _amd64 -a amd64 -p fpsimd -O3 -m avx2 --compiler-option=-fno-fast-math,-ffp-contract=off,-Wno-psabi
//go:generate go run github.com/kelindar/gocc/cmd/gocc@v0.4.0 csrc/float32.c -s _arm64 -a arm64 -p fpsimd -O3 --compiler-option=-fno-fast-math,-ffp-contract=off,-Wno-psabi
//go:generate gofmt -w float32_amd64.go float32_arm64.go
