# Coverage and fuzzing

Run these commands from the repository root.

Run the Go coverage check on amd64 with AVX2, F16C, FMA and AVX-512F,
BW and VNNI to exercise all dispatch paths. It fails on any
uncovered Go statement across the root and internal packages in either
the native or the `noasm` build.

```sh
bash testdata/coverage/go.sh
go test -race ./...
go test ./testdata/bounds  # Linux and macOS
for target in Scalar Vectors VectorConversion Q PackedDot Binary Operations Search; do
    go test -run '^$' -fuzz "^Fuzz${target}$" -fuzztime=30s .
    go test -tags noasm -run '^$' -fuzz "^Fuzz${target}$" -fuzztime=30s .
done
```

The bounds test places read-only data next to inaccessible memory pages.
It checks both ends of the inputs for lengths 1 through 8,193, using
complete blocks for Q formats.

The repository's Go MC/DC checker instruments explicit Boolean expressions
in the root and internal packages using a temporary Go overlay. The root
test binary collects each package’s observations. It runs the suite with
normal CPU detection, then with each required feature separately disabled.
Go may warn about F16C, AVX-512 VNNI flags handled by `golang.org/x/sys/cpu`.
Each condition needs two observations where it changes the decision and all
other conditions evaluated in both observations agree. A dash marks a
short-circuited operand. The report prints both observations per condition.
The checker handles up to four operands per decision. Implicit range loops
and type switches are outside this Boolean measure.

Run the SIMD source check with matching Clang, llvm-profdata, llvm-cov and
compiler-rt profiling libraries (tested with LLVM 19) on each architecture.
The C harness calls the optional kernels directly. Use an amd64 CPU with
the features above or an arm64 CPU with the dot product extension.

```sh
bash testdata/coverage/kernels.sh
# Cross-check from Linux with an AArch64 cross toolchain and QEMU
QEMU_LD_PREFIX=/usr/aarch64-linux-gnu RUNNER=qemu-aarch64 \
    bash testdata/coverage/kernels.sh --target=aarch64-linux-gnu
```

This builds all gocc C translation units for the selected architecture
with LLVM instrumentation and requires full region, function, line, branch
and MC/DC coverage. LLVM counts compound decisions for MC/DC. The harness rotates inputs through
vector lanes to verify mask selection. The Go tests exercise the generated
assembly separately.
