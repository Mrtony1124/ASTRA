# ASTRA: Benchmark Code

Reference implementation and benchmark code for the paper *ASTRA: Two-Server Private Membership Test for Blockchain Address Screening*.

## Layout

| Path | Content |
|---|---|
| `bench/astra_bench.py` | ASTRA reference prototype: 2HashDH OPRF (ristretto255 via libsodium), exact mod-$2^{32}$ linear algebra, $S_1$ / $S_2$ / client |
| `bench/native/astra_native.c` | Single-threaded C kernels for the exact mod-$2^{32}$ LWE matrix-vector products of ASTRA and SimplePIR |
| `bench/bench_round1.py` | Main experiments: per-phase times, batching at $S_1$ and $S_2$, real parallel tag generation, replicated two-server DPF variant |
| `bench/baselines.py`, `bench/baselines_round1.py` | Previous three-server protocol, 1-server (SimplePIR-style) variant, and OPRF-PSI; the `_round1` wrapper reports medians |
| `bench/bench_extra.py` | BLAS-thread scaling, decryption-noise statistics, and tag-length runs |
| `bench/collect_piano.py` | Collects the output of the Piano reference implementation |
| `bench/tcp_astra.py` | Three-process loopback TCP prototype (client, $S_1$, $S_2$) measuring end-to-end latency and wire bytes |
| `bench/run_round2_native.ps1` | Windows runner that builds `astra_native.dll` from `astra_native.c` and runs the native-kernel ASTRA and baseline benchmarks |
| `bench/run_ypir.ps1` | Windows runner for the YPIR+SP baseline |
| `bench/run_tcp.ps1` | Windows runner for the loopback TCP benchmark |

## Requirements

- Python 3.11 with NumPy (measurements used NumPy 2.4).
- C compiler (e.g., GCC / MinGW-w64) to compile `bench/native/astra_native.c`.
- libsodium. On Windows, place `libsodium.dll` (x64, from the official `libsodium-*-msvc.zip`) next to `astra_bench.py` or set `ASTRA_LIBSODIUM` to its full path.
- Piano (optional baseline): build `github.com/wuwuz/Piano-PIR-new` (commit `f7107cf`) with 8-byte entries.
- YPIR (optional baseline): Rust toolchain and `github.com/menonsamir/ypir` (commit `a73e550`).

## Reproducing the Benchmarks

Create a `results/` directory at the repository root before running the scripts (outputs are written as JSON files under `../results/`):

```powershell
mkdir results
cd bench
python bench_round1.py --sizes 1e5 1e6 1e7 1e8 --reps 30 --real --scale-m 1e6 --scale-procs 1 2 4 8 16 --out ../results/results_round1.json
python baselines_round1.py --sizes 1e5 1e6 1e7 1e8 --reps 20 --tests 10 --out ../results/results_baselines_round1.json
python bench_extra.py --exp threads --out ../results/results_threads.json
```

The first command takes about 30 minutes and needs roughly 6 GB of RAM at `m = 1e8` (real OPRF tags for all $10^8$ elements, 16 worker processes). Use `--sizes 1e5 1e6` for a quick check.

### Native C Kernel and YPIR (Numbers in the Paper)

The per-query LWE products of ASTRA and of the SimplePIR baseline ($S_1$ answer, $S_2$ pack, and client-side pack of SimplePIR) run in the single-threaded C kernels of `bench/native/astra_native.c`. They are exact mod $2^{32}$, checked against the NumPy versions at import, and enabled with `ASTRA_KERNEL=native`. The previous protocol, OPRF-PSI, and the key expansion of DPF-PIR stay in Python; Piano uses the authors' Go code.

```powershell
cd bench
.\run_round2_native.ps1            # builds native\astra_native.dll, writes results_round2_native.json
                                   # and results_baselines_round2_native.json (onesrv = SimplePIR)
.\run_ypir.ps1                     # YPIR+SP, authors' code github.com/menonsamir/ypir commit a73e550,
                                   # one row of a k x w matrix per query, writes results/ypir
```

YPIR's query generation is counted as client preprocessing (time to the first answer), like the packs that SimplePIR's client computes; its online time is server time + decoding + the OPRF of ASTRA + network.

### Run over TCP

`bench/tcp_astra.py` runs the client, $S_1$, and $S_2$ as three processes that exchange framed messages (1-byte type + 4-byte length) over loopback TCP on a real database per size. The client counts the bytes on its sockets and times each query from query generation to the membership bit.

```powershell
cd bench
.\run_tcp.ps1                      # writes results_tcp.json and caches generated databases locally
```

## Methodology

- Every ASTRA database element receives a real OPRF tag; rows are padded and randomly permuted as in the protocol. The DPF variant runs on the same matrices.
- Each query is verified: the recovered row equals the stored row and the membership decision is correct.
- Reported times are medians after a warm-up. All schemes are charged the same network model: measured computation on the critical path + rounds × RTT + bytes / bandwidth.
- The DPF key expansion is plain Python (BLAKE2b as the PRG), so its timings are an upper bound on what a native implementation would need.
