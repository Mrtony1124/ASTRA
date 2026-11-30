#!/usr/bin/env python3
"""
ASTRA-v2 reference prototype and benchmark.

Roles
  S1 (data server)   : holds OPRF key K and tag matrix D; answers LWE queries and OPRF requests.
  S2 (hint server)   : holds M_hint = A*D only; issues query-independent preprocessing packs (v, w).
  Client             : derives bucket b = H_bkt(x) locally, gets one pack from S2, then a single
                       round trip with S1 (LWE query + blinded OPRF element).

Primitives
  LWE  : N=1024, q=2^32, p=2^8, sigma=6.4 (SimplePIR parameter set); A expanded from a public seed.
  OPRF : 2HashDH over ristretto255 (RFC 9497 style) via libsodium (ctypes).
  Tags : t_y = Trunc_64(H2(y, H1(y)^K)), stored as L=8 bytes, i.e. 8 entries of Z_p per tag.

All arithmetic mod q=2^32 is exact: operands are split into 16-bit halves and multiplied with
float64 BLAS (every partial sum is < 2^53).

Usage
  python3 astra_v2.py --sizes 1e5 1e6 1e7 1e8 --reps 10 --out results.json
"""
import argparse, ctypes, ctypes.util, hashlib, json, math, os, platform, secrets, statistics, sys, time
import numpy as np

# ----------------------------------------------------------------------------- parameters
N, LOGQ, LOGP, SIGMA = 1024, 32, 8, 6.4
Q, P = 1 << LOGQ, 1 << LOGP
DELTA = Q // P                     # 2^24
TAG_BYTES = 8                      # ell = 64 bits
L = TAG_BYTES                      # Z_p entries per tag (log p = 8)
MASK32 = np.uint64(0xFFFFFFFF)

# ----------------------------------------------------------------------------- libsodium / OPRF
def _load_sodium():
    """Locate libsodium on Windows / Linux / macOS.

    Order: env var ASTRA_LIBSODIUM, a libsodium.dll/.so/.dylib next to this script,
    the system library search path, then common Linux sonames.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("ASTRA_LIBSODIUM")]
    cands += [os.path.join(here, n) for n in ("libsodium.dll", "libsodium.so", "libsodium.dylib")]
    cands += [ctypes.util.find_library("sodium"), ctypes.util.find_library("libsodium"),
              "libsodium.so.23", "libsodium.so.26", "libsodium.dylib"]
    errs = []
    for c in cands:
        if not c:
            continue
        try:
            if os.name == "nt" and os.path.isabs(c):
                os.add_dll_directory(os.path.dirname(c))
                return ctypes.CDLL(c, winmode=0)
            return ctypes.CDLL(c)
        except OSError as e:
            errs.append(f"{c}: {e}")
    raise OSError("libsodium not found. Put libsodium.dll (Windows x64, from the official "
                  "libsodium-*-msvc.zip, x64/Release/v143/dynamic) next to astra_bench.py, or set "
                  "ASTRA_LIBSODIUM to its full path.\n" + "\n".join(errs))


_sod = _load_sodium()
assert _sod.sodium_init() >= 0
_B = ctypes.c_ubyte * 32


def _h1(x: bytes) -> bytes:
    """Hash-to-group H1: ristretto255 one-way map of a 64-byte digest."""
    out = _B()
    _sod.crypto_core_ristretto255_from_hash(out, hashlib.sha512(b"ASTRA-H1|" + x).digest())
    return bytes(out)


def _smul(k: bytes, pt: bytes) -> bytes:
    out = _B()
    if _sod.crypto_scalarmult_ristretto255(out, _B.from_buffer_copy(k), _B.from_buffer_copy(pt)) != 0:
        raise ValueError("scalarmult failed")
    return bytes(out)


def _scalar_random() -> bytes:
    out = _B(); _sod.crypto_core_ristretto255_scalar_random(out); return bytes(out)


def _scalar_invert(a: bytes) -> bytes:
    out = _B(); assert _sod.crypto_core_ristretto255_scalar_invert(out, _B.from_buffer_copy(a)) == 0
    return bytes(out)


def _h2(x: bytes, z: bytes) -> bytes:
    return hashlib.sha256(b"ASTRA-H2|" + x + z).digest()[:TAG_BYTES]


def oprf_eval_direct(K: bytes, x: bytes) -> bytes:
    """S1-side PRF evaluation F_K(x) used to build the tag matrix offline."""
    return _h2(x, _smul(K, _h1(x)))


def oprf_blind(x: bytes):
    a = _scalar_random()
    return a, _smul(a, _h1(x))


def oprf_server(K: bytes, P_blin: bytes) -> bytes:
    return _smul(K, P_blin)


def oprf_finalize(x: bytes, a: bytes, Bv: bytes) -> bytes:
    return _h2(x, _smul(_scalar_invert(a), Bv))


def h_bkt(x: bytes, k: int) -> int:
    return int.from_bytes(hashlib.sha256(b"ASTRA-BKT|" + x).digest()[:8], "little") % k


# ----------------------------------------------------------------------------- exact mod-2^32 linear algebra
def _split(u32):
    u = u32.astype(np.uint64)
    return (u & np.uint64(0xFFFF)).astype(np.float64), (u >> np.uint64(16)).astype(np.float64)


def _combine(lo_f, hi_f):
    lo = np.mod(lo_f, float(Q)).astype(np.uint64)
    hi = np.mod(hi_f, float(Q)).astype(np.uint64)
    return ((lo + (hi << np.uint64(16))) & MASK32).astype(np.uint32)


def vec_mat_D(qu_u32, D_i8, block=2048):
    """ans = qu * D mod q, with D a k x w int8 matrix (Z_p entries, centred)."""
    k, w = D_i8.shape
    qlo, qhi = _split(qu_u32)
    Qm = np.stack([qlo, qhi])
    acc = np.zeros((2, w))
    for i in range(0, k, block):
        acc += Qm[:, i:i + block] @ D_i8[i:i + block].astype(np.float64)
    return _combine(acc[0], acc[1])


def mat_mat_AD(A_u32, D_i8, colblock=1024):
    """M_hint = A * D mod q (N x w)."""
    Alo, Ahi = _split(A_u32)
    k, w = D_i8.shape
    out = np.empty((A_u32.shape[0], w), dtype=np.uint32)
    for c in range(0, w, colblock):
        Dc = D_i8[:, c:c + colblock].astype(np.float64)
        out[:, c:c + colblock] = _combine(Alo @ Dc, Ahi @ Dc)
    return out


def vec_mat_u32(s_u32, M_u32):
    """s * M mod q for s in Z_q^n, M in Z_q^{n x c} (both full 32-bit): 3 partial products."""
    slo, shi = _split(s_u32)
    Mlo, Mhi = _split(M_u32)
    t0 = slo @ Mlo                     # < n*2^32
    t1 = slo @ Mhi + shi @ Mlo         # coefficient 2^16
    r0 = np.mod(t0, float(Q)).astype(np.uint64)
    r1 = np.mod(t1, float(1 << 16)).astype(np.uint64)  # only low 16 bits survive after *2^16 mod 2^32
    return ((r0 + (r1 << np.uint64(16))) & MASK32).astype(np.uint32)


# ----------------------------------------------------------------------------- optional native kernels
# ASTRA_KERNEL=native replaces the per-query products (S1 answer, S2 pack, batches) by the single-thread C
# kernels in native/astra_native.c. They are exact mod 2^32 and checked against the NumPy versions below.
vec_mat_D_np, vec_mat_u32_np = vec_mat_D, vec_mat_u32
KERNEL = os.environ.get("ASTRA_KERNEL", "numpy")
if KERNEL == "native":
    _dll = os.environ.get("ASTRA_NATIVE_DLL",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "astra_native.dll"))
    _nat = ctypes.CDLL(_dll, winmode=0) if os.name == "nt" else ctypes.CDLL(_dll)
    _P, _I = ctypes.c_void_p, ctypes.c_int64
    _nat.s1_matvec.argtypes = [_P, _P, _P, _I, _I]
    _nat.s1_matmat.argtypes = [_P, _P, _P, _I, _I, _I]
    _nat.u32_vecmat.argtypes = [_P, _P, _P, _I, _I]
    _nat.u32_matmat.argtypes = [_P, _P, _P, _I, _I, _I]

    def _c(x, dt):
        return np.ascontiguousarray(x, dtype=dt)

    def vec_mat_D(qu_u32, D_i8, block=None):
        qu, D = _c(qu_u32, np.uint32), _c(D_i8, np.int8)
        out = np.empty(D.shape[1], dtype=np.uint32)
        _nat.s1_matvec(out.ctypes.data, qu.ctypes.data, D.ctypes.data, D.shape[0], D.shape[1])
        return out

    def mat_mat_D(QU_u32, D_i8):
        QU, D = _c(QU_u32, np.uint32), _c(D_i8, np.int8)
        out = np.empty((QU.shape[0], D.shape[1]), dtype=np.uint32)
        _nat.s1_matmat(out.ctypes.data, QU.ctypes.data, D.ctypes.data, QU.shape[0], D.shape[0], D.shape[1])
        return out

    def vec_mat_u32(s_u32, M_u32):
        s, M = _c(s_u32, np.uint32), _c(M_u32, np.uint32)
        out = np.empty(M.shape[1], dtype=np.uint32)
        _nat.u32_vecmat(out.ctypes.data, s.ctypes.data, M.ctypes.data, M.shape[0], M.shape[1])
        return out

    def mat_mat_u32(S_u32, M_u32):
        S, M = _c(S_u32, np.uint32), _c(M_u32, np.uint32)
        out = np.empty((S.shape[0], M.shape[1]), dtype=np.uint32)
        _nat.u32_matmat(out.ctypes.data, S.ctypes.data, M.ctypes.data, S.shape[0], M.shape[0], M.shape[1])
        return out

    _r = np.random.default_rng(0)                 # self-check against the NumPy kernels
    _D = _r.integers(-128, 128, size=(300, 520), dtype=np.int8)
    _M = _r.integers(0, Q, size=(64, 1100), dtype=np.uint32)
    _q = _r.integers(0, Q, size=(5, 300), dtype=np.uint32)
    _s = _r.integers(0, Q, size=(5, 64), dtype=np.uint32)
    assert np.array_equal(vec_mat_D(_q[0], _D), vec_mat_D_np(_q[0], _D)), "native s1_matvec mismatch"
    assert np.array_equal(vec_mat_u32(_s[0], _M), vec_mat_u32_np(_s[0], _M)), "native u32_vecmat mismatch"
    assert all(np.array_equal(r, vec_mat_D_np(q, _D)) for r, q in zip(mat_mat_D(_q, _D), _q)), "native s1_matmat mismatch"
    assert all(np.array_equal(r, vec_mat_u32_np(s, _M)) for r, s in zip(mat_mat_u32(_s, _M), _s)), "native u32_matmat mismatch"


def expand_A(seed: int, k: int):
    return np.random.Generator(np.random.PCG64(seed)).integers(0, Q, size=(N, k), dtype=np.uint32)


def gaussian_noise(k, rng):
    return np.rint(rng.normal(0.0, SIGMA, size=k)).astype(np.int64)


# ----------------------------------------------------------------------------- database construction
class S1Database:
    def __init__(self, m: int, members: list, real_tags_all: bool, rng):
        self.m = m
        self.K = _scalar_random()
        self.k = math.ceil(math.sqrt(m * L))             # balance |qu| = k and |ans| = w = j*L
        t0 = time.perf_counter()
        if real_tags_all:
            # every element gets a real OPRF tag (used for m <= 1e6)
            elems = members
            buckets = np.fromiter((h_bkt(x, self.k) for x in elems), dtype=np.int64, count=len(elems))
            tags = [oprf_eval_direct(self.K, x) for x in elems]
            loads = np.bincount(buckets, minlength=self.k)
            self.j = int(loads.max())
            self.w = self.j * L
            D = np.frombuffer(secrets.token_bytes(self.k * self.w), dtype=np.int8).reshape(self.k, self.w).copy()
            fill = np.zeros(self.k, dtype=np.int64)
            for b, t in zip(buckets.tolist(), tags):
                c = fill[b]; fill[b] += 1
                D[b, c * L:(c + 1) * L] = np.frombuffer(t, dtype=np.int8)
            self.tag_time = time.perf_counter() - t0
            self.tag_time_measured = True
        else:
            # Large m: bucket loads from an exact multinomial draw; non-test tags are replaced by
            # uniform bytes (identically distributed to PRF outputs / padding); real tags are
            # written for the test members only. Tag-generation time is extrapolated from a
            # measured per-element cost.
            loads = rng.multinomial(m, np.full(self.k, 1.0 / self.k))
            self.j = int(loads.max())
            self.w = self.j * L
            D = np.empty((self.k, self.w), dtype=np.int8)
            chunk = 1 << 26
            flat = D.reshape(-1)
            for i in range(0, flat.size, chunk):
                flat[i:i + chunk] = rng.integers(-128, 128, size=min(chunk, flat.size - i), dtype=np.int8)
            used = {}
            for x in members:
                b = h_bkt(x, self.k)
                c = used.get(b, 0); used[b] = c + 1
                D[b, c * L:(c + 1) * L] = np.frombuffer(oprf_eval_direct(self.K, x), dtype=np.int8)
            per = _per_tag_cost()
            self.tag_time = per * m
            self.tag_time_measured = False
        self.D = D
        self.seed = secrets.randbits(63)

    def setup_hint(self):
        A = expand_A(self.seed, self.k)
        t0 = time.perf_counter()
        H = mat_mat_AD(A, self.D)
        return A, H, time.perf_counter() - t0

    def answer(self, qu, P_blin):
        return vec_mat_D(qu, self.D), oprf_server(self.K, P_blin)


_PER_TAG = None


def _per_tag_cost(n=20000):
    global _PER_TAG
    if _PER_TAG is None:
        K = _scalar_random()
        xs = [secrets.token_bytes(16) for _ in range(n)]
        t0 = time.perf_counter()
        for x in xs:
            oprf_eval_direct(K, x)
        _PER_TAG = (time.perf_counter() - t0) / n
    return _PER_TAG


class S2HintServer:
    def __init__(self, A, M_hint, rng):
        self.A, self.H, self.rng = A, M_hint, rng

    def pack(self):
        s = self.rng.integers(0, Q, size=N, dtype=np.uint32)
        return vec_mat_u32(s, self.A), vec_mat_u32(s, self.H)   # (v, w) ; s discarded


# ----------------------------------------------------------------------------- client
def client_query(x: bytes, k: int, pack, rng):
    v, _ = pack
    b = h_bkt(x, k)
    e = gaussian_noise(k, rng)
    qu = (v.astype(np.int64) + e) % Q
    qu[b] = (qu[b] + DELTA) % Q
    a, P_blin = oprf_blind(x)
    return b, e, qu.astype(np.uint32), a, P_blin


def client_recover(x, b, pack, ans, a, Bv, j):
    _, w = pack
    diff = (ans.astype(np.int64) - w.astype(np.int64)) % Q
    row = (np.rint(diff / DELTA).astype(np.int64) % P).astype(np.uint8)
    tag = oprf_finalize(x, a, Bv)
    tags = row.reshape(j, L)
    hit = bool((tags == np.frombuffer(tag, dtype=np.uint8)).all(axis=1).any())
    # noise actually observed (for the empirical margin report)
    centred = diff - row.astype(np.int64).astype(np.int8).astype(np.int64) * DELTA
    centred = (centred + Q // 2) % Q - Q // 2
    return hit, row, int(np.abs(centred).max())


# ----------------------------------------------------------------------------- benchmark
def mean_sd(xs):
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)


def run(m: int, reps: int, n_test: int, rng, bw_gbps: float, rtt_ms: float):
    real_all = m <= 1_000_000
    if real_all:
        elems = [i.to_bytes(8, "little") for i in range(m)]
        members = elems
    else:
        members = [secrets.token_bytes(16) for _ in range(n_test)]
    print(f"[m={m:.0e}] building database (real tags for all: {real_all}) ...", flush=True)
    db = S1Database(m, members, real_all, rng)
    A, H, t_hint = db.setup_hint()
    s2 = S2HintServer(A, H, rng)

    tests_in = members[:n_test] if real_all else members
    tests_out = [secrets.token_bytes(16) for _ in range(n_test)]
    T = {k_: [] for k_ in ("pack", "c_query", "s1_lwe", "s1_oprf", "c_recover")}
    correct, max_noise = 0, 0
    trials = list(tests_in) + list(tests_out)
    n_runs = max(reps, len(trials))
    for r in range(n_runs):
        x = trials[r % len(trials)]
        truth = (r % len(trials)) < len(tests_in)
        t0 = time.perf_counter(); pk = s2.pack(); T["pack"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); b, e, qu, a, Pb = client_query(x, db.k, pk, rng); T["c_query"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ans = vec_mat_D(qu, db.D); T["s1_lwe"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); Bv = oprf_server(db.K, Pb); T["s1_oprf"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); hit, row, nz = client_recover(x, b, pk, ans, a, Bv, db.j); T["c_recover"].append(time.perf_counter() - t0)
        assert np.array_equal(row, db.D[b].view(np.uint8)), "row decryption failed"
        correct += int(hit == truth); max_noise = max(max_noise, nz)

    # exact communication (bytes)
    qu_B, ans_B, oprf_B = 4 * db.k, 4 * db.w, 32 + 32
    online_B = qu_B + ans_B + oprf_B
    pack_B = 4 * db.k + 4 * db.w
    hint_B = 4 * N * db.w
    # analytic noise bound
    Ed2 = (P * P - 1) / 12.0 + 0.25
    sd_noise = SIGMA * math.sqrt(db.k * Ed2)
    z = (DELTA / 2) / sd_noise
    log2_fail = math.log2(db.w) + math.log2(math.erfc(z / math.sqrt(2)) + 1e-300)

    online_compute = sum(statistics.mean(T[k_]) for k_ in ("c_query", "s1_lwe", "s1_oprf", "c_recover"))
    net = rtt_ms / 1000 + online_B * 8 / (bw_gbps * 1e9)
    res = dict(
        m=m, k=db.k, j=db.j, w=db.w, slack=db.j * db.k / m - 1,
        runs=n_runs, correct=correct, max_noise=max_noise, noise_sd=sd_noise, margin_sigmas=z,
        log2_row_fail=log2_fail,
        time={k_: mean_sd(v) for k_, v in T.items()},
        online_compute_s=online_compute, online_total_s=online_compute + net,
        comm_bytes=dict(qu=qu_B, ans=ans_B, oprf=oprf_B, online=online_B, pack=pack_B, hint_to_S2=hint_B,
                        simplepir_client_hint=hint_B),
        storage_bytes=dict(S1_D=db.k * db.w, S2_hint=hint_B, client_seed=32),
        offline=dict(tag_s=db.tag_time, tag_measured=db.tag_time_measured, hint_s=t_hint,
                     per_tag_s=_per_tag_cost()),
        update=dict(hint_delta_ops=N * L, full_rebuild_ops=N * db.k * db.w),
    )
    print(json.dumps(res, indent=1), flush=True)
    del db, A, H, s2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=float, default=[1e5, 1e6, 1e7, 1e8])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--tests", type=int, default=10, help="members and non-members queried per size")
    ap.add_argument("--bw-gbps", type=float, default=2.5)
    ap.add_argument("--rtt-ms", type=float, default=0.4)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    rng = np.random.default_rng(secrets.randbits(64))
    env = dict(python=sys.version.split()[0], numpy=np.__version__, cpu=platform.processor() or platform.machine(),
               cores=os.cpu_count(), bw_gbps=a.bw_gbps, rtt_ms=a.rtt_ms)
    out = dict(env=env, params=dict(N=N, q=Q, p=P, sigma=SIGMA, tag_bits=8 * TAG_BYTES, L=L), results=[])
    for s in a.sizes:
        out["results"].append(run(int(s), a.reps, a.tests, rng, a.bw_gbps, a.rtt_ms))
        json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
