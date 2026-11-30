#!/usr/bin/env python3
"""
Baselines measured on the same machine and code base as ASTRA.

  prev  : our three-server protocol (Hu, Ye, Li, ICIC 2025), re-implemented from its Section 3:
          256-bit prime field (p = 2^255 - 19), hash-prefix partitioning (n = ceil(log2 sqrt m)),
          encrypted prefix list, additive secret sharing of the unit vector to S1/S2,
          row reconstruction + OPRF + Bloom filter (FPR 1e-9, 7 hashes) at S3, OPRF with the client.
          S1 and S2 run in parallel on separate machines, so the critical path counts one of them.
  onesrv: single-server variant of ASTRA in the SimplePIR style: the client downloads M_hint once
          and builds the pack (s*A, s*M_hint) itself before each query.
  psi   : OPRF-based unbalanced PSI with set download (server publishes all m tags once; each query
          is one OPRF evaluation and a local lookup).

usage: python baselines.py --sizes 1e5 1e6 1e7 1e8 --reps 10 --out results_baselines.json
"""
import argparse, hashlib, json, math, os, platform, secrets, statistics, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astra_bench as A  # noqa: E402  (shared primitives: OPRF, LWE linear algebra)

P255 = (1 << 255) - 19
LIMBS = 16                      # 16 x 16-bit limbs = 256 bits
BF_FPR, BF_HASHES = 1e-9, 7
EPL_ENTRY = 24                  # 8-byte nonce + 16-byte block per encrypted-prefix entry


def mean(xs):
    return statistics.mean(xs)


# ============================================================ prev: three-server protocol
def _to_limbs(vals):
    """list of python ints (< 2^256) -> (LIMBS, n) uint16 array."""
    n = len(vals)
    out = np.zeros((LIMBS, n), dtype=np.uint16)
    b = b"".join(v.to_bytes(32, "little") for v in vals)
    arr = np.frombuffer(b, dtype=np.uint16).reshape(n, LIMBS).T
    out[:] = arr
    return out


def _from_limb_sums(S):
    """S: (2*LIMBS-1, c) uint64 coefficients of 2^(16 d). Returns python ints mod P255."""
    c = S.shape[1]
    carry = np.zeros(c, dtype=np.uint64)
    limbs = []
    for d in range(S.shape[0]):
        t = S[d] + carry
        limbs.append((t & np.uint64(0xFFFF)).astype(np.uint16))
        carry = t >> np.uint64(16)
    # remaining carry (< 2^64) goes above limb 2*LIMBS-2
    arr = np.stack(limbs).T.copy()  # (c, 31) uint16
    res = []
    for i in range(c):
        v = int.from_bytes(arr[i].tobytes(), "little") + (int(carry[i]) << (16 * S.shape[0]))
        res.append(v % P255)
    return res


def vec_mat_p(W_limbs, M_limbs, block=1024):
    """sum_i W[i] * M[i, :] mod P255 with W given as (LIMBS, k) uint16 and M as LIMBS arrays (k, j) uint16."""
    k = W_limbs.shape[1]
    j = M_limbs[0].shape[1]
    Wf = W_limbs.astype(np.float64)                      # (16, k)
    S = np.zeros((2 * LIMBS - 1, j), dtype=np.uint64)
    for b in range(LIMBS):
        G = np.zeros((LIMBS, j))
        Mb = M_limbs[b]
        for i in range(0, k, block):
            G += Wf[:, i:i + block] @ Mb[i:i + block].astype(np.float64)
        # each entry < k * 2^32 <= 2^47, exact in float64
        Gi = G.astype(np.uint64)
        S[b:b + LIMBS] += Gi
    return _from_limb_sums(S)


def _h256(x: bytes) -> int:
    return int.from_bytes(hashlib.sha256(b"PREV-h0|" + x).digest(), "big") % P255


def _stream(key: bytes, nonce: bytes) -> bytes:
    return hashlib.sha256(b"PREV-E|" + key + nonce).digest()[:16]


class BloomFilter:
    def __init__(self, n):
        self.t = max(64, int(math.ceil(-n * math.log(BF_FPR) / (math.log(2) ** 2))))
        self.bits = np.zeros((self.t + 7) // 8, dtype=np.uint8)

    def _idx(self, v: bytes):
        d = hashlib.sha512(b"BF|" + v).digest()
        return [int.from_bytes(d[8 * i:8 * i + 8], "little") % self.t for i in range(BF_HASHES)]

    def add(self, v):
        for i in self._idx(v):
            self.bits[i >> 3] |= np.uint8(1 << (i & 7))

    def __contains__(self, v):
        return all(self.bits[i >> 3] & (1 << (i & 7)) for i in self._idx(v))

    def nbytes(self):
        return self.bits.nbytes


def run_prev(m, reps, n_test, rng):
    t_off = time.perf_counter()
    nbits = math.ceil(math.log2(math.sqrt(m)))
    k = 1 << nbits
    real = m <= 1_000_000
    members = [i.to_bytes(8, "little") for i in range(m)] if real else [secrets.token_bytes(16) for _ in range(n_test)]
    pref = lambda h: h >> (255 - nbits)            # first n bits of a 255-bit value
    if real:
        hs = [_h256(x) for x in members]
        rows = {}
        for h in hs:
            rows.setdefault(pref(h), []).append(h)
        j = max(len(v) for v in rows.values())
        M_limbs = [np.frombuffer(secrets.token_bytes(k * j * 2), dtype=np.uint16).reshape(k, j).copy() for _ in range(LIMBS)]
        M_limbs[LIMBS - 1] &= np.uint16(0x7FFF)
        for r, lst in rows.items():
            L_ = _to_limbs(lst)
            for b in range(LIMBS):
                M_limbs[b][r, :len(lst)] = L_[b]
        row_of = lambda x: pref(_h256(x))
    else:
        loads = rng.multinomial(m, np.full(k, 1.0 / k))
        j = int(loads.max())
        M_limbs = []
        for b in range(LIMBS):
            Mb = rng.integers(0, 1 << 16, size=(k, j), dtype=np.uint16)
            if b == LIMBS - 1:
                Mb &= np.uint16(0x7FFF)
            M_limbs.append(Mb)
        used = {}
        for x in members:
            h = _h256(x); r = pref(h); c = used.get(r, 0); used[r] = c + 1
            L_ = _to_limbs([h])
            for b in range(LIMBS):
                M_limbs[b][r, c] = L_[b][0]
        row_of = lambda x: pref(_h256(x))
    # encrypted prefix list (prefix i -> row index i, rows indexed by prefix value)
    epl = []
    for i in range(k):
        key = hashlib.sha256(b"PREV-K|" + i.to_bytes(4, "big")).digest()[:16]
        nonce = secrets.token_bytes(8)
        pt = i.to_bytes(4, "big") + i.to_bytes(4, "big") + b"\x00" * 8
        epl.append((nonce, bytes(a ^ b for a, b in zip(pt, _stream(key, nonce)))))
    offline_s = time.perf_counter() - t_off

    T = {k_: [] for k_ in ("c_index", "c_share", "s12_mul", "s3_reconstruct", "s3_oprf_bf", "c_oprf_check")}
    correct = 0
    tests = [(x, True) for x in members[:n_test]] + [(secrets.token_bytes(16), False) for _ in range(n_test)]
    runs = max(reps, len(tests))
    bf_bytes = 0
    for r in range(runs):
        x, truth = tests[r % len(tests)]
        # client: index retrieval by trial decryption of the encrypted prefix list
        t0 = time.perf_counter()
        h = _h256(x); hp = pref(h)
        key = hashlib.sha256(b"PREV-K|" + hp.to_bytes(4, "big")).digest()[:16]
        b = None
        for (nonce, ct) in epl:
            pt = bytes(a ^ c for a, c in zip(ct, _stream(key, nonce)))
            if pt[:4] == hp.to_bytes(4, "big") and pt[8:] == b"\x00" * 8:
                b = int.from_bytes(pt[4:8], "big"); break
        T["c_index"].append(time.perf_counter() - t0)
        # client: additive shares of the unit vector
        t0 = time.perf_counter()
        K = [secrets.randbelow(P255) for _ in range(k)]
        W2 = [(-v) % P255 for v in K]; W2[b] = (W2[b] + 1) % P255
        W1L, W2L = _to_limbs(K), _to_limbs(W2)
        T["c_share"].append(time.perf_counter() - t0)
        # S1 (and S2 in parallel): R_i = W_i * M
        t0 = time.perf_counter(); R1 = vec_mat_p(W1L, M_limbs); t1 = time.perf_counter() - t0
        R2 = vec_mat_p(W2L, M_limbs)
        T["s12_mul"].append(t1)
        # S3: reconstruct row, OPRF every element, Bloom filter
        t0 = time.perf_counter()
        R = [(a + c) % P255 for a, c in zip(R1, R2)]
        T["s3_reconstruct"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        sk = A._scalar_random()
        bf = BloomFilter(j)
        for v in R:
            bf.add(A.oprf_eval_direct(sk, v.to_bytes(32, "big")))
        bf_bytes = bf.nbytes()
        T["s3_oprf_bf"].append(time.perf_counter() - t0)
        # client <-> S3 OPRF and Bloom-filter check
        t0 = time.perf_counter()
        a, Pb = A.oprf_blind(h.to_bytes(32, "big"))
        Bv = A.oprf_server(sk, Pb)
        tag = A.oprf_finalize(h.to_bytes(32, "big"), a, Bv)
        hit = tag in bf
        T["c_oprf_check"].append(time.perf_counter() - t0)
        # correctness: reconstructed row equals the true row
        true_row = _from_limb_sums(np.vstack([np.stack([M_limbs[bb][b].astype(np.uint64) for bb in range(LIMBS)]),
                                              np.zeros((LIMBS - 1, j), dtype=np.uint64)]))
        assert R == true_row, "prev: row reconstruction failed"
        correct += int(hit == truth)

    comm = dict(epl=k * EPL_ENTRY, shares=2 * k * 32, rows_to_s3=2 * j * 32, bf=bf_bytes, oprf=64)
    comm["online"] = sum(comm.values())
    comm["client"] = comm["epl"] + comm["shares"] + comm["bf"] + comm["oprf"]
    crit = (mean(T["c_index"]) + mean(T["c_share"]) + mean(T["s12_mul"]) + mean(T["s3_reconstruct"])
            + mean(T["s3_oprf_bf"]) + mean(T["c_oprf_check"]))
    return dict(m=m, k=k, j=j, runs=runs, correct=correct, time={k_: mean(v) for k_, v in T.items()},
                online_compute_s=crit, comm_bytes=comm, rounds=3, offline_s=offline_s,
                client_download_bytes=0, client_storage_bytes=0)


# ============================================================ onesrv: SimplePIR-style variant
def run_onesrv(m, reps, n_test, rng):
    members = [secrets.token_bytes(16) for _ in range(n_test)]
    db = A.S1Database(m, members, False, rng)   # timing only; tags of test members are real
    Amat, H, _ = db.setup_hint()
    T = {k_: [] for k_ in ("c_pack", "c_query", "s_lwe", "s_oprf", "c_recover")}
    correct = 0
    tests = [(x, True) for x in members] + [(secrets.token_bytes(16), False) for _ in range(n_test)]
    runs = max(reps, len(tests))
    for r in range(runs):
        x, truth = tests[r % len(tests)]
        t0 = time.perf_counter()
        s = rng.integers(0, A.Q, size=A.N, dtype=np.uint32)
        pk = (A.vec_mat_u32(s, Amat), A.vec_mat_u32(s, H))      # client-side, needs A and M_hint
        T["c_pack"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); b, e, qu, a, Pb = A.client_query(x, db.k, pk, rng); T["c_query"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ans = A.vec_mat_D(qu, db.D); T["s_lwe"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); Bv = A.oprf_server(db.K, Pb); T["s_oprf"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); hit, _, _ = A.client_recover(x, b, pk, ans, a, Bv, db.j); T["c_recover"].append(time.perf_counter() - t0)
        correct += int(hit == truth)
    comm_online = 4 * db.k + 4 * db.w + 64
    return dict(m=m, k=db.k, w=db.w, runs=runs, correct=correct, time={k_: mean(v) for k_, v in T.items()},
                online_compute_s=sum(mean(v) for v in T.values()), comm_bytes=dict(online=comm_online),
                rounds=1, client_download_bytes=4 * A.N * db.w, client_storage_bytes=4 * A.N * db.w + 4 * A.N * db.k)


# ============================================================ psi: OPRF-based PSI with set download
def run_psi(m, reps, n_test, rng):
    K = A._scalar_random()
    members = [secrets.token_bytes(16) for _ in range(n_test)]
    tags = set(A.oprf_eval_direct(K, x) for x in members)      # lookup cost is O(1) in the set size
    T = {k_: [] for k_ in ("c_blind", "s_oprf", "c_finalize_lookup")}
    correct = 0
    tests = [(x, True) for x in members[:n_test]] + [(secrets.token_bytes(16), False) for _ in range(n_test)]
    runs = max(reps, len(tests))
    for r in range(runs):
        x, truth = tests[r % len(tests)]
        t0 = time.perf_counter(); a, Pb = A.oprf_blind(x); T["c_blind"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); Bv = A.oprf_server(K, Pb); T["s_oprf"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); hit = A.oprf_finalize(x, a, Bv) in tags; T["c_finalize_lookup"].append(time.perf_counter() - t0)
        correct += int(hit == truth)
    return dict(m=m, runs=runs, correct=correct, time={k_: mean(v) for k_, v in T.items()},
                online_compute_s=sum(mean(v) for v in T.values()), comm_bytes=dict(online=64), rounds=1,
                client_download_bytes=8 * m, client_storage_bytes=8 * m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=float, default=[1e5, 1e6, 1e7, 1e8])
    ap.add_argument("--schemes", nargs="+", default=["prev", "onesrv", "psi"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--tests", type=int, default=5)
    ap.add_argument("--out", default="results_baselines.json")
    a = ap.parse_args()
    rng = np.random.default_rng(secrets.randbits(64))
    out = dict(env=dict(python=sys.version.split()[0], numpy=np.__version__, cpu=platform.processor(), cores=os.cpu_count(),
                        kernel=getattr(A, "KERNEL", "numpy")),
               results={s: [] for s in a.schemes})
    fn = dict(prev=run_prev, onesrv=run_onesrv, psi=run_psi)
    for s in a.schemes:
        for m in a.sizes:
            print(f"[{s} m={m:.0e}] ...", flush=True)
            r = fn[s](int(m), a.reps, a.tests, rng)
            print(json.dumps(r), flush=True)
            out["results"][s].append(r)
            json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
