#!/usr/bin/env python3
"""
Round-1 supplementary experiments for ASTRA (all measured on one database instance per size,
so that every number reported for a given m comes from the same session).

  core   : ASTRA per-phase times with warm-up; median / mean / sd / min over --reps queries.
  batch  : S1 answers B queries with one matrix-matrix product (same database as `core`).
  pack   : S2 pack generation with A and M_hint pre-split once, for batches of B packs.
  dpf    : replicated two-server baseline. Both servers hold the same tag matrix D; the client
           sends one DPF key (BGI16, 128-bit seeds) to each server, each server expands it to k
           selection bits and returns the XOR of the selected rows. OPRF with S1 as in ASTRA.
  build  : real offline phase. Every element gets a real 2HashDH tag, computed in parallel
           worker processes; rows are padded and randomly permuted as in Algorithm 1.
           With --real, `core`/`batch`/`pack`/`dpf` run on this fully real database.
  scale  : tag-generation throughput versus number of worker processes.

usage (smoke):  python bench_round1.py --sizes 1e5 --reps 6 --real --out smoke_round1.json
usage (paper):  python bench_round1.py --sizes 1e5 1e6 1e7 1e8 --reps 30 --real --out results_round1.json
"""
import argparse, hashlib, json, math, os, platform, secrets, statistics, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import astra_bench as A      # noqa: E402  shared primitives (OPRF, exact mod-2^32 linear algebra)
import bench_extra as X      # noqa: E402  batch_answer


def stats(xs):
    xs = [float(v) for v in xs]
    return dict(median=statistics.median(xs), mean=statistics.mean(xs),
                sd=statistics.stdev(xs) if len(xs) > 1 else 0.0, min=min(xs), max=max(xs), n=len(xs))


def elem(i: int) -> bytes:
    return i.to_bytes(8, "little")


# ============================================================ real, parallel offline phase
def _tag_chunk(args):
    """Worker: real OPRF tags and bucket indices for elements start..stop-1."""
    K, start, stop, k = args
    tags = bytearray()
    bkt = np.empty(stop - start, dtype=np.int32)
    for n, i in enumerate(range(start, stop)):
        x = elem(i)
        tags += A.oprf_eval_direct(K, x)
        bkt[n] = A.h_bkt(x, k)
    return start, bytes(tags), bkt.tobytes()


def parallel_tags(K, m, k, procs, chunk=20000):
    """All m tags (m x L uint8) and buckets (int32), computed by `procs` processes."""
    jobs = [(K, s, min(s + chunk, m), k) for s in range(0, m, chunk)]
    tags = np.empty((m, A.L), dtype=np.uint8)
    bkt = np.empty(m, dtype=np.int32)
    t0 = time.perf_counter()
    if procs == 1:
        it = map(_tag_chunk, jobs)
        for s, tb, bb in it:
            n = len(bb) // 4
            tags[s:s + n] = np.frombuffer(tb, dtype=np.uint8).reshape(n, A.L)
            bkt[s:s + n] = np.frombuffer(bb, dtype=np.int32)
    else:
        with Pool(procs) as pool:
            for s, tb, bb in pool.imap_unordered(_tag_chunk, jobs, chunksize=1):
                n = len(bb) // 4
                tags[s:s + n] = np.frombuffer(tb, dtype=np.uint8).reshape(n, A.L)
                bkt[s:s + n] = np.frombuffer(bb, dtype=np.int32)
    return tags, bkt, time.perf_counter() - t0


class DB:
    """Tag matrix with the interface the query code needs."""

    def __init__(self, m, rng, real, procs):
        self.m = m
        self.k = math.ceil(math.sqrt(m * A.L))
        self.real = real
        if real:
            self.K = A._scalar_random()
            tags, bkt, self.tag_s = parallel_tags(self.K, m, self.k, procs)
            self.tag_procs = procs
            t0 = time.perf_counter()
            loads = np.bincount(bkt, minlength=self.k)
            self.j = int(loads.max())
            self.w = self.j * A.L
            # Algorithm 1: pad every row to j tags with uniform strings, then permute the row.
            D = np.empty((self.k, self.w), dtype=np.int8)
            flat = D.reshape(-1)
            step = 1 << 26
            for i in range(0, flat.size, step):
                flat[i:i + step] = rng.integers(-128, 128, size=min(step, flat.size - i), dtype=np.int8)
            order = np.argsort(bkt, kind="stable")
            sb = bkt[order]
            first = np.concatenate(([0], np.cumsum(loads)[:-1]))
            rank = np.arange(m, dtype=np.int64) - first[sb]            # position inside its bucket
            slots = rng.permuted(np.tile(np.arange(self.j, dtype=np.int16), (self.k, 1)), axis=1)
            slot = slots[sb, rank].astype(np.int64)
            D.view(np.uint8).reshape(self.k, self.j, A.L)[sb, slot] = tags[order]
            self.matrix_s = time.perf_counter() - t0
            del tags, bkt, order, sb, rank, slots, slot
            self.D = D
            self.members = lambda n: [elem(int(i)) for i in rng.integers(0, m, size=n)]
        else:
            mem = [secrets.token_bytes(16) for _ in range(64)]
            d = A.S1Database(m, mem, False, rng)
            self.K, self.D, self.j, self.w = d.K, d.D, d.j, d.w
            self.tag_s, self.tag_procs, self.matrix_s = d.tag_time, 0, 0.0
            self.members = lambda n: [mem[i % len(mem)] for i in range(n)]
        self.seed = secrets.randbits(63)

    def hint(self):
        Am = A.expand_A(self.seed, self.k)
        t0 = time.perf_counter()
        H = A.mat_mat_AD(Am, self.D)
        return Am, H, time.perf_counter() - t0


# ============================================================ S2 with pre-split operands
class S2Fast:
    """Hint server that splits [A | M_hint] into 16-bit halves once instead of once per pack."""

    def __init__(self, Am, H, rng):
        self.k = Am.shape[1]
        self.rng = rng
        t0 = time.perf_counter()
        M = np.concatenate([Am, H], axis=1)
        self.Mlo, self.Mhi = A._split(M)
        self.setup_s = time.perf_counter() - t0
        self.extra_bytes = self.Mlo.nbytes + self.Mhi.nbytes

    def packs(self, B):
        S = self.rng.integers(0, A.Q, size=(B, A.N), dtype=np.uint32)
        slo, shi = A._split(S)
        t0 = slo @ self.Mlo
        t1 = slo @ self.Mhi + shi @ self.Mlo
        r0 = np.mod(t0, float(A.Q)).astype(np.uint64)
        r1 = np.mod(t1, float(1 << 16)).astype(np.uint64)
        out = ((r0 + (r1 << np.uint64(16))) & A.MASK32).astype(np.uint32)
        return out[:, :self.k], out[:, self.k:], S


# ============================================================ DPF (Boyle-Gilboa-Ishai 2016), bit output
def _prg(s: int):
    d = hashlib.blake2b(s.to_bytes(16, "little"), digest_size=34).digest()
    return int.from_bytes(d[:16], "little"), d[32] & 1, int.from_bytes(d[16:32], "little"), d[33] & 1


def dpf_gen(alpha: int, n: int):
    s = [secrets.randbits(128), secrets.randbits(128)]
    root = tuple(s)
    t = [0, 1]
    cws = []
    for i in range(n):
        a = (alpha >> (n - 1 - i)) & 1
        g = [_prg(s[0]), _prg(s[1])]                       # (sL, tL, sR, tR)
        lose = 0 if a else 2                               # offset of the off-path child
        scw = g[0][lose] ^ g[1][lose]
        tlcw = g[0][1] ^ g[1][1] ^ a ^ 1
        trcw = g[0][3] ^ g[1][3] ^ a
        cws.append((scw, tlcw, trcw))
        keep = 2 if a else 0
        tcw = trcw if a else tlcw
        for b in (0, 1):
            sk, tk = g[b][keep], g[b][keep + 1]
            s[b], t[b] = sk ^ (scw if t[b] else 0), tk ^ (t[b] & tcw)
    return (root[0], 0, cws), (root[1], 1, cws)


def dpf_key_bytes(n: int) -> int:
    return 16 + n * 16 + (2 * n + 7) // 8


def dpf_eval_all(key, k: int):
    """Selection bits for indices 0..k-1 (only the needed part of the tree is expanded)."""
    s0, t0, cws = key
    n = len(cws)
    S, T = [s0], [t0]
    for lvl, (scw, tl, tr) in enumerate(cws):
        need = -(-k // (1 << (n - lvl - 1)))               # nodes needed at the next level
        nS, nT = [], []
        for s, t in zip(S, T):
            sl, btl, sr, btr = _prg(s)
            if t:
                sl ^= scw; sr ^= scw; btl ^= tl; btr ^= tr
            nS.append(sl); nS.append(sr); nT.append(btl); nT.append(btr)
        S, T = nS[:need], nT[:need]
    return np.array(T[:k], dtype=bool)


def xor_rows(D64, mask, block=1024):
    acc = np.zeros(D64.shape[1], dtype=np.uint64)
    for i in range(0, D64.shape[0], block):
        sel = mask[i:i + block]
        if sel.any():
            acc ^= np.bitwise_xor.reduce(D64[i:i + block][sel], axis=0)
    return acc


# ============================================================ experiments
def one_query(db, pk, x, truth, rng, T):
    t0 = time.perf_counter(); b, e, qu, a, Pb = A.client_query(x, db.k, pk, rng); T["c_query"].append(time.perf_counter() - t0)
    t0 = time.perf_counter(); ans = A.vec_mat_D(qu, db.D); T["s1_lwe"].append(time.perf_counter() - t0)
    t0 = time.perf_counter(); Bv = A.oprf_server(db.K, Pb); T["s1_oprf"].append(time.perf_counter() - t0)
    t0 = time.perf_counter(); hit, row, nz = A.client_recover(x, b, pk, ans, a, Bv, db.j); T["c_recover"].append(time.perf_counter() - t0)
    assert np.array_equal(row, db.D[b].view(np.uint8)), "row decryption failed"
    return int(hit == truth), nz


def run_size(m, a, rng):
    print(f"[m={m:.0e}] building database (real={a.real}, procs={a.procs}) ...", flush=True)
    db = DB(m, rng, a.real, a.procs)
    Am, H, hint_s = db.hint()
    res = dict(m=m, k=db.k, j=db.j, w=db.w, real_tags=db.real,
               offline=dict(tag_s=db.tag_s, tag_procs=db.tag_procs, matrix_s=db.matrix_s, hint_s=hint_s),
               bytes=dict(qu=4 * db.k, ans=4 * db.w, oprf=64, online=4 * db.k + 4 * db.w + 64,
                          pack=4 * db.k + 4 * db.w, S2_hint=4 * A.N * db.w, S1_D=db.k * db.w))
    half = max(a.reps // 2, 1)
    tests = [(x, True) for x in db.members(half)] + [(secrets.token_bytes(16), False) for _ in range(half)]

    if "core" in a.exp:
        s2 = A.S2HintServer(Am, H, rng)
        T = {n: [] for n in ("pack", "c_query", "s1_lwe", "s1_oprf", "c_recover")}
        W = {n: [] for n in T}
        for x, tr in tests[:2]:                                   # warm-up, not recorded
            one_query(db, s2.pack(), x, tr, rng, W)
        ok, mx = 0, 0
        for x, tr in tests:
            t0 = time.perf_counter(); pk = s2.pack(); T["pack"].append(time.perf_counter() - t0)
            c, nz = one_query(db, pk, x, tr, rng, T)
            ok += c; mx = max(mx, nz)
        res["core"] = dict(time={n: stats(v) for n, v in T.items()}, correct=ok, of=len(tests), max_noise=mx)
        print(json.dumps(res["core"]), flush=True)

    if "batch" in a.exp:
        s2 = A.S2HintServer(Am, H, rng)
        out = []
        for Bn in a.batches:
            xs = [tests[i % len(tests)] for i in range(Bn)]
            packs = [s2.pack() for _ in range(Bn)]
            qs = [A.client_query(x, db.k, pk, rng) for (x, _), pk in zip(xs, packs)]
            QU = np.stack([q[2] for q in qs])
            X.batch_answer(A, QU, db.D)                           # warm-up
            ts = []
            for _ in range(a.batch_reps):
                t0 = time.perf_counter(); ANS = X.batch_answer(A, QU, db.D); ts.append(time.perf_counter() - t0)
            ok = 0
            for i, ((x, tr), pk, q) in enumerate(zip(xs, packs, qs)):
                b, e, qu, al, Pb = q
                hit, row, _ = A.client_recover(x, b, pk, ANS[i], al, A.oprf_server(db.K, Pb), db.j)
                ok += int(hit == tr and np.array_equal(row, db.D[b].view(np.uint8)))
            r = dict(B=Bn, total=stats(ts), per_query_ms=1e3 * statistics.median(ts) / Bn, correct=ok, of=Bn)
            print("batch", json.dumps(r), flush=True); out.append(r)
        res["batch"] = out

    if "pack" in a.exp and A.KERNEL == "native":
        # native S2: a batch of B packs is one matrix-matrix product with A and with M_hint, no extra memory
        S = rng.integers(0, A.Q, size=(2, A.N), dtype=np.uint32)
        assert np.array_equal(A.mat_mat_u32(S, Am)[0], A.vec_mat_u32_np(S[0], Am)) and \
            np.array_equal(A.mat_mat_u32(S, H)[1], A.vec_mat_u32_np(S[1], H)), "pack mismatch"
        out = []
        for Bn in a.batches:
            ts = []
            for _ in range(a.batch_reps):
                S = rng.integers(0, A.Q, size=(Bn, A.N), dtype=np.uint32)
                t0 = time.perf_counter(); A.mat_mat_u32(S, Am); A.mat_mat_u32(S, H); ts.append(time.perf_counter() - t0)
            r = dict(B=Bn, total=stats(ts), per_pack_ms=1e3 * statistics.median(ts) / Bn)
            print("pack", json.dumps(r), flush=True); out.append(r)
        res["pack"] = dict(presplit_setup_s=0.0, presplit_extra_bytes=0, runs=out)
    elif "pack" in a.exp:
        f = S2Fast(Am, H, rng)
        v, z, S = f.packs(2)
        assert np.array_equal(v[0], A.vec_mat_u32(S[0], Am)) and np.array_equal(z[1], A.vec_mat_u32(S[1], H)), "pack mismatch"
        out = []
        for Bn in a.batches:
            ts = []
            for _ in range(a.batch_reps):
                t0 = time.perf_counter(); f.packs(Bn); ts.append(time.perf_counter() - t0)
            r = dict(B=Bn, total=stats(ts), per_pack_ms=1e3 * statistics.median(ts) / Bn)
            print("pack", json.dumps(r), flush=True); out.append(r)
        res["pack"] = dict(presplit_setup_s=f.setup_s, presplit_extra_bytes=f.extra_bytes, runs=out)
        del f

    if "dpf" in a.exp and db.w % 8 == 0:
        n = max(1, math.ceil(math.log2(db.k)))
        D64 = db.D.view(np.uint64)
        T = {x: [] for x in ("c_gen", "srv_expand", "srv_scan", "s1_oprf", "c_recover")}
        ok = 0
        for r, (x, tr) in enumerate([tests[0]] + tests):          # first iteration is warm-up
            t0 = time.perf_counter()
            b = A.h_bkt(x, db.k); k0, k1 = dpf_gen(b, n); al, Pb = A.oprf_blind(x)
            tg = time.perf_counter() - t0
            t0 = time.perf_counter(); m0 = dpf_eval_all(k0, db.k); te = time.perf_counter() - t0
            t0 = time.perf_counter(); r0 = xor_rows(D64, m0); ts = time.perf_counter() - t0
            r1 = xor_rows(D64, dpf_eval_all(k1, db.k))            # second server, in parallel
            t0 = time.perf_counter(); Bv = A.oprf_server(db.K, Pb); to = time.perf_counter() - t0
            t0 = time.perf_counter()
            row = (r0 ^ r1).view(np.uint8)
            tag = A.oprf_finalize(x, al, Bv)
            hit = bool((row.reshape(db.j, A.L) == np.frombuffer(tag, dtype=np.uint8)).all(axis=1).any())
            tc = time.perf_counter() - t0
            assert np.array_equal(row, db.D[b].view(np.uint8)), "dpf: row reconstruction failed"
            if r:
                for nme, v in zip(T, (tg, te, ts, to, tc)):
                    T[nme].append(v)
                ok += int(hit == tr)
        kb = dpf_key_bytes(n)
        res["dpf"] = dict(time={x: stats(v) for x, v in T.items()}, correct=ok, of=len(tests), domain_bits=n,
                          bytes=dict(key=kb, upload=2 * kb + 32, answer_per_server=db.w,
                                     online=2 * kb + 2 * db.w + 64, S2_storage=db.k * db.w))
        print("dpf", json.dumps(res["dpf"]), flush=True)
    return res


def exp_scale(m, procs_list):
    K = A._scalar_random()
    k = math.ceil(math.sqrt(m * A.L))
    out = []
    for p in procs_list:
        _, _, t = parallel_tags(K, m, k, p)
        r = dict(m=m, procs=p, seconds=t, us_per_tag=1e6 * t / m)
        print("scale", json.dumps(r), flush=True); out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=float, default=[1e5, 1e6, 1e7, 1e8])
    ap.add_argument("--exp", nargs="+", default=["core", "batch", "pack", "dpf"])
    ap.add_argument("--reps", type=int, default=30, help="queries per size (half members, half non-members)")
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16, 64])
    ap.add_argument("--batch-reps", type=int, default=5)
    ap.add_argument("--real", action="store_true", help="real OPRF tag for every element (parallel)")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--scale-m", type=float, default=0, help="run the tag-throughput scaling test at this size")
    ap.add_argument("--scale-procs", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", default="results_round1.json")
    a = ap.parse_args()
    rng = np.random.default_rng(secrets.randbits(64))
    out = dict(env=dict(python=sys.version.split()[0], numpy=np.__version__, cpu=platform.processor(),
                        cores=os.cpu_count(), blas_threads=os.environ.get("OPENBLAS_NUM_THREADS", "default"),
                        kernel=A.KERNEL),
               params=dict(N=A.N, q=A.Q, p=A.P, sigma=A.SIGMA, tag_bits=8 * A.TAG_BYTES), results=[])
    if a.scale_m:
        out["scale"] = exp_scale(int(a.scale_m), a.scale_procs)
        json.dump(out, open(a.out, "w"), indent=1)
    for s in a.sizes:
        out["results"].append(run_size(int(s), a, rng))
        json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
