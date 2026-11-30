#!/usr/bin/env python3
"""
Additional ASTRA experiments (all measured, nothing simulated).

  batch   : S1 answers B queries at once (one matrix-matrix product); amortised time per query.
  threads : S1 answer time vs number of BLAS threads (run in a fresh process per thread count).
  noise   : empirical decryption noise eta = ans - z - Delta*D[b,:] over many queries vs theory.
  taglen  : end-to-end ASTRA runs for tag lengths 32/64/128 bits (measured comm/time, correctness).

usage: python bench_extra.py --exp batch noise taglen threads --out results_extra.json
"""
import argparse, json, math, os, secrets, statistics, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def stats(xs):
    xs = list(xs)
    return dict(mean=statistics.mean(xs), sd=statistics.stdev(xs) if len(xs) > 1 else 0.0, n=len(xs))


def batch_answer(A, QU_u32, D_i8, block=2048):
    """ANS = QU * D mod q for a batch QU of shape (B, k)."""
    if getattr(A, "KERNEL", "numpy") == "native":
        return A.mat_mat_D(QU_u32, D_i8)
    Bn, k = QU_u32.shape
    u = QU_u32.astype(np.uint64)
    lo = (u & np.uint64(0xFFFF)).astype(np.float64)
    hi = (u >> np.uint64(16)).astype(np.float64)
    Qm = np.vstack([lo, hi])                       # (2B, k)
    acc = np.zeros((2 * Bn, D_i8.shape[1]))
    for i in range(0, k, block):
        acc += Qm[:, i:i + block] @ D_i8[i:i + block].astype(np.float64)
    return A._combine(acc[:Bn], acc[Bn:])


def exp_batch(A, sizes, batches, reps, rng):
    out = []
    for m in sizes:
        members = [secrets.token_bytes(16) for _ in range(max(batches))]
        db = A.S1Database(m, members, False, rng)
        Am, H, _ = db.setup_hint()
        s2 = A.S2HintServer(Am, H, rng)
        for Bn in batches:
            xs = [members[i % len(members)] for i in range(Bn)]
            packs = [s2.pack() for _ in range(Bn)]
            qs = [A.client_query(x, db.k, pk, rng) for x, pk in zip(xs, packs)]
            QU = np.stack([q[2] for q in qs])
            times = []
            for _ in range(reps):
                t0 = time.perf_counter(); ANS = batch_answer(A, QU, db.D); times.append(time.perf_counter() - t0)
            # correctness of every answer in the batch
            ok = 0
            for i, (x, pk, q) in enumerate(zip(xs, packs, qs)):
                b, e, qu, a, Pb = q
                Bv = A.oprf_server(db.K, Pb)
                hit, row, _ = A.client_recover(x, b, pk, ANS[i], a, Bv, db.j)
                ok += int(hit and np.array_equal(row, db.D[b].view(np.uint8)))
            r = dict(m=m, B=Bn, total=stats(times), per_query_ms=1e3 * statistics.mean(times) / Bn, correct=ok, of=Bn)
            print(json.dumps(r), flush=True); out.append(r)
        del db, Am, H, s2
    return out


def exp_noise(A, m, queries, rng):
    members = [secrets.token_bytes(16) for _ in range(8)]
    db = A.S1Database(m, members, False, rng)
    Am, H, _ = db.setup_hint()
    s2 = A.S2HintServer(Am, H, rng)
    etas = []
    for i in range(queries):
        x = members[i % len(members)] if i % 2 == 0 else secrets.token_bytes(16)
        pk = s2.pack()
        b, e, qu, a, Pb = A.client_query(x, db.k, pk, rng)
        ans = A.vec_mat_D(qu, db.D)
        diff = (ans.astype(np.int64) - pk[1].astype(np.int64)) % A.Q
        eta = (diff - db.D[b].astype(np.int64) * A.DELTA + A.Q // 2) % A.Q - A.Q // 2
        etas.append(eta)
    E = np.concatenate(etas).astype(np.float64)
    Ed2 = float(np.mean(db.D.astype(np.float64) ** 2))
    kappa = math.sqrt(2 * A.SIGMA ** 2 + 0.5)
    hist, edges = np.histogram(E, bins=81)
    r = dict(m=m, k=db.k, w=db.w, queries=queries, samples=int(E.size), emp_sd=float(E.std()),
             pred_sd=float(A.SIGMA * math.sqrt(db.k * Ed2)), max_abs=float(np.abs(E).max()),
             subg_bound_sd=float(kappa * (A.P / 2) * math.sqrt(db.k)), threshold=A.DELTA / 2,
             hist=hist.tolist(), edges=edges.tolist())
    print(json.dumps({k: v for k, v in r.items() if k not in ("hist", "edges")}), flush=True)
    return r


def exp_taglen(A, m, tag_bytes_list, reps, rng):
    out = []
    for tb in tag_bytes_list:
        A.TAG_BYTES = tb; A.L = tb
        r = A.run(m, reps, max(reps // 2, 1), rng, 1.0, 0.5)
        r["tag_bits"] = 8 * tb
        out.append(r)
    A.TAG_BYTES = 8; A.L = 8
    return out


def exp_threads_child(m, reps):
    import astra_bench as A
    rng = np.random.default_rng(secrets.randbits(64))
    members = [secrets.token_bytes(16)]
    db = A.S1Database(m, members, False, rng)
    qu = rng.integers(0, A.Q, size=db.k, dtype=np.uint32)
    A.vec_mat_D(qu, db.D)  # warm-up
    times = []
    for _ in range(reps):
        t0 = time.perf_counter(); A.vec_mat_D(qu, db.D); times.append(time.perf_counter() - t0)
    print("RESULT " + json.dumps(stats(times)), flush=True)


def exp_threads(sizes, threads, reps):
    out = []
    for m in sizes:
        for t in threads:
            env = dict(os.environ)
            for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env[v] = str(t)
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child-threads", str(m), str(reps)],
                               env=env, capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print("thread run failed", t, p.stderr[-500:], flush=True); continue
            r = dict(m=m, threads=t, **json.loads(line[0][7:]))
            print(json.dumps(r), flush=True); out.append(r)
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child-threads":
        exp_threads_child(int(sys.argv[2]), int(sys.argv[3])); return
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["batch", "noise", "taglen", "threads"])
    ap.add_argument("--out", default="results_extra.json")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    import astra_bench as A
    rng = np.random.default_rng(secrets.randbits(64))
    res = {}
    q = a.quick
    if "batch" in a.exp:
        res["batch"] = exp_batch(A, [10 ** 5] if q else [10 ** 7, 10 ** 8], [1, 2, 4] if q else [1, 4, 16, 64], 2 if q else 5, rng)
        json.dump(res, open(a.out, "w"), indent=1)
    if "noise" in a.exp:
        res["noise"] = exp_noise(A, 10 ** 5 if q else 10 ** 7, 6 if q else 200, rng)
        json.dump(res, open(a.out, "w"), indent=1)
    if "taglen" in a.exp:
        res["taglen"] = exp_taglen(A, 10 ** 5 if q else 10 ** 7, [4, 8, 16], 4 if q else 20, rng)
        json.dump(res, open(a.out, "w"), indent=1)
    if "threads" in a.exp:
        res["threads"] = exp_threads([10 ** 5] if q else [10 ** 8], [1, 2] if q else [1, 2, 4, 8], 2 if q else 5)
        json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
