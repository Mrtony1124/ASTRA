#!/usr/bin/env python3
"""
ASTRA over TCP: the client, S1 and S2 run as three processes on one machine and talk over loopback sockets.

  setup : build the real database for one m (a real OPRF tag for every element, padded and permuted rows)
          and the hint M_hint = A D, and save them under --data
  s1    : data server. Loads D and K, answers each query (qu, P) with (ans, B)
  s2    : hint server. Expands A from the public seed, loads M_hint, answers each pack request with (v, z)
  run   : for every size, runs setup if needed, starts S1 and S2 as subprocesses and acts as the client

Each message is framed as a 1-byte type and a 4-byte length followed by the payload. The client counts every
byte it writes to and reads from its two sockets, and times each query end to end, from query generation with
a prefetched pack to the membership bit. Use ASTRA_KERNEL=native for the same kernels as the paper.

usage: python tcp_astra.py run --sizes 1e5 1e6 1e7 1e8 --queries 30 --data ../data/tcp --out ../results/results_tcp.json
"""
import argparse, json, math, os, platform, secrets, socket, statistics, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import astra_bench as A       # noqa: E402
import bench_round1 as R1     # noqa: E402  real parallel database build (DB class)

PACK_REQ, PACK, QUERY, ANSWER, QUIT = 1, 2, 3, 4, 9
HDR = struct.Struct("<BI")


def send_msg(sock, typ, payload=b"", ctr=None):
    data = HDR.pack(typ, len(payload)) + payload
    sock.sendall(data)
    if ctr is not None:
        ctr["sent"] += len(data)


def recv_exact(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("peer closed")
        got += r
    return bytes(buf)


def recv_msg(sock, ctr=None):
    typ, n = HDR.unpack(recv_exact(sock, HDR.size))
    payload = recv_exact(sock, n) if n else b""
    if ctr is not None:
        ctr["recv"] += HDR.size + n
    return typ, payload


def stats(xs):
    xs = [float(v) for v in xs]
    return dict(median=statistics.median(xs), mean=statistics.mean(xs), sd=statistics.stdev(xs) if len(xs) > 1 else 0.0,
                min=min(xs), max=max(xs), n=len(xs))


def meta_path(data):
    return os.path.join(data, "meta.json")


# ------------------------------------------------------------------ setup
def cmd_setup(a):
    os.makedirs(a.data, exist_ok=True)
    rng = np.random.default_rng(secrets.randbits(64))
    db = R1.DB(a.m, rng, True, a.procs)
    Am, H, hint_s = db.hint()
    np.save(os.path.join(a.data, "D.npy"), db.D)
    np.save(os.path.join(a.data, "H.npy"), H)
    meta = dict(m=a.m, k=db.k, w=db.w, j=db.j, seed=db.seed, K=db.K.hex(), tag_s=db.tag_s, matrix_s=db.matrix_s, hint_s=hint_s)
    json.dump(meta, open(meta_path(a.data), "w"), indent=1)
    print("setup done", json.dumps({k: v for k, v in meta.items() if k != "K"}), flush=True)


# ------------------------------------------------------------------ servers
def _listen(port):
    srv = socket.create_server(("127.0.0.1", port))
    print("READY", flush=True)
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return srv, conn


def cmd_s1(a):
    meta = json.load(open(meta_path(a.data)))
    D = np.load(os.path.join(a.data, "D.npy"))
    K, k = bytes.fromhex(meta["K"]), meta["k"]
    srv, conn = _listen(a.port)
    times = []
    while True:
        typ, p = recv_msg(conn)
        if typ == QUIT:
            break
        t0 = time.perf_counter()
        qu = np.frombuffer(p[:4 * k], dtype=np.uint32)
        ans = A.vec_mat_D(qu, D)
        B = A.oprf_server(K, p[4 * k:])
        times.append(time.perf_counter() - t0)
        send_msg(conn, ANSWER, ans.tobytes() + B)
    json.dump(dict(compute_s=times), open(os.path.join(a.data, "s1_times.json"), "w"))
    conn.close(); srv.close()


def cmd_s2(a):
    meta = json.load(open(meta_path(a.data)))
    Am = A.expand_A(meta["seed"], meta["k"])
    H = np.load(os.path.join(a.data, "H.npy"))
    s2 = A.S2HintServer(Am, H, np.random.default_rng(secrets.randbits(64)))
    srv, conn = _listen(a.port)
    times = []
    while True:
        typ, _ = recv_msg(conn)
        if typ == QUIT:
            break
        t0 = time.perf_counter()
        v, z = s2.pack()
        times.append(time.perf_counter() - t0)
        send_msg(conn, PACK, v.tobytes() + z.tobytes())
    json.dump(dict(compute_s=times), open(os.path.join(a.data, "s2_times.json"), "w"))
    conn.close(); srv.close()


# ------------------------------------------------------------------ client and orchestration
def _start(role, data, port):
    p = subprocess.Popen([sys.executable, "-X", "utf8", os.path.abspath(__file__), role, "--data", data, "--port", str(port)],
                         stdout=subprocess.PIPE, text=True, env=os.environ.copy())
    line = p.stdout.readline().strip()
    if line != "READY":
        raise RuntimeError(f"{role} did not start: {line!r}")
    return p


def run_size(m, a):
    data = os.path.join(a.data, "m1e%d" % round(math.log10(m)))
    if not os.path.exists(meta_path(data)):
        subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__), "setup", "--m", str(m), "--data", data,
                        "--procs", str(a.procs)], check=True, env=os.environ.copy())
    meta = json.load(open(meta_path(data)))
    k, w, j = meta["k"], meta["w"], meta["j"]
    p1, p2 = _start("s1", data, a.port1), _start("s2", data, a.port2)
    c1 = socket.create_connection(("127.0.0.1", a.port1)); c2 = socket.create_connection(("127.0.0.1", a.port2))
    for c in (c1, c2):
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rng = np.random.default_rng(secrets.randbits(64))
    half = a.queries // 2
    tests = [(R1.elem(int(i)), True) for i in rng.integers(0, m, size=half)] + \
            [(secrets.token_bytes(16), False) for _ in range(a.queries - half)]
    tests = [tests[0], tests[-1]] + tests                       # two warm-up queries, not recorded
    rec = dict(pack_s=[], online_s=[], s2_bytes=[], s1_bytes=[])
    ok = 0
    for n, (x, truth) in enumerate(tests):
        ctr2, ctr1 = dict(sent=0, recv=0), dict(sent=0, recv=0)
        t0 = time.perf_counter()                                 # prefetch: one pack from S2
        send_msg(c2, PACK_REQ, b"", ctr2)
        _, pk = recv_msg(c2, ctr2)
        t_pack = time.perf_counter() - t0
        pack = (np.frombuffer(pk[:4 * k], dtype=np.uint32), np.frombuffer(pk[4 * k:], dtype=np.uint32))
        t0 = time.perf_counter()                                 # online: query, one round trip with S1, recover
        b, e, qu, al, P = A.client_query(x, k, pack, rng)
        send_msg(c1, QUERY, qu.tobytes() + P, ctr1)
        _, resp = recv_msg(c1, ctr1)
        hit, row, nz = A.client_recover(x, b, pack, np.frombuffer(resp[:4 * w], dtype=np.uint32), al, resp[4 * w:], j)
        t_online = time.perf_counter() - t0
        if n >= 2:
            rec["pack_s"].append(t_pack); rec["online_s"].append(t_online)
            rec["s2_bytes"].append(ctr2["sent"] + ctr2["recv"]); rec["s1_bytes"].append(ctr1["sent"] + ctr1["recv"])
            ok += int(hit == truth)
            per_query_s1 = ctr1; per_query_s2 = ctr2
    for c in (c1, c2):
        send_msg(c, QUIT); c.close()
    p1.wait(); p2.wait()
    s1t = json.load(open(os.path.join(data, "s1_times.json")))["compute_s"][2:]
    s2t = json.load(open(os.path.join(data, "s2_times.json")))["compute_s"][2:]
    res = dict(m=m, k=k, w=w, j=j, queries=len(rec["online_s"]), correct=ok,
               message_bytes=dict(query=4 * k + 32, answer=4 * w + 32, pack=4 * k + 4 * w, framing_per_message=HDR.size),
               socket_bytes=dict(s1_sent=per_query_s1["sent"], s1_recv=per_query_s1["recv"], s2_sent=per_query_s2["sent"],
                                 s2_recv=per_query_s2["recv"], s1_per_query=stats(rec["s1_bytes"]), s2_per_query=stats(rec["s2_bytes"])),
               time=dict(online_e2e=stats(rec["online_s"]), pack_fetch=stats(rec["pack_s"]), s1_compute=stats(s1t), s2_compute=stats(s2t)),
               offline=dict(tag_s=meta["tag_s"], matrix_s=meta["matrix_s"], hint_s=meta["hint_s"]))
    print(json.dumps(res), flush=True)
    return res


def cmd_run(a):
    out = dict(env=dict(python=sys.version.split()[0], numpy=np.__version__, cpu=platform.processor(), kernel=A.KERNEL,
                        transport="TCP over loopback, TCP_NODELAY, 5-byte framing per message"), results=[])
    for s in a.sizes:
        out["results"].append(run_size(int(s), a))
        json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["setup", "s1", "s2", "run"])
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data", "tcp"))
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--port1", type=int, default=47001)
    ap.add_argument("--port2", type=int, default=47002)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--sizes", nargs="+", type=float, default=[1e5, 1e6, 1e7, 1e8])
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--out", default="results_tcp.json")
    a = ap.parse_args()
    dict(setup=cmd_setup, s1=cmd_s1, s2=cmd_s2, run=cmd_run)[a.role](a)


if __name__ == "__main__":
    main()