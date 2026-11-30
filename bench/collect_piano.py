#!/usr/bin/env python3
"""Parse Piano client logs (piano_runs/<N>/cli.log) into JSON.
usage: python collect_piano.py piano_runs results_piano.json"""
import json, os, re, sys

pat = {
    "upload_kb": r"Per query upload cost ([\d.e+-]+) kb",
    "download_kb": r"Per query download cost ([\d.e+-]+) kb",
    "online_ms": r"Average Online Time ([\d.e+-]+) ms",
    "net_ms": r"Average Network Latency ([\d.e+-]+) ms",
    "server_ms": r"Average Server Time ([\d.e+-]+) ms",
    "client_ms": r"Average Client Time ([\d.e+-]+) ms",
    "setup_ms": r"Setup Phase took ([\d.e+-]+) ms",
    "setup_comm_mb": r"Setup Phase Comm Cost ([\d.e+-]+) MB",
    "storage_mb": r"Local Storage Size ([\d.e+-]+) MB",
    "queries": r"Finish Online Phase with (\d+) queries",
    "window": r"totalQueryNum (\d+)",
}
out = []
root = sys.argv[1]
for d in sorted(os.listdir(root), key=lambda s: int(s) if s.isdigit() else 0):
    f = os.path.join(root, d, "cli.log")
    if not os.path.exists(f):
        continue
    txt = open(f, errors="ignore").read()
    r = {"m": int(d)}
    for k, p in pat.items():
        hits = re.findall(p, txt)
        r[k] = float(hits[-1]) if hits else None
    r["correct_lines"] = len(re.findall(r"Correct value", txt))
    r["errors"] = len(re.findall(r"(?i)wrong|error|fatal", txt))
    out.append(r)
    print(r)
json.dump(out, open(sys.argv[2], "w"), indent=1)
