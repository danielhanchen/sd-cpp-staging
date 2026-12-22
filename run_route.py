"""20 starts idle, 20 starts with every CPU busy, then the real operator both ways. usage: run_route.py BIN OUT.json"""
import json, os, platform, re, subprocess, sys
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True); X = ".exe" if os.name == "nt" else ""
rec = {"os": platform.platform(), "cpu": subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip() if X else re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1], "n": os.cpu_count(), "starts": {}, "ops": []}
def run(exe, a, env={}): r = subprocess.run([str(B / (exe + X)), *a], env=dict(os.environ, LD_LIBRARY_PATH=str(B), **env), capture_output=True, text=True, errors="replace", cwd=B); return r.stdout + r.stderr
def starts(v, tag):
    e = {"GGML_BACKEND_PATH": ""} if not v else {}
    rows = []
    for _ in range(20):
        t = run("start", [], e); q = re.search(r"q4_K: tiled ([0-9.]+) ms, repack ([0-9.]+) ms -> (\w+)", t); s = re.search(r"START q4_K (\w+) ([0-9.]+) ms", t)
        rows.append([float(q[1]), float(q[2]), q[3], float(s[2])] if q and s else t[-300:])
    rec["starts"][tag] = rows; w = [r[2] for r in rows if isinstance(r, list)]
    rec["variant"] = re.findall(r"ggml-cpu-\w+", t)[:1]
    print(tag, {k: w.count(k) for k in set(w)}, "ratio repack/tiled", [round(r[1] / r[0], 3) for r in rows if isinstance(r, list)], "cost ms", max([r[3] for r in rows if isinstance(r, list)] or [0]), rows[0] if not w else "", flush=True)
starts(None, "idle")
busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(os.cpu_count())]
starts(None, "busy"); [p.kill() for p in busy]
for K, N, M in [(3072, 3072, 1100), (3072, 9216, 1100), (3840, 10240, 1100), (3072, 3072, 4200)]:
    row = {"K": K, "N": N, "M": M, "tiled": [], "repack": []}
    for r in range(6):
        for k in ("tiled", "repack") if r % 2 == 0 else ("repack", "tiled"):
            t = run("mmbench", [str(os.cpu_count()), "3", "q4_K", str(K), str(N), str(M)], {"GGML_CPU_TILED_OVER_REPACK": "1" if k == "tiled" else "0"}); m = re.search(r"best ([0-9.]+) s", t); w = re.search(r"weight buffer (\w+)", t)
            assert m and (w[1] == "plain") == (k == "tiled"), t[-400:]
            row[k].append(float(m[1]))
    rec["ops"].append(row); print(K, N, M, "real op repack/tiled best", round(min(row["repack"]) / min(row["tiled"]), 3), "runs", row, flush=True)
out.write_text(json.dumps(rec, indent=1)); print("DONE", rec["cpu"], rec.get("variant"))
