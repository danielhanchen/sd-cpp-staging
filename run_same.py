"""Kernel pick per weight type and output bits, before (A) and after (B) the patch. On x86 also both kernels forced, for their speed."""
import json, os, re, subprocess, sys
from pathlib import Path
R = Path(sys.argv[1]).resolve(); mac = sys.platform == "darwin"; ok = True
print("CPU", subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"] if mac else ["bash", "-c", "lscpu | grep -i 'model name\\|vendor'"], capture_output=True, text=True).stdout.strip())
def run(k, exe, a, e={}):
    d = R / k; r = subprocess.run([str(d / exe), *a], env=dict(os.environ, LD_LIBRARY_PATH=str(d), DYLD_LIBRARY_PATH=str(d), MMB_NOREF="1", **e), capture_output=True, text=True, cwd=d); return r.stdout + r.stderr
P = {k: re.findall(r"START (\w+) (\w+)", run(k, "start", [])) for k in "AB"}; lib = re.findall(r"ggml-cpu[-\w]*", run("B", "start", []))[:1]
print("LIB", lib, "PICKS", dict(P["A"]), "SAME" if P["A"] == P["B"] and len(P["A"]) == 12 else "DIFFERENT"); ok &= P["A"] == P["B"] and len(P["A"]) == 12
for t in ("q4_K", "q2_K", "q5_K", "q6_K", "q8_0", "bf16", "f16"):
    for K, N, M in ((3072, 3072, 256), (1280, 64, 63)):
        b = {k: re.search(r"bits (\w+)", run(k, "mmbench", ["3", "2", t, str(K), str(N), str(M)]))[1] for k in "AB"}; ok &= b["A"] == b["B"]; print("BITS", t, K, N, M, "SAME" if b["A"] == b["B"] else "DIFFERENT", b["A"][:8])
if "x86_64" in os.uname().machine:
    for N, M in ((3072, 1100), (9216, 1100)):
        w = {"0": [], "1": []}
        for r in range(6):
            for e in ("01" if r % 2 == 0 else "10"): w[e].append(float(re.search(r"best ([0-9.]+) s", run("B", "mmbench", [str(os.cpu_count()), "3", "q4_K", "3072", str(N), str(M)], {"GGML_CPU_TILED_OVER_REPACK": e}))[1]))
        print("SPEED q4_K", N, M, "repack/tiled %.3f" % (min(w["0"]) / min(w["1"])), "repack", w["0"], "tiled", w["1"])
print("ALL_SAME" if ok else "FAILED"); sys.exit(not ok)
