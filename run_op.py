"""opbench per library and F16 kernel. usage: run_op.py BIN OUT.json. Arms: h/z = AVX2 / AVX-512 library; 0 = tinyBLAS or vec_dot (today), 1 = packed, y = packed with 256-bit vectors in the AVX-512 library, v = vec_dot (AVX-512 library only)."""
import json, os, re, shutil, subprocess, sys
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True); NT = os.name == "nt"; X = ".exe" if NT else ""; LIB = "ggml-cpu-{}.dll" if NT else "libggml-cpu-{}.so"
if NT: cpu, a5 = subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip(), None
else: t = Path("/proc/cpuinfo").read_text(); cpu, a5 = re.search(r"model name\s*:\s*(.*)", t)[1], "avx512_vnni" in t
D = {}
for n, l in (("h", "haswell"), ("z", "zen4"), ("i", "icelake")):
    if (B / LIB.format(l)).exists():
        D[n] = B.parent / n; shutil.copytree(B, D[n], symlinks=True, dirs_exist_ok=True); [f.unlink() for f in D[n].glob(LIB.format("*")) if f.name != LIB.format(l)]
def run(d, e): return subprocess.run([str(d / ("opbench" + X)), str(os.cpu_count()), "7"], env=dict(os.environ, LD_LIBRARY_PATH=str(d), GGML_TEST_ZEN4_AVX512="1", **e), capture_output=True, text=True, errors="replace", cwd=d)
ARMS = {f"{n}{k}": (d, e) for n, d in D.items() for k, e in (("0", {"GGML_CPU_F16_PACKED": "0"}), ("1", {}), ("y", {"GGML_TEST_PACKED_YMM": "1"}), ("v", {"GGML_CPU_F16_PACKED": "0", "GGML_CPU_SGEMM_TYPES": "q8_0"})) if n + k != "hy"}
rec = {"cpu": cpu, "ops": {}}
for r in range(3):
    for k in (list(ARMS) if r % 2 == 0 else list(ARMS)[::-1]):
        p = run(*ARMS[k]); L = re.findall(r"OP (\S+) ([0-9.]+) (\w+)", p.stdout)
        if not L and r == 0: print(k, "FAILED", p.returncode, (p.stdout + p.stderr)[-300:], flush=True)
        for o, ms, h in L: rec["ops"].setdefault(o, {}).setdefault(k, {"ms": [], "bits": h})["ms"].append(float(ms))
    out.write_text(json.dumps(rec))
print("Z CPU", cpu)
for o, a in rec["ops"].items(): print("Z OP", o, " ".join(f"{k}={min(v['ms']):.2f}" for k, v in a.items()), "| same bits as 0:", " ".join(k for k, v in a.items() if k[0] + "0" in a and v["bits"] == a[k[0] + "0"]["bits"]))
c = rec["ops"]["conv3_f16_64_320_320"]; same = c["h0"]["bits"] == c["hv"]["bits"]; print("Z ENGAGED tinyBLAS / vec_dot switch changes the bits:", not same); print("DONE")
if same: sys.exit("VOID: the F16 switch has no effect in this build")
