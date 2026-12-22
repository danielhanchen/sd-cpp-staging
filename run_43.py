"""PR 142's own switch on one machine: 1 = 4x3 tile, 0 = vec_dot, p = packed kernel."""
import json, os, re, subprocess, sys
from pathlib import Path
B = Path("bin").resolve(); [f.unlink() for f in B.glob("libggml-cpu-*.so") if "haswell" not in f.name]
print("Z CPU", re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]); A = {"1": {"GGML_CPU_F16_PACKED": "0", "GGML_CPU_F16_4X3": "1"}, "0": {"GGML_CPU_F16_PACKED": "0", "GGML_CPU_F16_4X3": "0"}, "p": {}}; T = {}; H = {}
for r in range(4):
    for k in ("10p" if r % 2 == 0 else "p01"):
        for o, ms, h in re.findall(r"OP (mm_f16\S+) ([0-9.]+) (\w+)", subprocess.run([str(B / "opbench"), str(os.cpu_count()), "7"], env=dict(os.environ, LD_LIBRARY_PATH=str(B), **A[k]), capture_output=True, text=True, cwd=B).stdout): T.setdefault(o, {}).setdefault(k, []).append(float(ms)); H.setdefault(o, {})[k] = h
for o, a in T.items(): print("Z", o, {k: v for k, v in a.items()}, "tile/vec_dot %.3f" % (min(a["1"]) / min(a["0"])), "same bits", H[o]["1"] == H[o]["0"])
print("Z DONE")
