"""PR 142's switch and the packed kernel, F16 matmuls, one machine, mirrored order. 1 / 0 = 4x3 tile on / off (packed off); 1f / 0f = same with tinyBLAS kept off for F16 (Intel); p = packed. usage: run_ops43.py BIN OUT.json"""
import json, os, re, shutil, subprocess, sys
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True); D = B.parent / "h43"
if not D.exists(): shutil.copytree(B, D, symlinks=True); [f.unlink() for f in D.glob("libggml-cpu-*.so") if "haswell" not in f.name]
cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]; O, F = {"GGML_CPU_F16_PACKED": "0"}, {"GGML_CPU_SGEMM_TYPES": "q8_0"}
A = {"1": {**O, "GGML_CPU_F16_4X3": "1"}, "0": {**O, "GGML_CPU_F16_4X3": "0"}, "1f": {**O, **F, "GGML_CPU_F16_4X3": "1"}, "0f": {**O, **F, "GGML_CPU_F16_4X3": "0"}, "p": {}}; rec = {"cpu": cpu, "ops": {}}
for r in range(4):
    for k in (list(A) if r % 2 == 0 else list(A)[::-1]):
        for o, ms, h in re.findall(r"OP (mm_\w*f16\S+) ([0-9.]+) (\w+)", subprocess.run([str(D / "opbench"), str(os.cpu_count()), "7"], env=dict(os.environ, LD_LIBRARY_PATH=str(D), **A[k]), capture_output=True, text=True, cwd=D).stdout): x = rec["ops"].setdefault(o, {}).setdefault(k, {"ms": [], "bits": h}); x["ms"].append(float(ms))
out.write_text(json.dumps(rec)); print("Z CPU", cpu)
for o, a in rec["ops"].items(): m = {k: min(v["ms"]) for k, v in a.items()}; print("Z43", o, m, "tile/vec_dot %.3f forced %.3f" % (m["1"] / m["0"], m["1f"] / m["0f"]), "tile bits = vec_dot", a["1f"]["bits"] == a["0f"]["bits"], flush=True)
