"""4x3 tile (1), vec_dot (0), packed (p) with one thread per physical core and with every logical CPU"""
import os, re, shutil, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); [f.unlink() for f in B.glob("libggml-cpu-*.so") if "haswell" not in f.name]
print("Z CPU", re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1])
c = sorted(os.sched_getaffinity(0)); sib = {}
for x in c: sib.setdefault(Path(f"/sys/devices/system/cpu/cpu{x}/topology/thread_siblings_list").read_text().strip(), []).append(x)
one = [v[0] for v in sib.values()]; print("Z TOPO", sib)
F = {"GGML_CPU_SGEMM_TYPES": "q8_0"}; O = {"GGML_CPU_F16_PACKED": "0"}; A = {"1": {**O, **F, "GGML_CPU_F16_4X3": "1"}, "0": {**O, **F, "GGML_CPU_F16_4X3": "0"}, "p": {}}; T = {}
for r in range(4):
    for cfg, cpus in (("percore", one), ("all", c), ("single", one[:1])):
        for k in ("10p" if r % 2 == 0 else "p01"):
            y = subprocess.run(["taskset", "-c", ",".join(map(str, cpus)), str(B / "opbench"), str(len(cpus)), "4"], env=dict(os.environ, LD_LIBRARY_PATH=str(B), OPB_ONLY="mm_f16", **A[k]), capture_output=True, text=True, cwd=B).stdout
            for o, ms, h in re.findall(r"OP (mm_f16\S+) ([0-9.]+) (\w+)", y): T.setdefault((cfg, o), {}).setdefault(k, []).append(float(ms))
for (cfg, o), a in T.items(): m = {k: min(v) for k, v in a.items()}; print("ZS", cfg, o, m, "tile/vec_dot %.3f packed/vec_dot %.3f" % (m["1"] / m["0"], m["p"] / m["0"]), flush=True)
