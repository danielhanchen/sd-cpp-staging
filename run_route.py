"""Final rule: kernel picked by default, then each type both ways. usage: run_route.py BIN OUT.json"""
import json, os, re, shutil, subprocess, sys
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True); NT = os.name == "nt"; X = ".exe" if NT else ""
cpu = subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip() if NT else re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]
rec = {"cpu": cpu, "os": "win" if NT else "linux", "picks": {}, "ops": []}
def run(d, exe, a, env={}): r = subprocess.run([str(d / (exe + X)), *a], env=dict(os.environ, LD_LIBRARY_PATH=str(d), MMB_NOREF="1", **env), capture_output=True, text=True, errors="replace", cwd=d); return r.stdout + r.stderr
LIB = "ggml-cpu-{}.dll" if NT else "libggml-cpu-{}.so"
H = B.parent / "hsw"; shutil.copytree(B, H, symlinks=True); [f.unlink() for f in H.glob(LIB.format("*")) if f.name != LIB.format("haswell")]
A = B.parent / "ald"; shutil.copytree(B, A, symlinks=True); [f.unlink() for f in A.glob(LIB.format("*")) if f.name != LIB.format("alderlake")]
for n, d in (("own", B), ("haswell", H), ("alderlake", A)):
    for e in ("", "0", "1"):
        t = run(d, "start", [], {"GGML_CPU_TILED_OVER_REPACK": e} if e else {}); rec["picks"][f"{n}/{e or 'default'}"] = [re.findall(r"ggml-cpu-(\w+)", t)[:1], re.findall(r"START (\w+) (\w+)", t)]
print(cpu, json.dumps(rec["picks"], indent=0), flush=True)
for n, d in (("own", B), ("haswell", H)):
    for ty in ("q4_K", "q2_K"):
        for K, N, M in ((3072, 3072, 1100), (3072, 9216, 1100)):
            row = {"lib": n, "type": ty, "N": N, "tiled": [], "repack": [], "default": [], "buf": {}, "bits": {}}
            for r in range(4):
                for k in ("tiled", "repack", "default") if r % 2 == 0 else ("default", "repack", "tiled"):
                    t = run(d, "mmbench", [str(os.cpu_count()), "3", ty, str(K), str(N), str(M)], {"tiled": {"GGML_CPU_TILED_OVER_REPACK": "1"}, "repack": {"GGML_CPU_TILED_OVER_REPACK": "0"}, "default": {}}[k])
                    row[k].append(float(re.search(r"best ([0-9.]+) s", t)[1])); row["buf"][k] = re.search(r"weight buffer (\w+)", t)[1]; row["bits"][k] = re.search(r"bits (\w+)", t)[1]
            rec["ops"].append(row); print(n, ty, N, "repack/tiled", round(min(row["repack"]) / min(row["tiled"]), 3), row["buf"], "default bits = tiled bits", row["bits"]["default"] == row["bits"]["tiled"], flush=True)
            out.write_text(json.dumps(rec, indent=1))
out.write_text(json.dumps(rec, indent=1)); print("DONE", cpu)
