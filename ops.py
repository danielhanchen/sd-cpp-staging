"""ops.py KIT: time per op on Zen 4 with Windows. H = AVX2 library, Z = AVX-512 library, Z0 = AVX-512 without the packed F16 kernel."""
import os, re, shutil, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); dirs = {}
for k, keep in (("H", "haswell"), ("Z", "icelake")):
    d = Path("run_" + k).resolve(); shutil.copytree(B, d); dirs[k] = d
    for f in d.glob("ggml-cpu-*.dll"):
        if f.name != f"ggml-cpu-{keep}.dll": f.unlink()
for nt in (2, 4):
    T = {}
    for r in range(4):
        for arm in (("H", "Z", "Z0") if r % 2 == 0 else ("Z0", "Z", "H")):
            d = dirs[arm[0]]; e = dict(os.environ, **({"GGML_CPU_F16_PACKED": "0"} if arm == "Z0" else {}))
            o = subprocess.run([str(d / "opbench.exe"), str(nt), "5"], cwd=d, env=e, capture_output=True, text=True); assert o.returncode == 0, (arm, o.returncode, (o.stdout + o.stderr)[-500:])
            for n, ms in re.findall(r"OP (\S+) ([0-9.]+)", o.stdout): T.setdefault(n, {}).setdefault(arm, []).append(float(ms))
    for n, v in T.items():
        h, z, z0 = (min(v[a]) for a in ("H", "Z", "Z0")); s = max(max(v[a]) / min(v[a]) - 1 for a in ("H", "Z"))
        print(f"Z OPS {nt} threads {n:32s} AVX2 {h:9.3f} AVX-512 {z:9.3f} ms  AVX2/AVX-512 {h/z:.2f}  unpacked {z0:9.3f}  spread {s:.0%}", flush=True)
