"""colcheck.py BASE_BIN NEW_BIN: F16 / BF16 matmul with few columns. T = tinyBLAS, P = packed kernel of master, N = this branch with its packed kernel on, D = this branch at its default."""
import math, os, re, shutil, subprocess, sys
from pathlib import Path
import platform; print("Z CPU", platform.processor(), os.environ.get("PROCESSOR_IDENTIFIER")); WIN = os.name == "nt"; pre, ext = ("", ".dll") if WIN else ("lib", ".so")
base, new = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); bad = 0; ran = 0
for lib in ("haswell", "icelake" if WIN else "zen4"):
    dirs = {}
    for k, B in (("b", base), ("n", new)):
        d = Path(f"run_{k}_{lib}").resolve(); shutil.copytree(B, d, symlinks=True); dirs[k] = d
        for f in d.glob(f"{pre}ggml-cpu-*{ext}"):
            if f.name != f"{pre}ggml-cpu-{lib}{ext}": f.unlink()
    for nt, reps in ((1, 3), (4, 6)):
        T = {}; fail = None
        for r in range(4):
            for arm in ("TPND" if r % 2 == 0 else "DNPT"):
                d = dirs["b" if arm in "TP" else "n"]; e = dict(os.environ, LD_LIBRARY_PATH=str(d)); e.pop("GGML_CPU_F16_PACKED", None)
                if arm != "D": e["GGML_CPU_F16_PACKED"] = "0" if arm == "T" else "1"
                if arm == "T": e["GGML_CPU_SGEMM_TYPES"] = "all"
                o = subprocess.run([str(d / ("colbench" + (".exe" if WIN else ""))), str(nt), str(reps)], cwd=d, env=e, capture_output=True, text=True)
                if o.returncode: fail = (arm, o.returncode, (o.stdout + o.stderr)[-300:]); break
                for t, K, M, N, ms, h in re.findall(r"C (\S+) (\d+) (\d+) (\d+) ([0-9.]+) (\w+)", o.stdout): T.setdefault((t, K, M, int(N)), {}).setdefault(arm, []).append((float(ms), h))
            if fail: break
        if fail: print("Z LISTS", lib, nt, "NOT RUN on this CPU", fail); break
        ran += 1
        for t in ("f16", "bf16"):
            for grp, ok in (("2-5", lambda n: n < 6), ("6-16", lambda n: n >= 6)):
                c = {k: v for k, v in T.items() if k[0] == t and ok(k[3])}; g = lambda a: math.exp(sum(math.log(min(x[0] for x in v[a]) / min(x[0] for x in v["T"])) for v in c.values()) / len(c))
                diff = [k for k, v in c.items() if len({h for a in "TPN" for _, h in v[a]}) != 1]; bad += len(diff)
                print(f"Z LISTS {lib} {nt} threads {t} columns {grp}: {len(c)} cases, bits {'equal' if not diff else 'DIFFER ' + str(diff[:5])} | time / tinyBLAS: packed on master {g('P'):.2f}, this branch {g('N'):.2f}, this branch at its default {g('D'):.2f}", flush=True)
print("Z LISTS VERDICT", "PASS" if ran and not bad else "FAIL", "runs", ran, "differing cases", bad); sys.exit(0 if ran and not bad else 1)
