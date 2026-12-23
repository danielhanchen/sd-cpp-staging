"""ab.py BASE_BIN FIX_BIN: H = AVX2 library, Z0 = AVX-512 library of master, Z1 = the same with the fix. One machine, mirrored order. Lines "Z FA ..."."""
import hashlib, json, os, re, shutil, statistics as S, subprocess, sys, time, urllib.request
from pathlib import Path
B, F = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); REP = int(os.environ.get("REP", "1")); NT = os.name == "nt"; X = ".exe" if NT else ""; pre, ext = ("", ".dll") if NT else ("lib", ".so"); out = Path("out").resolve(); out.mkdir(exist_ok=True)
cpu = (subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout if NT else re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]).strip(); SYS = "Windows" if NT else "Linux"; P = lambda *a: print("Z FA", SYS, "|", cpu, "|", *a, flush=True)  # noqa: E731
dirs = {}
for k, src in (("H", B), ("Z0", B), ("Z1", F)):
    d = Path("run_" + k).resolve(); shutil.copytree(src, d, symlinks=True); dirs[k] = d
    if k == "H": [f.unlink() for f in d.glob(f"{pre}ggml-cpu-*{ext}") if f.name != f"{pre}ggml-cpu-haswell{ext}"]
def env(k): return dict({a: b for a, b in os.environ.items() if "TOKEN" not in a}, LD_LIBRARY_PATH=str(dirs[k]))
def lib(k): y = subprocess.run([str(dirs[k] / ("sd-cli" + X)), "-m", "none.gguf", "-p", "x", "-v"], cwd=dirs[k], env=env(k), capture_output=True, text=True, errors="replace"); return (re.findall(r"loaded CPU backend from .*ggml-cpu-(\w+)", y.stdout + y.stderr) or ["?"])[0]
L = {k: lib(k) for k in dirs}; P("libraries", L)
if L["Z0"] != L["Z1"] or L["H"] != "haswell" or L["Z0"] in ("haswell", "alderlake", "sandybridge", "sse42", "x64", "?", "ivybridge", "piledriver"): P("no AVX-512 library on this CPU: nothing measured"); sys.exit(0)
ncpu = os.cpu_count(); core = int(subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor | Measure-Object -Sum NumberOfCores).Sum"], capture_output=True, text=True).stdout) if NT else len({Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text() for c in os.sched_getaffinity(0)})
MODES = sorted({core, ncpu}); bad = 0; ORDER = ["H", "Z0", "Z1", "Z1", "Z0", "H"] * 2
for nt in MODES:
    T = {}
    for k in ORDER:
        o = subprocess.run([str(dirs[k] / ("fabench" + X)), str(nt), "5"], cwd=dirs[k], env=env(k), capture_output=True, text=True); assert o.returncode == 0, (k, o.returncode, (o.stdout + o.stderr)[-400:])
        for n, ms, h in re.findall(r"OP (\S+) ([0-9.]+) (\w+)", o.stdout): T.setdefault(n, {}).setdefault(k, []).append((float(ms), h))
    for n, v in T.items():
        eq = len({h for a in ("Z0", "Z1") for _, h in v[a]}) == 1; bad += not eq; m = {a: min(x[0] for x in v[a]) for a in v}
        P(f"op {nt} threads {n}: AVX2 {m['H']:.2f} AVX-512 {m['Z0']:.2f} fix {m['Z1']:.2f} ms | fix against AVX-512 {m['Z0']/m['Z1']:.2f}x, against AVX2 {m['H']/m['Z1']:.2f}x | bits {'equal' if eq else 'DIFFER'}")
P("OP BITS", "PASS" if not bad else f"FAIL {bad}")
if NT or ("9V74" not in cpu and REP > 6): P("no renders here"); sys.exit(bool(bad))   # Windows: same code as version 2, whose renders run already
MODES = MODES[-1:]
MD = Path("models").resolve(); MD.mkdir(exist_ok=True)
def get(r, n):
    p = MD / n.replace("/", "_")
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{r}/resolve/main/{n}", p)
    return str(p)
def args(c):
    if c.startswith("sd15"): return ["-m", get("Comfy-Org/stable-diffusion-v1-5-archive", "v1-5-pruned-emaonly-fp16.safetensors"), "--type", c.split("-")[1], "--cfg-scale", "1", "--steps", "4"]
    return ["--diffusion-model", get("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), "--llm", get("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), "--vae", get("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), "--cfg-scale", "1", "--steps", "3", "--flow-shift", "16", "--mmap"]
rec = []
def go(c, k, nt, tag):
    o = out / f"{c}_{k}.png"; o.unlink(missing_ok=True); a = args(c); t = time.time()
    r = subprocess.run([str(dirs[k] / ("sd-cli" + X)), *a, "--sampling-method", "euler", "-W", "512", "-H", "512", "-s", "42", "--rng", "cpu", "--threads", str(nt), "-p", "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "-o", str(o), "-v"], cwd=dirs[k], env=env(k), capture_output=True, text=True, errors="replace"); w = time.time() - t; y = r.stdout + r.stderr
    def q(p): v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]; return round(sum(v), 2) if v else None
    z = dict(model=c, arm=k, threads=nt, tag=tag, rc=r.returncode, wall=round(w, 2), sampling=q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)"), vae=q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"), png=hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-300:], lib=(re.findall(r"loaded CPU backend from .*ggml-cpu-(\w+)", y) or ["?"])[0]); print(json.dumps(z), flush=True)
    if tag != "warm": rec.append(z); (out / "out.json").write_text(json.dumps(dict(cpu=cpu, sys=SYS, libs=L, runs=rec)))
for c in ("sd15-f16", "sd15-q3_K", "klein-Q4_K_M"):
    go(c, "H", MODES[-1], "warm")
    for nt in MODES:
        for i, k in enumerate(ORDER[:6]): go(c, k, nt, f"r{i}")
        v = {k: [x for x in rec if (x["model"], x["threads"], x["arm"]) == (c, nt, k)] for k in dirs}; ok = all(x["rc"] == 0 and x["lib"] == L[k] for k in v for x in v[k]); same = len({x["png"] for k in ("Z0", "Z1") for x in v[k]}) == 1; bad += not (ok and same)
        M = {k: S.median(x["wall"] for x in v[k]) for k in v}; R = {k: f"{min(x['wall'] for x in v[k]):.1f}-{max(x['wall'] for x in v[k]):.1f}" for k in v}; s = {k: S.median(x["sampling"] or 0 for x in v[k]) for k in v}
        P(f"render {c} {nt} threads: AVX2 {M['H']:.1f} ({R['H']}) AVX-512 {M['Z0']:.1f} ({R['Z0']}) fix {M['Z1']:.1f} ({R['Z1']}) s | fix against AVX-512 {M['Z0']/M['Z1']:.3f}x, against AVX2 {M['H']/M['Z1']:.3f}x | sampling {s['H']:.1f} / {s['Z0']:.1f} / {s['Z1']:.1f} | picture {'identical' if same else 'DIFFERS'} | {'ok' if ok else 'RUN FAILED'}")
P("DONE", "PASS" if not bad else f"FAIL {bad}"); sys.exit(bool(bad))
