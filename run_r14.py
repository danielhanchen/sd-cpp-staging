"""F16 kernel off / on in whole renders. 0 = today, 1 = packed kernel. H / Z = AVX2 / AVX-512 library on Zen 4 (rule lifted for Z); N = the library the CPU picks elsewhere. usage: run_f16.py BIN OUT.json. env F16_THREADS=core,all F16_SEEDS=1 F16_CELLS=..."""
import hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); UP = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None; out.parent.mkdir(exist_ok=True); NT = os.name == "nt"; X = ".exe" if NT else ""
cpu = subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip() if NT else re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]
zen = 4 if "9V74" in cpu else 0; rec = {"cpu": cpu, "zen": zen, "runs": []}; print(cpu, zen, flush=True)
MD = Path("models"); MD.mkdir(exist_ok=True)
def get(r, n):
    p = (MD / n.replace("/", "_")).resolve()
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{r}/resolve/main/{n}", p)
    return str(p)
K, TE, VA = "unsloth/flux-3-image-klein-GGUF", ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")
SD = ("Comfy-Org/stable-diffusion-v1-5-archive", "v1-5-pruned-emaonly-fp16.safetensors"); ZT, ZV = ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/FLUX.1-schnell", "ae.safetensors")
def args(c):
    if c.startswith("sd15"): return ["-m", get(*SD), "--type", c.split("-")[1], "--cfg-scale", "1", "--steps", "4"]
    if c == "zimage-Q4_K_M": return ["--diffusion-model", get("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "--llm", get(*ZT), "--vae", get(*ZV), "--cfg-scale", "1", "--steps", "3", "--mmap"]
    if c.startswith("qwen21"): return ["--diffusion-model", get("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"), "--llm", get("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"), "--vae", get("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"), "--cfg-scale", "1", "--steps", "2", "--mmap"]
    return ["--diffusion-model", get(K, f"flux-3-image-klein-{c.split('-', 1)[1]}.gguf"), "--llm", get(*TE), "--vae", get(*VA), "--cfg-scale", "1", "--steps", "3" if c.endswith("Q4_K_M") else "2", "--flow-shift", "16", "--mmap"]
LIB = "ggml-cpu-{}.dll" if NT else "libggml-cpu-{}.so"; AV = "zen4" if (B / LIB.format("zen4")).exists() else "icelake"   # cl.exe has no zen4 variant
def mk(n, keep):
    d = B.parent / n
    if not d.exists():
        shutil.copytree(B, d, symlinks=True)
        for f in d.glob(LIB.format("*")):
            if f.name not in [LIB.format(k) for k in keep]: f.unlink()
    return d
PR = {42: "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", 43: "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light", 44: "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"}
def phys():
    try:
        if NT: return int(subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor | Measure-Object -Sum NumberOfCores).Sum"], capture_output=True, text=True).stdout)
        me = os.sched_getaffinity(0); return len({Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text() for c in me})
    except Exception as e: print("no core count", e); return max(1, os.cpu_count() // 2)
THR = {"core": phys(), "all": os.cpu_count() if NT else len(os.sched_getaffinity(0))}; print("threads", THR, flush=True); rec["threads"] = THR
os.environ["GGML_CPU_F16_4X3"] = "0"   # old = master with 0087
OFF = {"GGML_CPU_F16_PACKED": "0"}; T = {"GGML_TEST_ZEN4_AVX512": "1"}
ARMS = {"H0": (mk("aH", ["haswell"]), OFF), "H1": (mk("aH", ["haswell"]), {}), "Z0": (mk("aZ", [AV]), {**T, **OFF}), "Z1": (mk("aZ", [AV]), T)} if zen else {"N0": (B, OFF), "N1": (B, {})}
if UP: ARMS["U"] = (UP, {})
def go(c, arm, tag, seed=42, more=(), th="all"):
    d, e = ARMS[arm]; o = out.parent / (f"{c}_{arm}.png" if not more else f"q_{c}_{tag}_{seed}.png"); o.unlink(missing_ok=True); a = [*args(c), *more]
    t = time.time(); r = subprocess.run([str(d / ("sd-cli" + X)), *a, "--sampling-method", "euler", "-W", "512", "-H", "512", "-s", str(seed), "--rng", "cpu", "--threads", str(THR[th]), "-p", PR[seed], "-o", str(o), "-v"],
                                        env=dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; y = r.stdout + r.stderr
    def q(*ps):
        for p in ps:
            v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]
            if v: return round(sum(v), 2)
    z = {"model": c, "px": 512, "steps": 0, "arm": arm, "threads": THR[th], "th": th, "tag": tag, "rc": r.returncode, "wall_s": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"), "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"),
         "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"), "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-400:], "variant": re.findall(r"ggml-cpu-\w+", y)[:1]}
    if tag != "warm": rec["runs"].append(z); out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(z), flush=True)
CELLS = [x for x in os.environ.get("F16_CELLS", "sd15-f16,zimage-Q4_K_M,klein-Q4_K_M").split(",") if x]; MODES = [m for m in os.environ.get("F16_THREADS", "core,all").split(",") if not (m == "all" and THR["all"] == THR["core"])]
for c in CELLS:
    order = ["H1", "Z1", "Z1", "H1", "H1", "Z1"]
    go(c, order[0], "warm")
    if c.startswith("sd15") and not zen: order = order[:4]
    for m in MODES:
        for i, a in enumerate(order): go(c, a, f"{m}{i}", th=m)
    if c != CELLS[-1] and not CELLS[CELLS.index(c) + 1].startswith(c[:4]):
        for f in MD.glob("*"): f.unlink()
if "AMD" in cpu and not NT and os.environ.get("F16_SEEDS") == "1":   # AVX2 on AMD: the F16 rounding order changes. Same seed, against F32 weights
    a0, a1 = ("H0", "H1") if zen else ("N0", "N1"); V32 = "^(first_stage_model|vae).*=f32"
    for s in PR:
        for c, q, f in (("zimage-Q4_K_M", ["--steps", "8"], ["--tensor-type-rules", V32 + ",^text_encoders.*=f32"]), ("sd15-f16", ["--steps", "8", "--cfg-scale", "7"], ["--type", "f32", "--tensor-type-rules", ".*=f32"]), ("klein-Q4_K_M", ["--steps", "8"], ["--tensor-type-rules", V32])):
            if c in CELLS and (c[0] != "z" or os.sysconf("SC_PHYS_PAGES") * 4096 > 24e9): go(c, a0, "old", s, q); go(c, a1, "new", s, q); go(c, a0, "f32", s, [*q, *f])
import statistics as S
for c in CELLS:
    for m in MODES:
        v = {a: [x for x in rec["runs"] if (x["model"], x["th"], x["arm"]) == (c, m, a) and x["rc"] == 0] for a in ("H1", "Z1")}
        if all(v.values()): q = lambda a, k: S.median(x[k] or 0 for x in v[a]); print("Z R14", c, m, THR[m], "AVX2 %.1f AVX-512 %.1f s = %.3fx" % (q("H1", "wall_s"), q("Z1", "wall_s"), q("H1", "wall_s") / q("Z1", "wall_s")), [x["wall_s"] for x in v["H1"]], [x["wall_s"] for x in v["Z1"]], "| sampling %.1f / %.1f decode %.1f / %.1f" % (q("H1", "sampling"), q("Z1", "sampling"), q("H1", "vae"), q("Z1", "vae")), v["Z1"][0]["variant"], flush=True)
print("DONE", cpu)
