"""H = what we ship on Zen 4 (AVX2 variant), Z = zen4 variant, R = zen4 variant with the repack kernels instead of the tiled ones, U = upstream, -march=native"""
import hashlib, json, os, re, statistics as st, subprocess, sys, time, urllib.request
from pathlib import Path
R, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True)
rec = {"cpu": re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1], "gcc": subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.split("\n")[0], "runs": []}
MD = Path("models"); MD.mkdir(exist_ok=True)
def get(repo, n):
    p = (MD / n.replace("/", "_")).resolve()
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{n}", p)
    return str(p)
M = {"zimage": [("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/FLUX.1-schnell", "ae.safetensors")],
     "klein": [("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")]}
Z = {"GGML_TEST_ZEN4_AVX512": "1"}
ARMS = {"H": ("H", {}, ["--mmap"]), "Z": ("Z", Z, ["--mmap"]), "R": ("Z", {**Z, "GGML_CPU_TILED_OVER_REPACK": "0"}, ["--mmap"]), "U": ("U", {}, [])}
def go(model, k, px, steps, tag):
    d, e, x = ARMS[k]; d = R / d; f = [get(*q) for q in M[model]]; o = out.parent / f"{model}_{px}_{tag}{k}.png"
    c = [str(d / "sd-cli"), "--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", str(steps), "--sampling-method", "euler", "-W", str(px), "-H", str(px), "-s", "42",
         "--threads", str(os.cpu_count()), "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v", *x, *(["--flow-shift", "16"] if model == "klein" else [])]
    t = time.time(); r = subprocess.run(c, env=dict({a: b for a, b in os.environ.items() if "TOKEN" not in a}, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; y = r.stdout + r.stderr
    def q(*ps):
        for p in ps:
            v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]
            if v: return round(sum(v), 2)
    z = {"model": model, "px": px, "steps": steps, "arm": k, "rc": r.returncode, "wall_s": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"),
         "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"), "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"),
         "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-500:], "variant": re.findall(r"libggml-cpu-\w+", y)[:1], "avx512": "AVX512 = 1" in y}
    rec["runs"].append(z); out.write_text(json.dumps(rec, indent=1)); print(json.dumps(z), flush=True)
for k in "HU": go("zimage", k, 256, 1, "warm")
for i, k in enumerate("HZRUURZH"): go("zimage", k, 512, 3, i)
for i, k in enumerate("HZRUURZH"): go("klein", k, 512, 3, i)
for k in "HZU": go("zimage", k, 1024, 2, "b")
print("DONE", rec["cpu"], rec["gcc"])
