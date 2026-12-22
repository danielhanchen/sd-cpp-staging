"""Patch 0008's rule on / off per model and weight type. H = AVX2 library (rule on), Z = AVX-512 library (rule off), U = upstream with --mmap (Linux, two cells).
On Zen 5 the rule does not apply: checks that the normal pick is the same library and image with it lifted. usage: run_rule.py BIN OUT.json [UPSTREAM_BIN]"""
import hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); UP = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None; out.parent.mkdir(exist_ok=True); NT = os.name == "nt"; X = ".exe" if NT else ""
cpu = subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip() if NT else re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]
zen = 4 if "9V74" in cpu else 5 if "9V45" in cpu else 0; rec = {"cpu": cpu, "zen": zen, "runs": []}; print(cpu, zen, flush=True)
if not zen: print("NOT_ZEN4_OR_5"); sys.exit(0)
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
    return ["--diffusion-model", get(K, f"flux-3-image-klein-{c.split('-', 1)[1]}.gguf"), "--llm", get(*TE), "--vae", get(*VA), "--cfg-scale", "1", "--steps", "3" if c.endswith("Q4_K_M") else "2", "--flow-shift", "16", "--mmap"]
LIB = "ggml-cpu-{}.dll" if NT else "libggml-cpu-{}.so"; AV = "zen4" if (B / LIB.format("zen4")).exists() else "icelake"   # cl.exe has no zen4 variant
def mk(n, keep):
    d = B.parent / n
    if not d.exists():
        shutil.copytree(B, d, symlinks=True)
        for f in d.glob(LIB.format("*")):
            if f.name not in [LIB.format(k) for k in keep]: f.unlink()
    return d
T = {"GGML_TEST_ZEN4_AVX512": "1"}; ARMS = {"H": (mk("aH", ["haswell"]), {}), "Z": (mk("aZ", [AV]), T), "P0": (mk("aP", ["haswell", AV]), {}), "P1": (mk("aP", ["haswell", AV]), T)}
if UP: ARMS["U"] = (UP, {})
def go(c, arm, tag):
    d, e = ARMS[arm]; o = out.parent / "x.png"; o.unlink(missing_ok=True); a = args(c)
    t = time.time(); r = subprocess.run([str(d / ("sd-cli" + X)), *a, "--sampling-method", "euler", "-W", "512", "-H", "512", "-s", "42", "--threads", str(os.cpu_count()), "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v"],
                                        env=dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; y = r.stdout + r.stderr
    def q(*ps):
        for p in ps:
            v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]
            if v: return round(sum(v), 2)
    z = {"model": c, "px": 512, "steps": 0, "arm": arm, "tag": tag, "rc": r.returncode, "wall_s": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"), "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"),
         "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"), "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-400:], "variant": re.findall(r"ggml-cpu-\w+", y)[:1]}
    if tag != "warm": rec["runs"].append(z); out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(z), flush=True)
CELLS = ["sd15-f16", "sd15-q8_0", "sd15-q3_K", "klein-Q8_0", "klein-Q6_K", "klein-Q5_K_M", "klein-Q3_K_M", "klein-UD-Q2_K_XL", "klein-Q4_K_M", "zimage-Q4_K_M"]
if zen == 5: CELLS = ["sd15-f16", "klein-Q4_K_M"]
for c in CELLS:
    order = ["P0", "P1", "P1", "P0"] if zen == 5 else ["H", "Z", "Z", "H"]
    if UP and zen == 4 and c.endswith("Q4_K_M"): order = ["H", "Z", "U", "U", "Z", "H"]
    go(c, order[0], "warm")
    for i, a in enumerate(order): go(c, a, f"t{i}")
if zen == 4: go("sd15-f16", "P0", "pick"); go("sd15-f16", "P1", "pick")
print("DONE", cpu)
