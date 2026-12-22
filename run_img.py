"""Same seed: tiled vs repacked Q4_K kernel, and both against the BF16 model. PSNR, SSIM-free, LPIPS (alex)."""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.mkdir(exist_ok=True); X = ".exe" if os.name == "nt" else ""
M = Path("models"); M.mkdir(exist_ok=True)
def get(r, n):
    p = (M / n.replace("/", "_")).resolve()
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{r}/resolve/main/{n}", p)
    return str(p)
G = "unsloth/flux-3-image-klein-GGUF"; REF = sys.argv[3]
te, vae = get("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), get("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")
PR = {42: "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", 43: "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light", 44: "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"}
def gen(arm, dit, env, seed):
    o = out / f"{arm}_{seed}.png"; t = time.time()
    r = subprocess.run([str(B / ("sd-cli" + X)), "--diffusion-model", dit, "--llm", te, "--vae", vae, "--cfg-scale", "1", "--steps", "8", "--sampling-method", "euler", "--flow-shift", "16", "-W", "512", "-H", "512", "-s", str(seed), "--rng", "cpu", "--mmap",
                        "--threads", str(os.cpu_count()), "-p", PR[seed], "-o", str(o), "-v"], env=dict(os.environ, LD_LIBRARY_PATH=str(B), **env), capture_output=True, text=True, errors="replace", cwd=B)
    print(arm, seed, r.returncode, round(time.time() - t, 1), "s", "" if o.exists() else (r.stdout + r.stderr)[-500:], flush=True)
q4 = get(G, "flux-3-image-klein-Q4_K_M.gguf")
for s in PR:
    gen("repack", q4, {"GGML_CPU_TILED_OVER_REPACK": "0"}, s); gen("tiled", q4, {"GGML_CPU_TILED_OVER_REPACK": "1"}, s)
os.remove(q4); ref = get(G, REF)
for s in PR: gen("bf16", ref, {}, s)
import lpips, numpy as np, torch
from PIL import Image
L = lpips.LPIPS(net="alex", verbose=False); A = lambda a, s: np.asarray(Image.open(out / f"{a}_{s}.png").convert("RGB")).astype("float32"); T = lambda x: torch.from_numpy(x / 127.5 - 1).permute(2, 0, 1)[None]; rec = []
for s in PR:
    for a, b in (("tiled", "repack"), ("repack", "bf16"), ("tiled", "bf16")):
        x, y = A(a, s), A(b, s); m = float(((x - y) ** 2).mean()); rec.append(dict(seed=s, a=a, b=b, psnr=None if m == 0 else round(10 * np.log10(65025 / m), 2), lpips=round(float(L(T(x), T(y))), 5), max_abs=float(abs(x - y).max()))); print(rec[-1], flush=True)
(out / "img.json").write_text(json.dumps(rec, indent=1))
