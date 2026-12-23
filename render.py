import glob, subprocess, time
import numpy as np
from huggingface_hub import hf_hub_download as g
from PIL import Image
dl = lambda r, f: g(r, f, local_dir="m")
te, vae, raw = dl("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"), dl("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors"), dl("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf")
E = {k: glob.glob(d + "/**/sd-cli", recursive=True)[0] for k, d in (("old", "o"), ("new", "b"))}; I, bad = {}, 0
def run(n, arm, dit, *x, expect=0):
    global bad
    a = [E[arm], "--diffusion-model", dit, "--llm", te, "--vae", vae, "--cfg-scale", "1", "--steps", "4", "-W", "384", "-H", "384", "-s", "42", "--rng", "cpu", "-p", "a red fox in the snow, 35mm photo", "-v", "-o", n + ".png", *x]
    t = time.time(); p = subprocess.run(a, capture_output=True, text=True); o = p.stdout + p.stderr; open(n + ".log", "w").write(o)
    why = [l[-190:] for l in o.splitlines() if "cannot run the operation" in l or "compilation failed" in l][:2]
    print("Z RENDER", n, arm, "rc", p.returncode, "%.0f s" % (time.time() - t), why, flush=True)
    if p.returncode == 0: I[n] = np.asarray(Image.open(n + ".png").convert("RGB")).astype(float)
    elif not expect: bad += 1; print(o[-1500:])
run("raw_old", "old", raw, expect=1); run("raw_new", "new", raw, expect=1)   # BF16 weights on a GPU without BF16
c = "models/klein4b.gguf"
run("old", "old", c, "--clip-on-cpu"); run("new", "new", c, "--clip-on-cpu"); run("new2", "new", c, "--clip-on-cpu"); run("cpu", "new", c, "--clip-on-cpu", "--backend", "diffusion=cpu")
def q(x, y):
    if x not in I or y not in I: return float("nan")
    d = ((I[x] - I[y]) ** 2).mean(); return 99.0 if d == 0 else 10 * np.log10(255 ** 2 / d)
print("Z PSNR new/new2 %.2f old/new %.2f old/cpu %.2f new/cpu %.2f dB, picture std %.1f" % (q("new", "new2"), q("old", "new"), q("old", "cpu"), q("new", "cpu"), I["new"].std() if "new" in I else -1))
raise SystemExit(bool(bad))
