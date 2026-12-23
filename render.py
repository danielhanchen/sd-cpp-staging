import hashlib, os, subprocess, sys
from huggingface_hub import hf_hub_download as g
from PIL import Image
m = sys.argv[1]; dl = lambda r, f: g(r, f, local_dir="m"); te = dl("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")
if m == "zimage": dit, vae, steps = dl("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), dl("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors"), ["--steps", "6", "--sigmas", "1,0.9375,0.857142857,0.75,0.6,0.375,0"]
else: dit, vae, steps = dl("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), dl("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors"), ["--steps", "4"]
P = dict(plain="a red fox in the snow, 35mm photo", clock="a train station clock (showing 10:30), morning light", clock_esc=r"a train station clock \(showing 10:30\), morning light",
         ratio="a wide cinematic photo (16:9) of a lighthouse", ratio_esc=r"a wide cinematic photo \(16:9\) of a lighthouse", sign="a cafe sign that says COFFEE BREAK in neon letters")
os.makedirs("out", exist_ok=True); H = {}
def r(arm, name, **env):
    f = f"out/{m}_{arm}_{name}.png"; exe = "after" if arm.startswith("after") else "before"
    p = subprocess.run([f"./{exe}/sd-cli", "--diffusion-model", dit, "--llm", te, "--vae", vae, "--cfg-scale", "1", *steps, "-W", "512", "-H", "512", "-s", "42", "--rng", "cpu", "-p", P[name], "-o", f], capture_output=True, text=True, env={**os.environ, **env})
    if p.returncode or not os.path.exists(f): print("Z IMG RENDER FAILED", arm, name, (p.stdout + p.stderr)[-1500:], flush=True); return
    H[arm, name] = hashlib.sha256(Image.open(f).convert("RGB").tobytes()).hexdigest()[:12]; print("Z IMG", m, arm, name, H[arm, name], flush=True)
r("before", "plain"); r("before2", "plain")
for n in P:
    if n != "plain": r("before", n)
for n in P: r("after", n)
r("after_switch", "clock", SD_LLM_PROMPT_WEIGHTS="1")
bad = 0
for t, x, y, eq in (("control, same call twice", ("before", "plain"), ("before2", "plain"), 1), ("plain: before = after", ("before", "plain"), ("after", "plain"), 1),
                    ("clock: after typed = after escaped", ("after", "clock"), ("after", "clock_esc"), 1), ("clock: after typed = before escaped", ("after", "clock"), ("before", "clock_esc"), 1), ("clock: before typed differs from escaped", ("before", "clock"), ("before", "clock_esc"), 0),
                    ("ratio: after typed = after escaped", ("after", "ratio"), ("after", "ratio_esc"), 1), ("ratio: after typed = before escaped", ("after", "ratio"), ("before", "ratio_esc"), 1), ("ratio: before typed differs from escaped", ("before", "ratio"), ("before", "ratio_esc"), 0),
                    ("COFFEE BREAK: before differs from after", ("before", "sign"), ("after", "sign"), 0), ("clock: switch=1 = before", ("after_switch", "clock"), ("before", "clock"), 1)):
    ok = x in H and y in H and (H[x] == H[y]) == bool(eq); bad += not ok; print("Z IMG", m, "ok  " if ok else "FAIL", t)
print("Z IMG VERDICT", m, "PASS" if not bad else f"FAIL {bad}"); sys.exit(bool(bad))
