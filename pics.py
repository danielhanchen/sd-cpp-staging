import hashlib, re, subprocess, time
from huggingface_hub import hf_hub_download as g
dl = lambda r, f: g(r, f, local_dir="m")
b = ["--diffusion-model", dl("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), "--llm", dl("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"), "--vae", dl("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors"), "--cfg-scale", "1", "--steps", "2", "-W", "256", "-H", "256", "-s", "42", "--rng", "cpu", "-p", "a red fox in the snow, 35mm photo", "-v"]
C = {"plain": [], "layers": ["--params-backend", "disk", "--max-vram", "0.7"], "layers_mmap": ["--params-backend", "disk", "--max-vram", "0.7", "--mmap"], "layers_ram": ["--params-backend", "cpu", "--max-vram", "0.7"]}
bad = 0
for c, x in C.items():
    H = {}
    for arm in ("base", "head", "head", "base"):
        t = time.time(); p = subprocess.run([f"./{arm}/sd-cli", *b, *x, "-o", "o.png"], capture_output=True, text=True); o = p.stdout + p.stderr; w = time.time() - t
        L = re.findall(r"loading tensors completed, taking ([0-9.]+)s \(read: ([0-9.]+)s", o); n = sum(0.195 <= float(a) < 0.225 for a, _ in L); seg = re.findall(r"(\d+) segments", o)
        h = hashlib.sha256(open("o.png", "rb").read()).hexdigest()[:12] if p.returncode == 0 else "FAILED"; H.setdefault(arm, []).append(h)
        print("Z PIC", c, arm, "rc", p.returncode, "%.1f s" % w, "png", h, "| loads", len(L), "sum %.2f s" % sum(float(a) for a, _ in L), "at 0.20 to 0.22 s:", n, "| segments", seg[:4], flush=True)
        open(f"log_{c}_{arm}{len(H[arm])}.txt", "w").write(o)
        if p.returncode: print(o[-1200:])
    ok = len({*H["base"], *H["head"]}) == 1 and "FAILED" not in H["base"]; bad += not ok; print("Z PNG", c, "EQUAL" if ok else "NOT EQUAL", flush=True)
raise SystemExit(bool(bad))
