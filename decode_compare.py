"""One latent, two decoders: sd-server's own VAE decode and Unsloth Studio's PyTorch decode, on this machine."""
import base64, io, json, os, platform, re, socket, subprocess, sys, time, types, urllib.request
import numpy as np
from PIL import Image
BIN, ST = sys.argv[1], os.path.abspath(sys.argv[2]); M = json.load(open("models.json")); N = os.cpu_count()
def tv():
    for n, p in (("core", "core"), ("core.inference", "core/inference")):
        m = types.ModuleType(n); m.__path__ = [os.path.join(ST, p)]; sys.modules[n] = m
    from core.inference import sd_cpp_torch_vae as v
    return v
if len(sys.argv) > 3:   # fresh process: what the first picture pays
    t = time.time(); v = tv(); v.prepare(M["vae"]); print("RESULT first load of torch, diffusers and the decoder %.1f s, folded %s" % (time.time() - t, v.FOLD_STATS)); sys.exit()
k = socket.socket(); k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]; k.close()
p = subprocess.Popen([BIN, "--diffusion-model", M["dit"], "--vae", M["vae"], "--llm", M["llm"], "--vae-format", "flux2", "--listen-ip", "127.0.0.1", "--listen-port", str(port), "--threads", str(N), "--mmap", "-v"], stdout=open("server.log", "w"), stderr=subprocess.STDOUT)
def call(path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as x: return json.loads(x.read())
for _ in range(300):
    try: call("/sdcpp/v1/capabilities"); break
    except OSError: time.sleep(1)
PROMPT, SEED = [""], [42]
def run(px, latent):
    j = call("/sdcpp/v1/img_gen", {"prompt": PROMPT[0], "width": px, "height": px, "seed": SEED[0], "sample_params": {"sample_steps": 1, "guidance": {"txt_cfg": 1.0}}, "output_format": "png", "output_latent": latent})
    while True:
        q = call(f"/sdcpp/v1/jobs/{j['id']}")
        if q["status"] in ("completed", "failed", "cancelled"): return q["result"]["images"][0]
        time.sleep(.5)
dec = lambda: float(re.findall(r"decode_first_stage completed, taking ([\d.]+)", open("server.log", errors="replace").read())[-1])

import torch, contextlib
from diffusers import AutoencoderKLFlux2
from safetensors.torch import load_file
v = tv(); v.prepare(M["vae"]); R = AutoencoderKLFlux2(); R.load_state_dict(load_file(M["vae"]), strict=True); R = R.eval().double()
mean, std = R.bn.running_mean.view(1, -1, 1, 1), torch.sqrt(R.bn.running_var.view(1, -1, 1, 1) + R.config.batch_norm_eps); tot = np.zeros((2, 3))
for q, SEED[0] in (("a small coffee shop with a wooden sign that says \"GOOD MORNING\", a bicycle leaning on the wall, watercolor illustration", 42), ("a small coffee shop with a wooden sign that says \"GOOD MORNING\", a bicycle leaning on the wall, watercolor illustration", 43), ("a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", 42), ("a city street at night in the rain, neon lights", 1), ("a city street at night in the rain, neon lights", 2), ("a city street at night in the rain, neon lights", 3)):
    PROMPT[0] = q; L = run(512, True)["latent"]; raw = base64.b64decode(L["b64"]); eng = np.asarray(Image.open(io.BytesIO(base64.b64decode(run(512, False)["b64_json"]))).convert("RGB")).astype(int)
    pt = np.asarray(v.decode([(L["shape"], raw)], M["vae"], threads=N)[0]).astype(int)
    z = torch.from_numpy(np.frombuffer(raw, "<f4").reshape(L["shape"]).copy()).double() * std + mean; a, c, y, x = z.shape; t = time.time()
    with torch.inference_mode(): o = R.decode(z.reshape(a, c // 4, 2, 2, y, x).permute(0, 1, 4, 2, 5, 3).reshape(a, c // 4, y * 2, x * 2)).sample[0]
    ref = ((o / 2 + .5).clamp(0, 1) * 255).round().permute(1, 2, 0).numpy().astype(int); row = [[(abs(k - ref) >= n).sum() for n in (1, 2, 3)] for k in (eng, pt)]; tot += np.array(row)
    print("RESULT", q[:30], "values off by >=1, >=2, >=3 from the float64 decode: engine", row[0], "pytorch", row[1], "of", ref.size, "engine against pytorch max", abs(eng - pt).max(), "%.0f s" % (time.time() - t), flush=True)
print("RESULT total engine", tot[0], "pytorch", tot[1]); p.terminate()
