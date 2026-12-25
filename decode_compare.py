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
def run(px, latent):
    j = call("/sdcpp/v1/img_gen", {"prompt": "a red fox sitting in fresh snow at dawn", "width": px, "height": px, "seed": 42, "sample_params": {"sample_steps": 1, "guidance": {"txt_cfg": 1.0}}, "output_format": "png", "output_latent": latent})
    while True:
        q = call(f"/sdcpp/v1/jobs/{j['id']}")
        if q["status"] in ("completed", "failed", "cancelled"): return q["result"]["images"][0]
        time.sleep(.5)
dec = lambda: float(re.findall(r"decode_first_stage completed, taking ([\d.]+)", open("server.log", errors="replace").read())[-1])
print("RESULT machine", platform.platform(), platform.machine(), N, "threads", flush=True)
subprocess.run([sys.executable, __file__, BIN, ST, "load"], check=True); v = tv(); v.prepare(M["vae"])
import torch; print("RESULT torch", torch.__version__, torch.backends.cpu.get_cpu_capability())
bad = 0
for px in (512, 1024):
    L = run(px, True)["latent"]; z = (L["shape"], base64.b64decode(L["b64"])); T = []; E = []
    for who in "etteet" if px == 512 else "ette":
        if who == "e": pic = base64.b64decode(run(px, False)["b64_json"]); E.append(dec())
        else: t = time.time(); im = v.decode([z], M["vae"], threads=N)[0]; T.append(round(time.time() - t, 1))
    d = abs(np.asarray(im).astype(int) - np.asarray(Image.open(io.BytesIO(pic)).convert("RGB")).astype(int)).max(); bad += d > 1
    print("RESULT", px, "engine", E, "pytorch", T, "max difference", d, flush=True)
p.terminate(); sys.exit(bool(bad))
