import base64, hashlib, json, os, socket, subprocess, sys, time, urllib.error, urllib.request
import numpy as np, io
from PIL import Image
M = json.load(open("models.json")); bad = []
def ok(name, cond, info=""):
    print("PASS" if cond else "FAIL", name, info, flush=True); bad.extend([] if cond else [name])
class Server:
    def __init__(s, arm):
        k = socket.socket(); k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]; k.close(); s.arm = arm
        s.p = subprocess.Popen([f"{arm}/sd-server", "--diffusion-model", M["dit"], "--vae", M["vae"], "--llm", M["llm"], "--vae-format", "flux2", "--listen-ip", "127.0.0.1", "--listen-port", str(s.port), "--threads", "4", "--mmap", "-v"], stdout=open(f"{arm}.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(300):
            try: s.caps = s.call("/sdcpp/v1/capabilities")[1]; break
            except OSError: time.sleep(1)
    def call(s, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{s.port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=60) as x: return x.status, json.loads(x.read() or b"null")
        except urllib.error.HTTPError as e: return e.code, e.read().decode()[:300]
    def run(s, cancel_at=None, **kw):
        body = {"prompt": "a red fox sitting in fresh snow at dawn", "width": 256, "height": 256, "seed": 42, "sample_params": {"sample_steps": 4, "guidance": {"txt_cfg": 1.0}}, "output_format": "png", **kw}
        c, j = s.call("/sdcpp/v1/img_gen", body); assert c in (200, 202), (c, j); t = time.time(); sent = False
        while True:
            _, q = s.call(f"/sdcpp/v1/jobs/{j['id']}")
            if cancel_at and not sent and time.time() - t > cancel_at: sent = True; print("cancel", s.call(f"/sdcpp/v1/jobs/{j['id']}/cancel", {}), flush=True)
            if q["status"] not in ("queued", "generating", "running"): return q
            time.sleep(.3)
    def close(s): s.p.terminate(); s.p.wait(60)
img = lambda q, i=0: base64.b64decode(q["result"]["images"][i]["b64_json"])
arr = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).astype(int)
def lat(q, i=0):
    d = q["result"]["images"][i]["latent"]; assert d["dtype"] == "float32"
    return np.frombuffer(base64.b64decode(d["b64"]), "<f4").reshape(d["shape"])
TILE = {"vae_tiling_params": {"enabled": True, "tile_size_w": 128, "tile_size_h": 128, "target_overlap": 0.5}}
HIRES = {"hires": {"enabled": True, "upscaler": "Latent", "target_width": 384, "target_height": 384, "steps": 2, "denoising_strength": 0.5}}
b = Server("base"); f = b.caps["features_by_mode"]["img_gen"]; ok("base does not offer it", "output_latent" not in f)
B = {k: b.run(**kw) for k, kw in (("one", {}), ("two", {"batch_count": 2}), ("tile", TILE), ("hires", HIRES))}; b.close()
h = Server("head"); g = h.caps["features_by_mode"]["img_gen"]; ok("head offers it", g.pop("output_latent", None) is True); ok("other features equal", g == f)
H = {k: h.run(**kw) for k, kw in (("one", {}), ("two", {"batch_count": 2}), ("tile", TILE), ("hires", HIRES))}
for k in B:
    ok(f"flag off {k}: png equal", [img(B[k], i) for i in range(len(B[k]["result"]["images"]))] == [img(H[k], i) for i in range(len(H[k]["result"]["images"]))], f"{len(H[k]['result']['images'])} {arr(img(H[k])).shape} {hashlib.sha256(img(H[k])).hexdigest()[:12]}")
for bad_value in ("yes", 1, None): c, t = h.call("/sdcpp/v1/img_gen", {"prompt": "x", "output_latent": bad_value}); ok(f"output_latent {bad_value!r} refused", c == 400, f"{c} {t}")
ok("flag false gives a png", img(h.run(output_latent=False)) == img(H["one"]))
one, two, hi = h.run(output_latent=True), h.run(output_latent=True, batch_count=2), h.run(output_latent=True, **HIRES)
ok("item keys", set(one["result"]["images"][0]) == {"index", "latent", "generation_info"}, str(set(one["result"]["images"][0])))
print("info", json.dumps(one["result"]["images"][0]["generation_info"])[:300], [x["generation_info"].get("seed") for x in two["result"]["images"]])
ok("shapes", lat(one).shape == (1, 128, 16, 16) and lat(two, 1).shape == (1, 128, 16, 16) and lat(hi).shape == (1, 128, 24, 24))
ok("batch item 0 equals the single one", np.array_equal(lat(one), lat(two))); ok("batch items differ", not np.array_equal(lat(two), lat(two, 1)))
q = h.run(cancel_at=1.0, output_latent=True, width=512, height=512); ok("cancel", q["status"] == "cancelled", q["status"])
ok("latent after a cancel", np.array_equal(lat(h.run(output_latent=True)), lat(one))); ok("png after latents", img(h.run()) == img(H["one"]))
c, t = h.call("/sdapi/v1/txt2img", {"prompt": "a red fox", "width": 256, "height": 256, "steps": 1, "cfg_scale": 1}); ok("sdapi route", c == 200, str(c))
h.close(); L = open("head.log").read(); ok("latent path ran", L.count("latents without the VAE decode") == 4, str(L.count("latents without the VAE decode")))
import torch
from diffusers import AutoencoderKLFlux2
from safetensors.torch import load_file
v = AutoencoderKLFlux2(); v.load_state_dict(load_file(M["vae"]), strict=True); v.eval()
mean, std = v.bn.running_mean.view(1, -1, 1, 1), torch.sqrt(v.bn.running_var.view(1, -1, 1, 1) + v.config.batch_norm_eps)
for n, z, ref in (("one", lat(one), img(H["one"])), ("two/1", lat(two, 1), img(H["two"], 1)), ("hires", lat(hi), img(H["hires"]))):
    with torch.inference_mode():
        z = torch.from_numpy(z.copy()) * std + mean; a, c, y, x = z.shape
        o = v.decode(z.reshape(a, c // 4, 2, 2, y, x).permute(0, 1, 4, 2, 5, 3).reshape(a, c // 4, y * 2, x * 2)).sample[0]
    p = ((o / 2 + .5).clamp(0, 1) * 255).round().permute(1, 2, 0).numpy().astype(int); d = abs(p - arr(ref))
    ok(f"decode of {n}", d.max() <= 1, f"max {d.max()} mean {d.mean():.4f} std of picture {p.std():.1f}")
print("bad", bad); sys.exit(bool(bad))
