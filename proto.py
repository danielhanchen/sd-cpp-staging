"""Colour shift of a tiled VAE decode against the whole decode of the same latent (torch, CPU), and ways to remove it.
usage: proto.py VAE PICTURE   VAE = flux2 | flux1 | qwen21. Tiling = sd.cpp's plan and blend (src/runtime/tiling.cpp)."""
import json, math, os, subprocess, sys, time
import numpy as np, torch
from PIL import Image
torch.set_grad_enabled(False); name, pic = sys.argv[1:3]; PX = int(os.environ.get("PX", "1024")); QUICK = os.environ.get("QUICK")
import diffusers
repo, cls, S = {"flux2": ("unsloth/flux-3-image-klein-FP8", "AutoencoderKLFlux2", 8), "flux1": ("unsloth/FLUX.1-schnell", "AutoencoderKL", 8), "qwen21": ("unsloth/Qwen-Image-2.1", "AutoencoderKLQwenImage21", 16)}[name]
vae = getattr(diffusers, cls).from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32).eval(); U = 16 // S   # tiles move in steps of 16 px, as in sd.cpp for FLUX.2 and Qwen; FLUX.1 there uses 8
if name == "flux1": U = 1
im = Image.open(pic).convert("RGB").resize((PX, PX), Image.LANCZOS); x = torch.from_numpy(np.asarray(im)).float().permute(2, 0, 1)[None] / 127.5 - 1
if name == "qwen21": x = torch.cat([x, torch.ones_like(x[:, :1])], 1)[:, :vae.config.in_channels][:, :, None]
z = vae.encode(x).latent_dist.mode(); print("latent", tuple(z.shape), flush=True)
dec = lambda z: vae.decode(z, return_dict=False)[0]  # noqa: E731

# --- sd.cpp's plan and blend, in units of U latents
def plan(dim, tile, ov):
    if tile >= dim: return [(0, 0, 0)]
    ext = dim - tile; tgt = ext / ((1 - ov) * tile); lo_ = 1 + (ext - 1) // (tile - 1); hi_ = max(1, 2 * ext // tile); cl = lambda v: min(max(v, lo_), hi_)  # noqa: E731
    lo, hi = cl(math.floor(tgt)), cl(math.ceil(tgt)); er = lambda c: abs(1 / c - 1 / tgt); n = hi if er(hi) < er(lo) else lo; pos = [i * ext // n for i in range(n + 1)]  # noqa: E731
    return [(p, pos[i - 1] + tile - p if i else 0, p + tile - pos[i + 1] if i < n else 0) for i, p in enumerate(pos)]
def ramp(n, a, b):
    i = torch.arange(n, dtype=torch.float32); w = torch.ones(n)
    if a: w = torch.where(i < a, i / a, w)
    if b: w = torch.where(i >= n - b, (n - i) / b, w)
    w = w.clamp(0, 1); return w * w * w * (w * (w * 6 - 15) + 10)
def tiled(z, px, ov, f=dec, scale=None):
    k = S * U if scale is None else scale * U; H, W = z.shape[-2] // U, z.shape[-1] // U; t = px // (S * U); out = None; n = 0
    for (y, ya, yb) in plan(H, t, ov):
        for (x_, xa, xb) in plan(W, t, ov):
            o = f(z[..., y * U:(y + t) * U, x_ * U:(x_ + t) * U]); n += 1
            if out is None: out = torch.zeros(*o.shape[:-2], H * k, W * k)
            out[..., y * k:y * k + o.shape[-2], x_ * k:x_ * k + o.shape[-1]] += o * ramp(o.shape[-2], ya * k, yb * k)[:, None] * ramp(o.shape[-1], xa * k, xb * k)
    return out, n

# --- group norm with statistics taken elsewhere
GN = [m for m in vae.decoder.modules() if isinstance(m, torch.nn.GroupNorm)]; MODE = {"m": None}; ST = {}
def gn(self, h):
    if MODE["m"] is None: return torch.nn.functional.group_norm(h, self.num_groups, self.weight, self.bias, self.eps)
    b, c = h.shape[:2]; g = h.reshape(b, self.num_groups, -1)
    if MODE["m"] == "rec": s = ST.setdefault(id(self), []); s.append((g.mean(-1), g.var(-1, unbiased=False))); m, v = s[-1]
    else: m, v = ST[id(self)] if id(self) in ST else (g.mean(-1), g.var(-1, unbiased=False))
    v_ = 1 / (v + self.eps).sqrt(); sh = (b, c, *[1] * (h.dim() - 2)); r = lambda t: t.repeat_interleave(c // self.num_groups, 1).reshape(sh)  # noqa: E731
    return (h - r(m)) * r(v_) * self.weight.reshape(1, c, *sh[2:]) + self.bias.reshape(1, c, *sh[2:])
for m in GN: m.forward = gn.__get__(m)
def pool():
    for k, s in list(ST.items()): m = torch.stack([a for a, _ in s]); v = torch.stack([b for _, b in s]); M = m.mean(0); ST[k] = (M, (v + (m - M) ** 2).mean(0))
def stats(f): ST.clear(); MODE["m"] = "rec"; r = f(); pool(); MODE["m"] = "use"; return r
def off(): MODE["m"] = None; ST.clear()

def small(z, px):   # nearest picks keep each value's spread, unlike an average
    n = px // S; i = lambda d: torch.linspace(0, d - 1, n).round().long(); return z[..., i(z.shape[-2]), :][..., i(z.shape[-1])]  # noqa: E731
def mosaic(z, px, b):   # whole b x b blocks, spread evenly: local structure and overall spread both stay
    n = px // S // b; H, W = z.shape[-2:]; f = lambda d: [round(i * (d - b) / max(n - 1, 1)) for i in range(n)]  # noqa: E731
    return torch.cat([torch.cat([z[..., y:y + b, x:x + b] for x in f(W)], -1) for y in f(H)], -2)
def small_area(z, px): n = px // S; q = z.reshape(-1, 1, *z.shape[-2:]); q = torch.nn.functional.adaptive_avg_pool2d(q, n); return q.reshape(*z.shape[:-2], n, n)
FA = os.environ.get("REF", "ComfyUI")
def reference(z, t, o):
    sys.path.insert(0, FA); import comfy.utils as CU
    f = lambda a: dec(a); q = lambda tx, ty: CU.tiled_scale(z, f, tx, ty, o, upscale_amount=S, output_device="cpu")  # noqa: E731
    return (q(t // 2, t * 2) + q(t * 2, t // 2) + q(t, t)) / 3

def rgb(o): return ((o[0, :3] if o.dim() == 4 else o[0, :3, 0]).clamp(-1, 1) + 1) * 127.5
R = []
def score(tag, o, s, n=0):
    a, b = rgb(W0), rgb(o); d = a - b; ps = lambda e: round(float(10 * torch.log10(65025 / (e ** 2).mean().clamp_min(1e-9))), 2); sat = lambda t: float((t.max(0)[0] - t.min(0)[0]).mean())  # noqa: E731
    lf = torch.nn.functional.avg_pool2d(d[None], 32)[0]; r = dict(vae=name, pic=pic, px=PX, tag=tag, s=round(s, 1), tiles=n, psnr=ps(d), psnr_colour=ps(lf), mean=[round(-float(c.mean()), 2) for c in d], sat=round(sat(b) / sat(a), 4), worst32=round(float(lf.abs().max()), 1)); R.append(r); print("RES", json.dumps(r), flush=True)
    Image.fromarray(b.permute(1, 2, 0).round().byte().numpy()).save(f"out/{name}_{os.path.basename(pic)[:-4]}_{tag}.png")
def go(tag, f):
    t = time.time()
    try: o = f(); o, n = o if isinstance(o, tuple) else (o, 0); score(tag, o, time.time() - t, n)
    except Exception as e: print("RES_ERR", tag, repr(e)[:400], flush=True)  # noqa: BLE001
    off()
os.makedirs("out", exist_ok=True); t = time.time(); W0 = dec(z); print("whole", round(time.time() - t, 1), "s", "group norms", len(GN), flush=True); score("whole", W0, time.time() - t)
for px in (256, 512, 768) if not os.environ.get("ONLY") else ():
    for ov in ((.5,) if QUICK else (.25, .5)): go(f"t{px}_o{int(ov * 100)}", lambda: tiled(z, px, ov))
ONLY = os.environ.get("ONLY", "")
if GN:
    for px in (256, 512):
        for b in (2, 4, 8, 16):
            if b * S < px and px < PX: go(f"mosaic{px}b{b}_t256", lambda: (stats(lambda: dec(mosaic(z, px, b))), tiled(z, 256, .5))[1])
if GN and not ONLY:
    for px in (256, 512):
        go(f"small{px}_t256", lambda: (stats(lambda: dec(small(z, px))), tiled(z, 256, .5))[1]); go(f"area{px}_t256", lambda: (stats(lambda: dec(small_area(z, px))), tiled(z, 256, .5))[1])
        go(f"small{px}_t512", lambda: (stats(lambda: dec(small(z, px))), tiled(z, 512, .5))[1]) if px == 512 or not QUICK else None
    go("twopass_t256", lambda: (stats(lambda: tiled(z, 256, 0.0)), tiled(z, 256, .5))[1])   # statistics pooled over all tiles
    # the middle block sees the whole latent (cheap at that size), only the upsampling blocks are tiled
    D = vae.decoder; pre = lambda z: D.mid_block(D.conv_in(vae.post_quant_conv(z) if getattr(vae, "post_quant_conv", None) is not None else z)); up = lambda h: [h := b(h) for b in D.up_blocks][-1]; post = lambda h: D.conv_out(D.conv_act(D.conv_norm_out(up(h))))  # noqa: E731
    go("mid", lambda: post(pre(z)))   # must equal the whole decode
    go("mid_t256", lambda: tiled(pre(z), 256, .5, post)); go("mid_t512", lambda: tiled(pre(z), 512, .5, post))
    for px in (256, 512): go(f"mid_small{px}_t256", lambda: (stats(lambda: post(small(pre(z), px))), tiled(pre(z), 256, .5, post))[1]) if not QUICK else None
    go("mid_twopass_t256", lambda: (stats(lambda: tiled(pre(z), 256, 0.0, post)), tiled(pre(z), 256, .5, post))[1])
    # exact: every norm waits for all tiles, so its statistics are those of the whole picture
if os.path.isdir(FA) and z.dim() == 4: go("reference_512", lambda: reference(z, 512 // S, 128 // S)); go("reference_256", lambda: reference(z, 256 // S, 64 // S))
json.dump(R, open(f"out/{name}_{os.path.basename(pic)[:-4]}.json", "w"))
