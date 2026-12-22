"""LPIPS (alex) and PSNR of q_<model>_{old,new,f32}_<seed>.png in DIR"""
import json, sys
from pathlib import Path
import lpips, numpy as np, torch
from PIL import Image
D = Path(sys.argv[1]); L = lpips.LPIPS(net="alex", verbose=False); A = lambda p: np.asarray(Image.open(p).convert("RGB")).astype("float32"); T = lambda x: torch.from_numpy(x / 127.5 - 1).permute(2, 0, 1)[None]; R = {}
for f in sorted(D.glob("q_*_old_*.png")):
    m, s = f.stem[2:].rsplit("_old_", 1); I = {k: A(D / f"q_{m}_{k}_{s}.png") for k in ("old", "new", "f32") if (D / f"q_{m}_{k}_{s}.png").exists()}
    for a, b in (("old", "f32"), ("new", "f32"), ("new", "old")):
        if a in I and b in I: e = float(((I[a] - I[b]) ** 2).mean()); v = (round(float(L(T(I[a]), T(I[b]))), 5), None if e == 0 else round(10 * np.log10(65025 / e), 2)); R.setdefault(f"{m} {a} vs {b}", []).append(v); print("Z LPIPS", m, s, a, b, *v, flush=True)
for k, v in R.items(): print("Z MEAN", k, "lpips", round(sum(x[0] for x in v) / len(v), 5), "psnr", [x[1] for x in v])
