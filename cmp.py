import glob, lpips, numpy as np, os, torch
from PIL import Image
f = {os.path.basename(x)[:-4]: x for x in glob.glob("pics/**/*.png", recursive=True)}; net = lpips.LPIPS(net="alex", verbose=False)
T = lambda k: torch.from_numpy(np.array(Image.open(f[k]).convert("RGB"))).permute(2, 0, 1)[None].float() / 127.5 - 1
for k in ("plain", "clock", "ratio", "sign"):
    with torch.no_grad(): print("Z LPIPS", k, *(f"{a} {float(net(T(f'zimage_{a}_{k}'), T(f'zimage_ref_{k}'))):.4f}" for a in ("before", "after")), flush=True)
W = [Image.open(f[f"zimage_{a}_{k}"]).convert("RGB") for k in ("plain", "clock", "ratio", "sign") for a in ("before", "after", "ref")]
s = Image.new("RGB", (3 * 512, 4 * 512))
for i, w in enumerate(W): s.paste(w, (i % 3 * 512, i // 3 * 512))
os.makedirs("out", exist_ok=True); s.save("out/sheet_before_after_ref.png")
