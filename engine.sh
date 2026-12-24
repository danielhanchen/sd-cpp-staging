# usage: engine.sh MODEL SDCLI   the same picture with whole and tiled decodes, tiles with their own (old) or shared (new) statistics
set -u; M=$1; CLI=$2; PX=${PX:-1024}; mkdir -p out m; dl(){ v/bin/hf download "$1" "$2" --local-dir m/${1//\//_} >/dev/null && echo "m/${1//\//_}/$2"; }
case $M in
 klein3) D=$(dl unsloth/flux-3-image-klein-GGUF flux-3-image-klein-Q4_K_M.gguf); V=$(dl unsloth/flux-3-image-klein-FP8 vae/diffusion_pytorch_model.safetensors); L=$(dl ${KTE_REPO:-unsloth/Qwen3-VL-4B-Instruct-GGUF} Qwen3-VL-4B-Instruct-Q8_0.gguf); X="--steps ${STEPS:-4} --cfg-scale 1";;
 zimage) D=$(dl unsloth/Z-Image-Turbo-GGUF z-image-turbo-Q4_K_M.gguf); V=$(dl ${ZVAE_REPO:-unsloth/FLUX.1-schnell} ae.safetensors); L=$(dl unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf); X="--steps ${STEPS:-4} --cfg-scale 1";;
esac
run(){ tag=$1; shift; /usr/bin/time -v env SD_TILE_SHARED_NORM=$N $CLI --diffusion-model $D --vae $V --llm $L --mmap ${EXTRA:-} -p "a red fox in the snow at sunset, pine trees, detailed fur" -W $PX -H $PX --seed 42 $X -o out/${M}_$tag.png -v "$@" > out/${M}_$tag.log 2>&1; echo "ENG $M $tag rc=$? $(grep -oE 'vae decode graph completed, taking [0-9.]+s|VAE decode tile size: .*|processing [0-9]+ tiles|no shared norm.*' out/${M}_$tag.log | tr '\n' ' ') rss=$(grep Maximum out/${M}_$tag.log | grep -oE '[0-9]+$') $(grep -iE 'vae.*compute buffer|compute buffer.*vae' out/${M}_$tag.log | tail -1 | cut -c1-160)"; }
N=0 run whole; N=0 run whole2
N=0 run t256_n0 --vae-tiling --vae-tile-size 256; N=1 run t256_n1 --vae-tiling --vae-tile-size 256; N=1 run t256_n1_o25 --vae-tiling --vae-tile-size 256 --vae-tile-overlap 0.25
N=0 run t512_n0 --vae-tiling --vae-tile-size 512; N=1 run t512_n1_o25 --vae-tiling --vae-tile-size 512 --vae-tile-overlap 0.25; N=0 run t256_n0_b --vae-tiling --vae-tile-size 256
v/bin/python - $M <<'P'
import glob, sys, numpy as np; from PIL import Image
m = sys.argv[1]; L = lambda t: np.asarray(Image.open(f"out/{m}_{t}.png").convert("RGB")).astype(float); a = L("whole")
for f in ["whole2", "t256_n0", "t256_n1", "t256_n1_o25", "t512_n0", "t512_n1_o25", "t256_n0_b"]:
    try: b = L(f)
    except Exception as e: print("CMP", m, f, repr(e)[:80]); continue
    d = b - a; h, w = d.shape[:2]; q = d[:h // 32 * 32, :w // 32 * 32].reshape(h // 32, 32, w // 32, 32, 3).mean((1, 3)); p = lambda e: 99.0 if (e ** 2).mean() == 0 else 10 * np.log10(65025 / (e ** 2).mean()); s = lambda x: (x.max(-1) - x.min(-1)).mean()
    print("CMP", m, f, f"psnr={p(d):.2f} colour={p(q):.2f} mean={d.mean((0, 1)).round(2).tolist()} sat={s(b) / s(a):.4f} worst32={abs(q).max():.1f}", flush=True)
P
