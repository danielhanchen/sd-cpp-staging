#!/bin/bash
# Mac: (A) the engine that Studio installs today draws undistilled Z-Image Q4_K_M with this Mac's own kernels and with those of Macs before the M5; (B) FLUX.2 klein: time of a new prompt
# with the 16-bit and the 8-bit text encoder, only from files that are already here. Downloads 7.7 GB for A, below its own folder. Log: results/pic.log
set -u; W=${MACDEC29:-$HOME/work/ws81_dec29}; O=$W/results; mkdir -p "$O" "$W/m"; cd "$W" || exit 1; exec >> "$O/pic.log" 2>&1
S=$(date +%s); say() { echo "[$(( $(date +%s) - S )) s] $*"; }; SIDE=${SIDE:-512}; STEPS=${STEPS:-20}
say "HOST $(sysctl -n machdep.cpu.brand_string) $(sw_vers -productVersion) $(sysctl -n hw.memsize)"; df -h "$W" | tail -1
Z=sd-master-982-0518b34-ufd67052-bin-Darwin-macOS-arm64.zip
[ -d engine ] || { curl -fsSL --retry 5 -o e.zip "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-ufd67052/$Z" && echo "546970f5c5b20f4c336f8fd6bffda09a493a940e6715c5b92ce0617a5550cb13  e.zip" | shasum -a 256 -c - && unzip -q e.zip -d engine; } || { say "ERROR engine"; echo "=== EXIT 1 ==="; exit 1; }
B=$(find "$W/engine" -name sd-cli -type f | head -1); chmod +x "$B"; say "ENGINE $B"; "$B" --version 2>&1 | head -3
get() { local d="m/$3"; [ -s "$d" ] && return 0; local c; c=$(find "${HF_HOME:-$HOME/.cache/huggingface}/hub" "$HOME/work" -name "$(basename "$2")" -not -path "$W/*" 2>/dev/null | while read -r f; do [ "$(stat -Lf %z "$f" 2>/dev/null)" = "$4" ] && echo "$f" && break; done)
  if [ -n "$c" ]; then ln -s "$c" "$d"; say "HERE ALREADY $3"; return 0; fi
  curl -fsSL --retry 5 --retry-all-errors -C - -o "$d.part" "https://huggingface.co/$1/resolve/main/$2" && [ "$(stat -f %z "$d.part")" = "$4" ] && mv "$d.part" "$d" && say "DOWNLOADED $3 $4"; }
pic() { # name, switch, args...
  local n=$1 e=$2; shift 2; local t=$(date +%s); perl -e 'alarm shift; exec @ARGV' 1500 env $e "$B" "$@" -o "$O/$n.png" -v > "$O/$n.log" 2>&1; local rc=$?
  echo "PIC $n $e rc $rc $(( $(date +%s) - t )) s, png $(stat -f %z "$O/$n.png" 2>/dev/null) bytes | $(tr '\r' '\n' < "$O/$n.log" | grep -oE 'has tensor *= [a-z]+|get_learned_condition completed, taking [0-9.]+ ?m?s|sampling completed, taking [0-9.]+s|decode_first_stage completed, taking [0-9.]+s' | tr '\n' ';')"; }
FOX="A red fox sitting in fresh snow in front of a wooden cabin at dusk, warm light in the window, photo"
if get unsloth/Z-Image-GGUF z-image-Q4_K_M.gguf z.gguf 3850115136 && get unsloth/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf te.gguf 2497281312 && get unsloth/FLUX.1-schnell ae.safetensors ae.safetensors 335304388; then
  for x in "own1 -" "old1 GGML_METAL_TENSOR_DISABLE=1" "old2 GGML_METAL_TENSOR_DISABLE=1" "own2 -"; do set -- $x; [ "$2" = - ] && e=ZZ=0 || e=$2
    pic "zimage_$1" "$e" --diffusion-model m/z.gguf --llm m/te.gguf --vae m/ae.safetensors --diffusion-fa -p "$FOX" -W $SIDE -H $SIDE --seed 9 --steps $STEPS --cfg-scale 4; done
else say "ERROR model files of A"; fi
for d in "${HF_HOME:-$HOME/.cache/huggingface}" "$HOME/.unsloth" "$HOME/.lmstudio" "$HOME/work" "$HOME/models"; do [ -d "$d" ] && find "$d" -path "$W" -prune -o \( -iname 'flux-2-klein-*.gguf' -o -iname 'Qwen3-[48]B-*.gguf' -o -ipath '*klein*diffusion_pytorch_model.safetensors' \) -print 2>/dev/null; done > here.txt; say "FILES OF B HERE:"; cat here.txt
one() { grep -iE "$1" here.txt | while read -r f; do [ -s "$f" ] && echo "$f" && break; done; }
for k in "9b 8B" "4b 4B"; do set -- $k; D=$(one "flux-2-klein-$1-q4_k_m.gguf"); T16=$(one "Qwen3-$2-(BF16|F16)"); T8=$(one "Qwen3-$2-Q8_0"); V=$(one 'klein.*vae/diffusion_pytorch_model.safetensors')
  if [ -n "$D" ] && [ -n "$T16" ] && [ -n "$T8" ] && [ -n "$V" ]; then n=0
    for a in "t16_disk1 $T16 te=disk" "t8_disk1 $T8 te=disk" "t8_card1 $T8 -" "t8_card2 $T8 -" "t8_disk2 $T8 te=disk" "t16_disk2 $T16 te=disk"; do set -- $a; [ "$3" = - ] && p="" || p="--params-backend $3"
      pic "klein_$1" ZZ=0 --diffusion-model "$D" --llm "$2" --vae "$V" --vae-format flux2 --diffusion-fa $p -p "$FOX" -W 768 -H 768 --seed 9 --steps 4 --cfg-scale 1; done; break
  else say "B with klein $1 NOT RUN: files missing (picture model: ${D:-no}, 16-bit: ${T16:-no}, 8-bit: ${T8:-no}, VAE: ${V:-no})"; fi; done
tar -czf pic_results.tgz results; say "DONE"; echo "=== EXIT 0 ==="
