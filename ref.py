# The diffusers pipeline (prompt as typed) with the same two GGUF files, noise and sigmas.
import gc, os, sys, time, gguf, numpy as np, torch
from huggingface_hub import hf_hub_download as g, snapshot_download
from accelerate import init_empty_weights
from transformers import AutoTokenizer, AutoConfig, Qwen3Model
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, GGUFQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel
torch.set_grad_enabled(False); R = "Tongyi-MAI/Z-Image-Turbo"; dl = lambda r, f: g(r, f, local_dir="m")
s = snapshot_download(R, allow_patterns=["tokenizer/*", "text_encoder/config.json", "vae/*", "scheduler/*", "transformer/config.json", "model_index.json"], local_dir="zi")
cfg = AutoConfig.from_pretrained(s + "/text_encoder"); f = dl("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")
M = {"token_embd": "embed_tokens", "output_norm": "norm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
     "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
sd = {}
for t in gguf.GGUFReader(f).tensors:
    n = t.name.split(".")
    if t.name == "output.weight": continue
    k = f"layers.{n[1]}.{M[n[2]]}.{n[3]}" if n[0] == "blk" else f"{M[n[0]]}.{n[1]}"
    sd[k] = torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), copy=True)).to(torch.bfloat16)
with init_empty_weights(include_buffers=False): te = Qwen3Model(cfg)
print("Z REF encoder", te.load_state_dict(sd, strict=True, assign=True), flush=True); te.eval(); del sd
pipe = ZImagePipeline(FlowMatchEulerDiscreteScheduler.from_pretrained(s + "/scheduler"), None, te, AutoTokenizer.from_pretrained(s + "/tokenizer"), None)
P = dict(plain="a red fox in the snow, 35mm photo", clock="a train station clock (showing 10:30), morning light", ratio="a wide cinematic photo (16:9) of a lighthouse", sign="a cafe sign that says COFFEE BREAK in neon letters")
E = {k: [e.float() for e in pipe._encode_prompt([v], torch.device("cpu"))] for k, v in P.items()}; print("Z REF tokens", {k: e[0].shape[0] for k, e in E.items()}, flush=True)
pipe.text_encoder = None; del te, pipe; gc.collect()
tr = ZImageTransformer2DModel.from_single_file(dl("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float32), config=s, subfolder="transformer", torch_dtype=torch.float32)
vae = AutoencoderKL.from_pretrained(s + "/vae", torch_dtype=torch.float32)
pipe = ZImagePipeline(FlowMatchEulerDiscreteScheduler.from_pretrained(s + "/scheduler"), vae, None, None, tr); os.makedirs("out", exist_ok=True)
for k in P:
    t = time.time(); lat = torch.randn((1, 16, 64, 64), generator=torch.Generator().manual_seed(42))
    im = pipe(prompt=None, prompt_embeds=E[k], latents=lat, height=512, width=512, num_inference_steps=6, sigmas=[1 - i / 6 for i in range(6)], guidance_scale=0.0).images[0]
    im.save(f"out/zimage_ref_{k}.png"); print("Z REF", k, f"{time.time() - t:.0f}s", [round(float(x), 6) for x in pipe.scheduler.sigmas], flush=True)
