"""mkkandinsky6srgolden.py -- the golden of tests/kandinsky6sr_test.cpp.

    mkkandinsky6srgolden.py SRC OUT_DIR

SRC holds four files of Diffusers commit 95f9b8925c34469ccac829866d7ad4e3fca1bd89, checked by
hash: models/transformers/transformer_kandinsky6_sr.py, models/autoencoders/
autoencoder_kandinsky6_sr.py, schedulers/scheduling_piflow.py and pipelines/kandinsky6/
pipeline_kandinsky6_sr.py. They run under an installed Diffusers (0.41) and CPU Torch.

Writes OUT_DIR/kandinsky6sr_tiny/, a tiny random Kandinsky 6 Video SR pipeline laid out as the
release is (its configs in the release's original keys, its weights bf16), and
OUT_DIR/kandinsky6sr_golden.bin: the pipeline on a 5-frame 128 x 128 clip, without tiling or the
latent upscaler, a stage at a time: the encoder on the clip, the noise and both steps on the bf16
run's encoder latent, the decoder on the bf16 run's sample. Each stage runs twice on the same
input, in bf16 as the pipeline runs it (the timestep embeddings and `modulation` layers f32, as
`_keep_in_fp32_modules` keeps them) and in float64 from the same stored weights, so a stage is
judged on its own error rather than on its input's amplified. NABLA attention is the reference's
block mask applied densely in f32 (f64 for the second run), as flex attention computes it. The
noise is radiance's Philox stream of seed 7 (abi/rad_philox.h), element k * 64 + c of latent
token k.

The file is little-endian, in order: the scaled encoder latent `lq` (f32 from the f64 run, then
bf16 from the bf16 run), the sample after the last step (likewise), and the decoded clip in
[-1, 1] as [frames, height, width, 3] (likewise; the bf16 run's f32 output rounded to bf16, the
plugin's output dtype). Latents are [frames, height, width, 64].

Run by hand, like the other mk*golden.py; the build and the suite never call it.
"""
import ast
import copy
import hashlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_grad_enabled(False)
torch.set_num_threads(1)

SOURCES = {
    "transformer_kandinsky6_sr.py": ("diffusers.models.transformers",
                                     "d8fb5449220d2a6a5722aa741290aae6950a6701c6d7db17190aebff934a5143"),
    "autoencoder_kandinsky6_sr.py": ("diffusers.models.autoencoders",
                                     "981f8dee3d2feb7f12ff95e0de0619849a4cc40caf60cf0bf9f5b02b840f8018"),
    "scheduling_piflow.py": ("diffusers.schedulers",
                             "68d9e49b7fa9818d1f85d1ba7410f1e3f71379608bf265daf611dd3d95d4b15b"),
    "pipeline_kandinsky6_sr.py": (None, "8f06a45e74c75850c7b801346d07de40f516d0eb9324ebd6072e98e9618172a9"),
}
# The tiny geometry: the release's shape rules at small widths. 64 latent channels, 64-wide heads,
# the 16/24/24 rotary and ten PiFlow predictions a channel are fixed by the architecture.
TRANSFORMER = dict(in_visual_dim=64, out_visual_dim=640, time_dim=32, patch_size=(1, 1, 1), model_dim=128,
                   ff_dim=128, num_visual_blocks=2, axes_dims=(16, 24, 24), scale_factor=(1.0, 2.0, 2.0),
                   nabla_threshold=0.8, nabla_window=(11, 7, 7))
VAE = dict(latent_channels=64, encoder_block_out_channels=(8, 8, 8, 8, 16),
           decoder_block_out_channels=(8, 8, 8, 16, 16), layers_per_block=1, temporal_compression_ratio=4,
           temporal_compression_start_level=1, scaling_factor=0.910344004631042)
SCHEDULER = dict(eps=1e-06, final_step_size_scale=0.5, n_grid=10, num_policy_substeps=128,
                 num_train_timesteps=1000, shift=5.0)
FRAMES, SIDE, SEED, NOISE = 5, 128, 7, 0.7


def read_source(src, name):
    text = next(src.rglob(name)).read_bytes()
    assert hashlib.sha256(text).hexdigest() == SOURCES[name][1], name
    return text


def load_module(src, name):
    package = SOURCES[name][0]
    mod = types.ModuleType(f"{package}.{name[:-3]}")
    mod.__package__ = package
    sys.modules[mod.__name__] = mod
    exec(compile(read_source(src, name), name, "exec"), mod.__dict__)
    return mod


def pipeline_functions(src):
    """encode_video and decode_latents, bound to a namespace holding the VAE."""
    tree = ast.parse(read_source(src, "pipeline_kandinsky6_sr.py"))
    keep = {"encode_video", "decode_latents"}
    tree.body = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in keep]
    scope = {"torch": torch}
    exec(compile(tree, "pipeline_kandinsky6_sr.py", "exec"), scope)
    return scope["encode_video"], scope["decode_latents"]


def philox_normal(seed, n):
    """rad_philox_normal(seed, e) for e in [0, n), in f32."""
    m = np.uint64(0xFFFFFFFF)
    g = np.arange((n + 3) // 4, dtype=np.uint64)
    c = [g & m, g >> np.uint64(32), np.zeros_like(g), np.zeros_like(g)]
    k0, k1 = np.uint64(seed & 0xFFFFFFFF), np.uint64(seed >> 32)
    for _ in range(10):
        p0, p1 = np.uint64(0xD2511F53) * c[0], np.uint64(0xCD9E8D57) * c[2]
        c = [(p1 >> np.uint64(32)) ^ c[1] ^ k0, p1 & m, (p0 >> np.uint64(32)) ^ c[3] ^ k1, p0 & m]
        k0, k1 = (k0 + np.uint64(0x9E3779B9)) & m, (k1 + np.uint64(0xBB67AE85)) & m
    words = [((w >> np.uint64(8)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 16777216.0) for w in c]
    out = np.empty((len(g), 4), dtype=np.float32)
    for pair in (0, 1):
        r = np.sqrt(np.float32(-2.0) * np.log(words[2 * pair]))
        t = np.float32(6.28318530717958647692) * words[2 * pair + 1]
        out[:, 2 * pair], out[:, 2 * pair + 1] = r * np.cos(t), r * np.sin(t)
    return out.reshape(-1)[:n]


def clip_bytes():
    """The test clip, [frames, height, width, 3] u8; tests/kandinsky6sr_test.cpp makes the same."""
    t, i, j, c = np.meshgrid(*(np.arange(n) for n in (FRAMES, SIDE, SIDE, 3)), indexing="ij")
    return ((3 * i + 5 * j + 37 * t + 85 * c + (7 * i * j + 13 * t) % 23 * 3) % 256).astype(np.uint8)


def randomise(module, gen):
    """Weights at 1 / sqrt(fan-in), gains near one and small biases: every layer contributes."""
    for name, p in module.named_parameters():
        if p.ndim >= 2:
            fan_in = p[0].numel()
            p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan_in))
        elif name.endswith(("gamma", "norm.weight")):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
        else:
            p.copy_(0.1 * torch.randn(p.shape, generator=gen))


def write_pipeline(out, transformer, vae):
    (out / "transformer").mkdir(parents=True, exist_ok=True)
    (out / "vae").mkdir(exist_ok=True)
    (out / "scheduler").mkdir(exist_ok=True)
    index = {"_class_name": "Kandinsky6SRPipeline", "_diffusers_version": "0.41.0.dev0",
             "scheduler": ["diffusers", "PiflowScheduler"],
             "transformer": ["diffusers", "Kandinsky6SRTransformer3DModel"], "vae": ["diffusers", "Kandinsky6SRVAE"]}
    t = TRANSFORMER
    tconfig = {"attention_params": {"512": {"P": t["nabla_threshold"], "add_sta": True, "method": "topcdf",
                                            "type": "nabla", "wT": t["nabla_window"][0], "wH": t["nabla_window"][1],
                                            "wW": t["nabla_window"][2]}},
               "axes_dims": list(t["axes_dims"]), "ff_dim": t["ff_dim"], "in_visual_dim": t["in_visual_dim"],
               "model_dim": t["model_dim"], "num_visual_blocks": t["num_visual_blocks"],
               "out_visual_dim": t["out_visual_dim"], "patch_size": list(t["patch_size"]),
               "sr_params": {"lq_noise_scale": NOISE, "scale_factor": {"512": list(t["scale_factor"])}},
               "time_dim": t["time_dim"]}
    v = VAE
    vconfig = {"scaling_factor": v["scaling_factor"], "z_channels": v["latent_channels"], "ch": 8,
               "ch_mult": [c / 8 for c in v["encoder_block_out_channels"]], "decoder_ch": 8,
               "decoder_ch_mult": [c / 8 for c in v["decoder_block_out_channels"]],
               "num_res_blocks": v["layers_per_block"], "temporal_compress_times": v["temporal_compression_ratio"],
               "temporal_compress_start_level": v["temporal_compression_start_level"]}
    sconfig = {"_class_name": "PiflowScheduler", "nfe": 2, **SCHEDULER}
    for path, config in ((out / "model_index.json", index), (out / "transformer/config.json", tconfig),
                         (out / "vae/config.json", vconfig), (out / "scheduler/scheduler_config.json", sconfig)):
        path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    for sub, model in (("transformer", transformer), ("vae", vae)):
        state = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
        save_file(state, out / sub / "diffusion_pytorch_model.safetensors")


def as_bf16_pipeline(model, keep=()):
    """The model as from_pretrained(torch_dtype=bfloat16) holds it."""
    model = model.to(torch.bfloat16)
    for name, p in model.named_parameters():
        if any(k in name.split(".") for k in keep):
            p.data = p.data.float()
    return model


def encode(vae, encode_video, pixels, dtype):
    return encode_video(types.SimpleNamespace(vae=vae), pixels.to(dtype)).to(dtype).permute(0, 2, 3, 4, 1)


def denoise(smod, transformer, lq, dtype):
    lq = lq.to(dtype)
    noise = torch.from_numpy(philox_normal(SEED, lq.numel())).reshape(lq.shape).to(dtype)
    latents = math.sqrt(1 - NOISE ** 2) * lq + NOISE * noise
    scheduler = smod.PiflowScheduler(**SCHEDULER)
    scheduler.set_timesteps(2)
    for t in scheduler.timesteps:
        anchor = torch.zeros_like(latents)
        mask = torch.zeros((*latents.shape[:-1], 1), dtype=dtype)
        pred = transformer(hidden_states=torch.cat([latents, anchor, mask], dim=-1), timestep=t.expand(1),
                           return_dict=False)[0]
        latents = scheduler.step(pred, t, latents, return_dict=False)[0]
    return latents


def decode(vae, decode_latents, latents, dtype):
    video = decode_latents(types.SimpleNamespace(vae=vae), latents.to(dtype).permute(0, 4, 1, 2, 3))
    return video.permute(0, 2, 3, 4, 1)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    tmod = load_module(src, "transformer_kandinsky6_sr.py")
    vmod = load_module(src, "autoencoder_kandinsky6_sr.py")
    smod = load_module(src, "scheduling_piflow.py")
    encode_video, decode_latents = pipeline_functions(src)

    # NABLA's block mask made dense, and attention over it in the inputs' accumulation dtype.
    block_mask = tmod.nabla_block_mask
    tmod.nabla_block_mask = lambda *a, **k: block_mask(*a, **k).to_dense().bool()

    def dense_attention(query, key, value, attn_mask=None, **_):
        acc = torch.float64 if query.dtype == torch.float64 else torch.float32
        q, k, v = (x.transpose(1, 2).to(acc) for x in (query, key, value))
        allowed = attn_mask.repeat_interleave(64, -2).repeat_interleave(64, -1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        p = torch.softmax(s.masked_fill(~allowed, float("-inf")), dim=-1)
        return (p @ v).to(query.dtype).transpose(1, 2)
    tmod.dispatch_attention_fn = dense_attention

    gen = torch.Generator().manual_seed(0)
    transformer = tmod.Kandinsky6SRTransformer3DModel(**TRANSFORMER)
    vae = vmod.Kandinsky6SRVAE(**VAE)
    randomise(transformer, gen)
    randomise(vae, gen)
    # Both runs read the stored (bf16) weights.
    for model in (transformer, vae):
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    write_pipeline(out / "kandinsky6sr_tiny", transformer, vae)

    pixels = torch.from_numpy(clip_bytes()).permute(3, 0, 1, 2)[None]
    keep = tmod.Kandinsky6SRTransformer3DModel._keep_in_fp32_modules
    t64, v64 = copy.deepcopy(transformer).double(), copy.deepcopy(vae).double()
    t16, v16 = as_bf16_pipeline(transformer, keep), as_bf16_pipeline(vae)
    bf16 = torch.bfloat16
    lq = (encode(v64, encode_video, pixels.double() / 127.5 - 1, torch.float64),
          encode(v16, encode_video, pixels.float() / 255 * 2 - 1, bf16))
    sample = (denoise(smod, t64, lq[1], torch.float64), denoise(smod, t16, lq[1], bf16))
    video = (decode(v64, decode_latents, sample[1], torch.float64), decode(v16, decode_latents, sample[1], bf16))
    stages = (lq, sample, video)
    with open(out / "kandinsky6sr_golden.bin", "wb") as f:
        for precise, upstream in stages:
            f.write(precise[0].float().contiguous().numpy().tobytes())
            f.write(upstream[0].to(bf16).contiguous().view(torch.int16).numpy().tobytes())
    for name, (precise, upstream) in zip(("lq", "sample", "video"), stages):
        err = (upstream.double() - precise).flatten()
        print(f"{name}: {tuple(precise.shape)}, rms {precise.square().mean().sqrt():.4g}, bf16 run relative "
              f"rms {err.norm() / precise.flatten().norm():.4g}, max {err.abs().max():.4g}")


if __name__ == "__main__":
    main()
