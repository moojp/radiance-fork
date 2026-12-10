#!/usr/bin/env python3
"""Stage a single-file FLUX.2 [klein] transformer in Black Forest Labs' layout (as ComfyUI loads
it, and as most finetunes ship) as a diffusers directory that rad-convert reads.

    convert_bfl_flux2_klein.py FINETUNE.safetensors BASE_DIR OUT_DIR [--distilled | --base]

BASE_DIR is a diffusers snapshot of the matching klein release (its model_index.json,
text_encoder/, tokenizer/, vae/, scheduler/ and transformer/config.json; the base's transformer
weights are not read). OUT_DIR gets the finetune's transformer under diffusers' names, and links
to the rest of BASE_DIR. --distilled (4 steps, no guidance) or --base (50 steps, guidance 4) says
which kind the finetune is; without either BASE_DIR's own is kept.

Standard library only: tensors are copied as bytes, none is decoded. Two things change besides
names: a double block's fused qkv is cut into q, k and v, and the output layer's modulation moves
from (shift, scale) to diffusers' (scale, shift).
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys

PLAIN = {
    "img_in": "x_embedder",
    "txt_in": "context_embedder",
    "time_in.in_layer": "time_guidance_embed.timestep_embedder.linear_1",
    "time_in.out_layer": "time_guidance_embed.timestep_embedder.linear_2",
    "double_stream_modulation_img.lin": "double_stream_modulation_img.linear",
    "double_stream_modulation_txt.lin": "double_stream_modulation_txt.linear",
    "single_stream_modulation.lin": "single_stream_modulation.linear",
    "final_layer.linear": "proj_out",
}
DOUBLE = {
    "img_attn.proj.weight": "attn.to_out.0.weight",
    "txt_attn.proj.weight": "attn.to_add_out.weight",
    "img_attn.norm.query_norm.scale": "attn.norm_q.weight",
    "img_attn.norm.key_norm.scale": "attn.norm_k.weight",
    "txt_attn.norm.query_norm.scale": "attn.norm_added_q.weight",
    "txt_attn.norm.key_norm.scale": "attn.norm_added_k.weight",
    "img_mlp.0.weight": "ff.linear_in.weight",
    "img_mlp.2.weight": "ff.linear_out.weight",
    "txt_mlp.0.weight": "ff_context.linear_in.weight",
    "txt_mlp.2.weight": "ff_context.linear_out.weight",
}
QKV = {
    "img_attn.qkv.weight": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "txt_attn.qkv.weight": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
}
SINGLE = {
    "linear1.weight": "attn.to_qkv_mlp_proj.weight",
    "linear2.weight": "attn.to_out.weight",
    "norm.query_norm.scale": "attn.norm_q.weight",
    "norm.key_norm.scale": "attn.norm_k.weight",
}
# ComfyUI's wrappers around the same names.
PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def plan(header):
    """[(diffusers name, dtype, shape, [(offset, length) in the source's data])]"""
    out = []
    for key, t in header.items():
        name = key
        for p in PREFIXES:
            if name.startswith(p):
                name = name[len(p):]
                break
        dtype, shape = t["dtype"], t["shape"]
        begin, end = t["data_offsets"]
        whole = [(begin, end - begin)]
        if name.endswith(".weight") and name[:-7] in PLAIN:
            out.append((PLAIN[name[:-7]] + ".weight", dtype, shape, whole))
            continue
        if name == "final_layer.adaLN_modulation.1.weight":
            if shape[0] % 2:
                sys.exit(f"{key}: {shape[0]} rows do not halve")
            half = (end - begin) // 2
            out.append(("norm_out.linear.weight", dtype, shape,
                        [(begin + half, half), (begin, half)]))
            continue
        m = re.fullmatch(r"double_blocks\.(\d+)\.(.+)", name)
        if m:
            pre, leaf = f"transformer_blocks.{m[1]}.", m[2]
            if leaf in DOUBLE:
                out.append((pre + DOUBLE[leaf], dtype, shape, whole))
                continue
            if leaf in QKV:
                if shape[0] % 3:
                    sys.exit(f"{key}: {shape[0]} rows do not split in three")
                third = (end - begin) // 3
                for i, to in enumerate(QKV[leaf]):
                    out.append((pre + to + ".weight", dtype, [shape[0] // 3] + shape[1:],
                                [(begin + i * third, third)]))
                continue
        m = re.fullmatch(r"single_blocks\.(\d+)\.(.+)", name)
        if m and m[2] in SINGLE:
            out.append((f"single_transformer_blocks.{m[1]}." + SINGLE[m[2]], dtype, shape, whole))
            continue
        sys.exit(f"{key}: not a tensor of a FLUX.2 [klein] transformer (a quantised or "
                 f"differently packaged file? convert from the bf16 one)")
    return sorted(out)


def check_geometry(tensors, config):
    """The finetune must be the same size as BASE_DIR's model."""
    shapes = {name: shape for name, _, shape, _ in tensors}
    d = config["num_attention_heads"] * config["attention_head_dim"]
    count = lambda p: len({n.split(".")[1] for n in shapes if n.startswith(p)})
    got = (count("transformer_blocks."), count("single_transformer_blocks."),
           shapes.get("x_embedder.weight", [0])[0],
           shapes.get("context_embedder.weight", [0, 0])[1])
    want = (config["num_layers"], config["num_single_layers"], d, config["joint_attention_dim"])
    if got != want:
        sys.exit("the file is (double blocks, single blocks, width, text width) = "
                 f"{got} and BASE_DIR's model is {want}")


def write(src, data_start, tensors, path):
    header, at = {}, 0
    for name, dtype, shape, spans in tensors:
        n = sum(length for _, length in spans)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
        at += n
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(src, "rb") as f, open(path + ".tmp", "wb") as o:
        o.write(struct.pack("<Q", len(blob)) + blob)
        for _, _, _, spans in tensors:
            for offset, length in spans:
                f.seek(data_start + offset)
                while length:
                    chunk = f.read(min(length, 16 << 20))
                    if not chunk:
                        sys.exit(f"{src}: truncated")
                    o.write(chunk)
                    length -= len(chunk)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("base_dir")
    ap.add_argument("out_dir")
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--distilled", dest="distilled", action="store_true", default=None)
    kind.add_argument("--base", dest="distilled", action="store_false")
    a = ap.parse_args()

    header, data_start = read_header(a.checkpoint)
    tensors = plan(header)
    with open(os.path.join(a.base_dir, "transformer", "config.json")) as f:
        config = json.load(f)
    check_geometry(tensors, config)

    os.makedirs(os.path.join(a.out_dir, "transformer"), exist_ok=True)
    shutil.copyfile(os.path.join(a.base_dir, "transformer", "config.json"),
                    os.path.join(a.out_dir, "transformer", "config.json"))
    with open(os.path.join(a.base_dir, "model_index.json")) as f:
        index = json.load(f)
    if a.distilled is not None:
        index["is_distilled"] = a.distilled
    with open(os.path.join(a.out_dir, "model_index.json"), "w") as f:
        json.dump(index, f, indent=2)
    for part in ("text_encoder", "tokenizer", "vae", "scheduler"):
        src = os.path.join(a.base_dir, part)
        dst = os.path.join(a.out_dir, part)
        if not os.path.isdir(src):
            sys.exit(f"{src}: missing")
        if not os.path.lexists(dst):
            # Relative, so the pair can be mounted into a container together.
            os.symlink(os.path.relpath(src, a.out_dir), dst)
    out = os.path.join(a.out_dir, "transformer", "diffusion_pytorch_model.safetensors")
    write(a.checkpoint, data_start, tensors, out)
    print(f"{len(header)} tensors in, {len(tensors)} out: {out}")


if __name__ == "__main__":
    main()
