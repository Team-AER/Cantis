"""Generate a deterministic PyTorch reference for the native Core AI decoder verifier."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import torch

from export import Architecture, DecoderBlock, Epilogue, Prelude, TINY, TINY_XL, XL, weight_shapes


def tiny_weights(d, rng, prefixes):
    result = {}
    for prefix, shapes in prefixes:
        for key, shape in shapes.items():
            values = rng.normal(0, 0.08, shape)
            if "Norm.weight" in key or "normOut.weight" in key:
                values += 1
            result[prefix + key] = values.astype(np.float16)
    return result


def verify(weights_path, folder, frames, tokens, use_adapter, xl, repeat_condition=False):
    torch.set_num_threads(4)
    folder.mkdir(parents=True, exist_ok=True)
    d = (XL if xl else Architecture()) if weights_path else (TINY_XL if xl else TINY)
    begin, block, end, adapters = weight_shapes(d)
    rng = np.random.default_rng(3354)
    source = weights_path or (folder / "tiny.safetensors")
    if not weights_path:
        items = [("decoder.", begin), ("decoder.", end)]
        items.extend((f"decoder.layers.{i}.", block) for i in range(d.layers))
        save_file(tiny_weights(d, rng, items), source)
    factors = {}
    if use_adapter:
        for i in range(d.layers):
            for key, shape in adapters.items():
                factors[f"decoder.layers.{i}.{key}"] = rng.normal(0, 0.025, shape).astype(np.float32)
        save_file(factors, folder / "adapter.safetensors", metadata={
            "format":"cantis-turbo-lora-v1", "baseIdentity":"verification-fixture", "rank":str(d.rank), "alpha":str(2*d.rank)})
    z = rng.normal(0, 0.3, (frames,d.latent)).astype(np.float32)
    ctx = rng.normal(0, 0.3, (frames,2*d.latent)).astype(np.float32)
    cond = rng.normal(0, 0.4, (tokens,d.condition)).astype(np.float32)
    if repeat_condition:
        cond = np.broadcast_to(cond[:1], cond.shape).copy()
    patches = np.concatenate((ctx,z), axis=1)
    if frames % 2:
        patches = np.pad(patches, ((0,1),(0,0)))
    patches = torch.from_numpy(patches.reshape(-1,6*d.latent))
    t = 0.75
    phase = np.exp(-np.log(10000.)*np.arange(d.frequency//2)/(d.frequency//2))
    def time(value):
        a = phase*1000*value
        return torch.tensor(np.concatenate((np.cos(a), np.sin(a)))[None], dtype=torch.float32)
    with safe_open(source, framework="pt") as f:
        def read(prefix, keys):
            return {k:f.get_tensor(prefix+k) for k in keys}
        hidden, condition, emb, mod = Prelude()(patches, torch.from_numpy(cond), time(t), time(0), read("decoder.",begin))
        count = len(patches)
        angles = torch.outer(torch.arange(count,dtype=torch.float32), 1000000.**(-torch.arange(d.headDim//2)/(d.headDim//2)))[:,None,:]
        mask = (torch.arange(count)[:,None] - torch.arange(count)).abs() > d.window
        zeros = torch.zeros((count,count))
        for i in range(d.layers):
            prefix = f"decoder.layers.{i}."
            a = {k:torch.from_numpy(factors[prefix+k]) for k in adapters} if use_adapter else {}
            hidden = DecoderBlock(d,use_adapter)(hidden,condition,mod,angles.cos(),angles.sin(),
                mask.float()*-1e9 if i%2==0 else zeros,read(prefix,block),a,torch.tensor([2.]))
        velocity = Epilogue()(hidden,emb,read("decoder.",end))[:frames]
    fixture = dict(latent=z.flatten().tolist(), context=ctx.flatten().tolist(), conditioning=cond.flatten().tolist(),
                   timestep=t, frames=frames, conditionTokens=tokens, expected=velocity.flatten().tolist())
    (folder/"fixture.json").write_text(json.dumps(fixture))
    print(f"{source}: {d.layers} blocks; {frames} frames × {tokens} conditioning positions; LoRA={use_adapter}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--frames",type=int,default=9)
    p.add_argument("--tokens",type=int,default=3)
    p.add_argument("--adapter", action="store_true")
    p.add_argument("--xl",action="store_true")
    p.add_argument("--repeat-condition", action="store_true", help="Repeat one token to verify the full unconditional path.")
    a=p.parse_args()
    verify(a.weights,a.output,a.frames,a.tokens,a.adapter,a.xl,a.repeat_condition)
