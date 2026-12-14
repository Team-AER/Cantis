"""Export weight-free Flash programs. The original safetensors stay on the device."""

import argparse
import json
from pathlib import Path

import coreai_torch
import torch
from kernels import delta, packed
from torch import nn
from torch.nn import functional as F


def header(path):
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size < 10_000_000:
            raise ValueError("Invalid safetensors header")
        return json.loads(f.read(size))


class Export:
    def __init__(self, source):
        self.converter = coreai_torch.TorchConverter()
        self.kernels = {}
        self.functions = {}
        self.header = header(source)

    def weights(self, prefix, include):
        return {
            k[len(prefix) :]: v
            for k, v in sorted(self.header.items())
            if k.startswith(prefix) and include(k[len(prefix) :])
        }

    def add(self, name, model, inputs, weights, outputs, dynamic=None):
        types = {"BF16": torch.bfloat16, "U32": torch.uint32, "F32": torch.float32}
        sample = {k: torch.empty(v["shape"] or [1], dtype=types[v["dtype"]]) for k, v in weights.items()}
        names = [f"w{i}" for i in range(len(sample))]
        args = (*inputs.values(), sample)
        sizes = None
        if dynamic:
            sizes = tuple([dynamic.get(k) for k in inputs] + [dict.fromkeys(sample)])
        graph = torch.export.export(model, args, dynamic_shapes=sizes)
        graph = graph.run_decompositions(coreai_torch.get_decomp_table())
        # Debug stacks capture absolute source paths. Keep developer machine
        # and package locations out of the distributed assets.
        for node in graph.graph.nodes:
            node.meta.pop("stack_trace", None)
        self.converter.add_exported_program(
            graph, entrypoint_name=name, input_names=list(inputs) + names, output_names=outputs.split()
        )
        self.functions[name] = dict(zip(names, sample))

    def save(self, dest, name):
        self.converter.register_custom_kernels(list(self.kernels.values()))
        self.converter.to_coreai().save_asset(dest / (name + ".aimodel"))
        (dest / (name + ".json")).write_text(json.dumps(self.functions, indent=2) + "\n")


def norm(x, scale, offset=0):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (scale.float() + offset)


def bf(x):
    return x.bfloat16().float()


class Block(nn.Module):
    def __init__(self, export, mode, count, weights):
        super().__init__()
        self.loop = mode == "lm"
        self.flow = mode == "flow"
        self.count = count
        self.projections = {}
        if self.loop:
            for name, tensor in weights.items():
                if tensor["dtype"] == "U32":
                    rows, words = tensor["shape"]
                    op = packed(rows, words * 8, count == 1)
                    self.projections[name] = (op, rows, words)
                    export.kernels[op.name] = op

    def project(self, x, w, key):
        key += "."
        weight = w[key + "weight"]
        if not self.loop:
            return bf(F.linear(x, weight.float()))
        op, rows, words = self.projections[key + "weight"]
        args = (weight, w[key + "scales"], w[key + "biases"])
        if self.count == 1:
            return bf(
                op(
                    x,
                    *args,
                    threads_per_grid=(32, rows, 1),
                    threads_per_thread_group=(32, 4, 1),
                    result_shapes=[[1, rows]],
                )
            )
        dense = op(
            *args,
            threads_per_grid=(words, rows, 1),
            threads_per_thread_group=(32, 4, 1),
            result_shapes=[[rows, words * 8]],
        )
        return bf(F.linear(x, dense.float()))

    def normalize(self, x, w, key):
        return bf(norm(x, w[key + ".weight"], 0 if self.loop else 1))

    def finish(self, x, update, q, active, w):
        if "refiner_key" in w:
            heads, width = q.shape[1:]
            k = w["refiner_key"].float().reshape(16, heads, width).transpose(0, 1)
            v = w["refiner_value"].float().reshape(16, heads, width).transpose(0, 1)
            scores = (q.transpose(0, 1) @ k.transpose(1, 2)) * width**-0.5
            correction = (scores.softmax(-1) @ v).transpose(0, 1).reshape(self.count, 2048)
            update = bf(update + bf(correction * w["refiner_scale"]) * active)
        x = bf(x + update)
        h = self.normalize(x, w, "post_attention_layernorm")
        y = bf(F.silu(self.project(h, w, "mlp.gate_proj")))
        y = bf(y * self.project(h, w, "mlp.up_proj"))
        return bf(x + self.project(y, w, "mlp.down_proj"))


class Recurrent(Block):
    def __init__(self, export, mode, count, weights):
        super().__init__(export, mode, count, weights)
        self.scan = delta(count)
        export.kernels[self.scan.name] = self.scan

    def forward(self, x, prev, state, tail, active, w):
        h = self.normalize(x, w, "input_layernorm")
        p = "linear_attn."
        full = torch.cat([prev, self.project(h, w, p + "in_proj_qkv")])
        kernel = w[p + "conv1d.weight"].reshape(6144, 4).float()
        conv = sum(full[j : j + self.count] * kernel[:, j] for j in range(4))
        raw, key, v = bf(F.silu(bf(conv))).reshape(self.count, 3, 16, 128).unbind(1)
        q = raw * (raw.square().sum(-1, True) + 1e-6).rsqrt() * (128**-0.5)
        k = key * (key.square().sum(-1, True) + 1e-6).rsqrt()
        a = self.project(h, w, p + "in_proj_a")
        dt = F.softplus(a + w[p + "dt_bias"].float())
        decay = torch.exp(-torch.exp(w[p + "A_log"].float()) * dt)
        beta = self.project(h, w, p + "in_proj_b").sigmoid()
        # Padded positions are identities on the recurrent state.
        decay = decay * tail + (1 - tail)
        beta = beta * tail
        y, new_state = self.scan(
            q,
            k,
            v,
            decay,
            beta,
            state,
            threads_per_grid=(32, 2048, 1),
            threads_per_thread_group=(32, 4, 1),
            result_shapes=[[self.count, 16, 128], [16, 128, 128]],
        )
        z = self.project(h, w, p + "in_proj_z").reshape(self.count, 16, 128)
        gated = bf(norm(bf(y), w[p + "norm.weight"]) * F.silu(z))
        update = self.project(gated.reshape(self.count, 2048), w, p + "out_proj")
        return self.finish(x, update, raw, active, w), full, new_state


class QKV(Block):
    def forward(self, x, cosine, sine, w):
        def rotate(a, key):
            h = self.normalize(a, w, "self_attn." + key)
            first, second, rest = h.split((32, 32, 192), -1)
            return bf(torch.cat([first * cosine - second * sine, second * cosine + first * sine, rest], -1))

        h = self.normalize(x, w, "input_layernorm")
        pair = self.project(h, w, "self_attn.q_proj").reshape(self.count, 8, 512)
        q, gate = pair.split(256, -1)
        k = self.project(h, w, "self_attn.k_proj").reshape(self.count, 2, 256)
        v = self.project(h, w, "self_attn.v_proj").reshape(self.count, 2, 256)
        return rotate(q, "q_norm"), rotate(k, "k_norm"), v, gate


class Attention(Block):
    def forward(self, x, q, k, v, gate, mask, active, w):
        query = q.transpose(0, 1).reshape(2, 4 * self.count, 256)
        scores = (query @ k.permute(1, 2, 0)).reshape(8, self.count, -1) / 16
        att = (scores + mask).softmax(-1).reshape(2, 4 * self.count, -1)
        result = (att @ v.transpose(0, 1)).reshape(8, self.count, 256).transpose(0, 1)
        y = bf(bf(result) * gate.sigmoid()).reshape(self.count, 2048)
        update = self.project(y, w, "self_attn.o_proj")
        return self.finish(x, update, q, active, w)


def tower(export, mode, count):
    h = 1024 if mode == "text" else 2048
    prefix = {
        "text": "prompt_encoder.transformer.",
        "flow": "model.transformer.",
        "lm": "language_model.model.",
    }[mode] + "layers."
    tag = mode + str(count)

    def zeros(*shape):
        return torch.zeros(shape)

    x = zeros(count, h)
    active = zeros(count, 1)
    angles = zeros(count, 1, 32)
    for index in [0, 18] if mode == "flow" else [0]:
        w = export.weights(prefix + str(index) + ".", lambda k: True)
        graph = Recurrent(export, mode, count, w)
        export.add(
            tag + ("Ref" if index else "") + "R",
            graph,
            {
                "x": x,
                "prev": zeros(3, 6144),
                "state": zeros(16, 128, 128),
                "tail": zeros(count, 1),
                "active": active,
            },
            w,
            "next history memory",
        )

    def qkv(name):
        return name.startswith(("self_attn.q", "self_attn.k", "self_attn.v", "input_layernorm"))

    w = export.weights(prefix + "3.", qkv)
    export.add(
        tag + "Q",
        QKV(export, mode, count, w),
        {"x": x, "cosine": angles, "sine": angles.clone()},
        w,
        "query key value gate",
    )
    length = torch.export.Dim.AUTO
    for index in [3, 19] if mode == "flow" else [3]:
        w = export.weights(prefix + str(index) + ".", lambda k: not qkv(k))
        export.add(
            tag + ("Ref" if index == 19 else "") + "A",
            Attention(export, mode, count, w),
            {
                "x": x,
                "q": zeros(count, 8, 256),
                "k": zeros(17, 2, 256),
                "v": zeros(17, 2, 256),
                "gate": zeros(count, 8, 256),
                "mask": zeros(count, 17),
                "active": active,
            },
            w,
            "next",
            {"k": {0: length}, "v": {0: length}, "mask": {1: length}},
        )


class Readout(nn.Module):
    def __init__(self, exp, rows):
        super().__init__()
        self.rows = rows
        self.op = packed(rows, 2048, True)
        exp.kernels[self.op.name] = self.op

    def forward(self, x, w):
        h = bf(norm(x, w["norm.weight"]))
        scores = self.op(
            h,
            w["embed_tokens.weight"],
            w["embed_tokens.scales"],
            w["embed_tokens.biases"],
            threads_per_grid=(32, self.rows, 1),
            threads_per_thread_group=(32, 1, 1),
            result_shapes=[[1, self.rows]],
        )
        return bf(scores)


class Loop(nn.Module):
    def forward(self, h, write, w):
        dt = F.softplus(w["dt_bias"].float())
        decay = bf(torch.exp(-dt * torch.exp(w["log_a"].float())))
        retained = bf(h * decay)
        dot = (retained * write).sum(-1, True)
        power = write.square().sum(-1, True) + 1e-6
        return bf(bf(retained - dot / power * write) + write)


class Write(nn.Module):
    def forward(self, h, w):
        return bf(bf(F.linear(h, w["projection.weight"].float())) * bf(F.softplus(w["dt_bias"].float())))


def linear(x, w, key):
    return bf(bf(F.linear(x, w[key + ".weight"].float())) + w[key + ".bias"].float())


class TextOutput(nn.Module):
    def __init__(self, name, proj):
        super().__init__()
        self.name = name
        self.proj = proj

    def forward(self, h, w):
        x = bf(norm(h, w[self.name + ".norm.weight"], 1))
        return linear(x, w, "model." + self.proj)


class FlowInput(nn.Module):
    def forward(self, state, source, mask, time, codes, embedding, w):
        x = torch.cat([linear(bf(state), w, "target_proj"), linear(bf(source), w, "src_proj"), mask, time], 1)
        music = bf(F.linear(codes, w["embeddings.ace_music_token_proj.weight"].float()))
        audio = bf(bf(F.linear(x, w["proj_in.weight"].float().squeeze(-1))) + w["proj_in.bias"].float())
        first = linear(bf(embedding), w, "t_embed.mlp.0")
        t = linear(bf(F.silu(first)), w, "t_embed.mlp.2")
        return bf(audio + music), t


class FlowOutput(nn.Module):
    def forward(self, h, w):
        x = bf(norm(h, w["final_norm.weight"], 1))
        expanded = bf(bf(x @ w["proj_out.weight"].float().squeeze(-1)) + w["proj_out.bias"].float())
        return linear(expanded, w, "flow_head")


class Decoder(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.shared = shared

    def forward(self, latent, w):
        def snake(x, name):
            alpha = w[name + ".alpha"].half()
            inverse = w[name + ".inverse_beta"].half()
            if x.ndim == 3:
                return x + inverse * torch.sin(x * alpha).square()
            y = x.float()
            wave = torch.sin(y * alpha.reshape(-1, 1))
            return (y + inverse.reshape(-1, 1) * wave.square()).half()

        def dense(x, name):
            return F.linear(x, w[name + ".weight"].half()) + w[name + ".bias"].half()

        def conv(x, name, pad):
            weight = w[name + ".weight"].half().permute(0, 3, 1, 2)
            y = F.conv2d(x.permute(0, 3, 1, 2), weight, padding=pad)
            return y.permute(0, 2, 3, 1) + w[name + ".bias"].half()

        def block(x, p, t, f):
            skip = dense(x, p + ".projection") + w[p + ".transposed_conv.bias"].half()
            y = conv(snake(x, p + ".act"), p + ".conv1", 1)
            z = snake(y, p + ".act").permute(0, 3, 1, 2)
            kernel = w[p + ".transposed_conv.weight"].half().permute(3, 0, 1, 2)
            pad = ((kernel.shape[2] - t) // 2, (kernel.shape[3] - f) // 2)
            result = F.conv_transpose2d(z, kernel, stride=(t, f), padding=pad).permute(0, 2, 3, 1)
            b, l, s, c = skip.shape
            return (result.reshape(b, l, t, s, f, c) + skip.reshape(b, l, 1, s, 1, c)).reshape(result.shape)

        if self.shared:
            x = latent.half().unsqueeze(0)
            p = "bottleneck_block."
            y = dense(snake(x, p + "act"), p + "conv1")
            shared = dense(snake(y, p + "act2"), p + "conv2") + dense(x, p + "shortcut")
            shared = block(shared.reshape(1, x.shape[1], 1024, 8).transpose(2, 3), "pre_split_block", 1, 1)
            left, right = shared.chunk(2, dim=-1)
            return left.float(), right.float()
        streams = latent.half()
        for i, (t, f) in enumerate([(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]):
            streams = block(streams, f"decoder_stream.{i}", t, f)
        return conv(streams, "output_conv", 3).float()


def build(root, dest, mode):
    file = {"lm": "lm-mlx-4bit/model", "loop": "lm-mlx-4bit/loop/weights", "decoder": "decoder/weights"}
    exp = Export(root / (file.get(mode, "dit/weights") + ".safetensors"))
    if mode in ("text", "flow", "lm"):
        tower(exp, mode, 128)
    length = {0: torch.export.Dim.AUTO}
    if mode == "lm":
        tower(exp, mode, 1)
        for name, rows in (("plan", 248077), ("music", 32768)):
            w = exp.weights("language_model.model.", lambda k: k.startswith(("embed_tokens.", "norm.")))
            for k in w:
                if k.startswith("embed_tokens."):
                    w[k] = {**w[k], "shape": [rows, w[k]["shape"][1]]}
            exp.add(name, Readout(exp, rows), {"x": torch.zeros(1, 2048)}, w, "scores")
    if mode == "loop":
        x = torch.zeros(8, 2048)
        exp.add("write", Write(), {"h": x}, exp.weights("", lambda k: k != "log_a"), "anchor", {"h": length})
        exp.add(
            "inject",
            Loop(),
            {"h": x, "write": x.clone()},
            exp.weights("", lambda k: k != "projection.weight"),
            "next",
            {"h": length, "write": length},
        )
    if mode == "text":
        for key, proj in (("prompt_encoder", "prompt_proj"), ("lyrics_encoder", "lyric_proj")):
            w = exp.weights(
                "", lambda k, key=key, proj=proj: k.startswith((key + ".norm.", "model." + proj + "."))
            )
            exp.add(key, TextOutput(key, proj), {"h": torch.zeros(8, 1024)}, w, "text", {"h": length})
    if mode == "flow":
        w = exp.weights(
            "model.",
            lambda k: k.startswith(
                ("t_embed.", "proj_in.", "embeddings.ace_music_token_proj.", "src_proj.", "target_proj.")
            ),
        )
        inputs = {
            "state": torch.zeros(8, 128),
            "source": torch.zeros(8, 128),
            "mask": torch.zeros(8, 2048),
            "time": torch.zeros(8, 2048),
            "codes": torch.zeros(8, 512),
            "embedding": torch.zeros(1, 256),
        }
        exp.add(
            "prepare", FlowInput(), inputs, w, "audio timestep", {k: length for k in inputs if k != "embedding"}
        )
        w = exp.weights("model.", lambda k: k.startswith(("proj_out.", "final_norm.", "flow_head.")))
        exp.add("velocity", FlowOutput(), {"h": torch.zeros(8, 2048)}, w, "result", {"h": length})
    if mode == "decoder":
        front = exp.weights("", lambda k: k.startswith(("bottleneck_block.", "pre_split_block.")))
        stream = exp.weights("", lambda k: k.startswith(("decoder_stream.", "output_conv.")))
        exp.add(
            "channels", Decoder(True), {"latent": torch.zeros(8, 128)}, front, "left right", {"latent": length}
        )
        exp.add(
            "spectrum",
            Decoder(False),
            {"latent": torch.zeros(1, 8, 8, 1024)},
            stream,
            "bins",
            {"latent": {1: torch.export.Dim.AUTO}},
        )
    exp.save(dest, mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("stages", nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for mode in args.stages or ["loop", "decoder", "text", "flow", "lm"]:
        build(args.weights, args.output, mode)


if __name__ == "__main__":
    main()
