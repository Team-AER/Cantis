"""Export ACE-Step's decoder as reusable, variable-length Core AI graphs.

Base weights and optional LoRA parameters are supplied by the host from the
converted Cantis safetensors archive. No model weights are embedded in the asset.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile

import coreai_torch
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Architecture:
    width: int = 2048
    heads: int = 16
    kvHeads: int = 8
    headDim: int = 128
    intermediate: int = 6144
    layers: int = 24
    latent: int = 64
    condition: int = 2048
    frequency: int = 256
    window: int = 128
    rank: int = 8


TINY = Architecture(32, 4, 2, 8, 64, 2, 4, 32, 16, 2, 2)
XL = Architecture(width=2560, heads=32, intermediate=9728, layers=32)
TINY_XL = Architecture(24, 4, 2, 8, 64, 2, 4, 32, 16, 2, 2)
PROJECTIONS = ("qProj", "kProj", "vProj", "oProj")


def weight_shapes(d):
    h, kv, f = d.width, d.kvHeads * d.headDim, d.intermediate
    q = d.heads * d.headDim
    begin = {"projIn.weight": (h, 2, 3 * d.latent), "projIn.bias": (h,),
             "conditionEmbedder.weight": (h, d.condition), "conditionEmbedder.bias": (h,)}
    for name in ("timeEmbed", "timeEmbedR"):
        for layer, shape in [("linear1", (h, d.frequency)), ("linear2", (h, h)), ("timeProj", (6 * h, h))]:
            begin[f"{name}.{layer}.weight"] = shape
            begin[f"{name}.{layer}.bias"] = shape[:1]
    block = {"scaleShiftTable": (1, 6, h), "selfAttnNorm.weight": (h,), "crossAttnNorm.weight": (h,),
             "mlpNorm.weight": (h,), "mlp.gateProj.weight": (f, h), "mlp.upProj.weight": (f, h),
             "mlp.downProj.weight": (h, f)}
    adapters = {}
    for kind in ("selfAttn", "crossAttn"):
        for name, (outputs, inputs) in zip(PROJECTIONS, ((q,h), (kv,h), (kv,h), (h,q))):
            block[f"{kind}.{name}.weight"] = (outputs, inputs)
            adapters[f"{kind}.{name}.loraA"] = (d.rank, inputs)
            adapters[f"{kind}.{name}.loraB"] = (outputs, d.rank)
        for norm in ("qNorm", "kNorm"):
            block[f"{kind}.{norm}.weight"] = (d.headDim,)
    end = {"scaleShiftTable": (1, 2, h), "normOut.weight": (h,),
           "projOut.weight": (d.latent, 2, h), "projOut.bias": (d.latent,)}
    return begin, block, end, adapters


def norm(x, weight):
    n = x.shape[-1]
    inverse = (x.square().sum(-1, keepdim=True) + n * 1e-6).rsqrt() * n ** 0.5
    return x * inverse * weight.float()


class Prelude(nn.Module):
    def forward(self, patches, conditioning, time, residualTime, w):
        def linear(x, prefix):
            return F.linear(x, w[prefix+".weight"].float(), w[prefix+".bias"].float())

        def embed(x, prefix):
            e = linear(F.silu(linear(x, prefix+".linear1")), prefix+".linear2")
            return e, linear(F.silu(e), prefix+".timeProj")

        hidden = F.linear(patches, w["projIn.weight"].flatten(1).float(), w["projIn.bias"].float())
        e, m = embed(time, "timeEmbed")
        er, mr = embed(residualTime, "timeEmbedR")
        return hidden, linear(conditioning, "conditionEmbedder"), e + er, (m + mr).reshape(6, -1)


class DecoderBlock(nn.Module):
    def __init__(self, d, adapted, row_tiles=None):
        super().__init__()
        self.d = d
        self.adapted = adapted
        self.row_tiles = row_tiles

    def linear_rows(self, x, weight, is_patch_sequence=True):
        if self.row_tiles is None or not is_patch_sequence:
            return F.linear(x, weight.float())
        return torch.cat([F.linear(x[lo:hi], weight.float()) for lo, hi in self.row_tiles], dim=0)

    def dense(self, x, key, weights, adapter, gain, is_patch_sequence=True):
        result = self.linear_rows(x, weights[key+".weight"], is_patch_sequence)
        if self.adapted:
            update = F.linear(F.linear(x, adapter[key+".loraA"]), adapter[key+".loraB"])
            result = result + gain * update
        return result

    def attention(self, q, k, v, key, weights, *, rotary=None, mask=None):
        d = self.d
        q = norm(q.reshape(-1, d.heads, d.headDim), weights[key+".qNorm.weight"])
        k = norm(k.reshape(-1, d.kvHeads, d.headDim), weights[key+".kNorm.weight"])
        v = v.reshape(-1, d.kvHeads, d.headDim)
        if rotary is not None:
            cosine, sine = rotary
            def rotate(x):
                left, right = x.chunk(2, dim=-1)
                return torch.cat((left*cosine - right*sine, left*sine + right*cosine), dim=-1)
            q, k = rotate(q), rotate(k)

        def heads(x):
            x = x.unsqueeze(2).expand(-1, -1, d.heads // d.kvHeads, -1)
            return x.reshape(-1, d.heads, d.headDim).transpose(0, 1)

        q = q.transpose(0, 1)
        kt, values = heads(k).transpose(1, 2), heads(v)
        def attend(rows, row_mask):
            scores = (rows @ kt) * d.headDim**-0.5
            if row_mask is not None:
                scores = scores + row_mask
            return (scores.softmax(dim=-1) @ values).transpose(0, 1).reshape(-1, d.heads*d.headDim)
        if self.row_tiles is None:
            return attend(q, mask)
        return torch.cat([attend(q[:, lo:hi], mask[lo:hi] if mask is not None else None) for lo, hi in self.row_tiles], dim=0)

    def cross_attention(self, x, condition, weights, adapter, gain, single_null=False):
        d = self.d
        if single_null:
            # Repeating a single value token produces the same context for every query.
            value = F.linear(condition, weights["crossAttn.vProj.weight"].float())
            value = value.reshape(1, d.kvHeads, 1, d.headDim).expand(-1, -1, d.heads // d.kvHeads, -1)
            return x + F.linear(value.reshape(1, -1), weights["crossAttn.oProj.weight"].float())
        q = self.dense(norm(x, weights["crossAttnNorm.weight"]), "crossAttn.qProj", weights, adapter, gain)
        k = self.dense(condition, "crossAttn.kProj", weights, adapter, gain, False)
        v = self.dense(condition, "crossAttn.vProj", weights, adapter, gain, False)
        attended = self.attention(q, k, v, "crossAttn", weights)
        return x + self.dense(attended, "crossAttn.oProj", weights, adapter, gain)

    def forward(self, x, condition, modulation, cosine, sine, selfMask, weights, adapter, gain, single_null=False):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (weights["scaleShiftTable"].float()[0] + modulation).unbind(0)
        v = norm(x, weights["selfAttnNorm.weight"]) * (1+scale) + shift
        q, k, value = [self.dense(v, "selfAttn."+name, weights, adapter, gain) for name in ("qProj", "kProj", "vProj")]
        attended = self.attention(q, k, value, "selfAttn", weights, rotary=(cosine, sine), mask=selfMask)
        x = x + gate * self.dense(attended, "selfAttn.oProj", weights, adapter, gain)
        x = self.cross_attention(x, condition, weights, adapter, gain, single_null=single_null)
        v = norm(x, weights["mlpNorm.weight"]) * (1+ff_scale) + ff_shift
        mlp = F.silu(self.linear_rows(v, weights["mlp.gateProj.weight"])) * self.linear_rows(v, weights["mlp.upProj.weight"])
        return x + ff_gate * self.linear_rows(mlp, weights["mlp.downProj.weight"])


class GuidedPrelude(Prelude):
    def forward(self, patches, conditioning, null, time, residualTime, w):
        hidden, condition, embedding, modulation = super().forward(patches, conditioning, time, residualTime, w)
        null = F.linear(null, w["conditionEmbedder.weight"].float(), w["conditionEmbedder.bias"].float())
        return hidden, condition, embedding, modulation, null


class GuidedBlock(DecoderBlock):
    def forward(self, hidden, otherHidden, condition, null, modulation, cosine, sine, selfMask, weights, gain):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (weights["scaleShiftTable"].float()[0] + modulation).unbind(0)
        conditional_input = norm(hidden, weights["selfAttnNorm.weight"]) * (1+scale) + shift
        null_input = norm(otherHidden, weights["selfAttnNorm.weight"]) * (1+scale) + shift

        # Both guidance branches use the same matrix. Stack each pair of row
        # tiles for one projection, then split before either branch attends.
        def project_pair(a, b, key):
            left, right = [], []
            for lo, hi in self.row_tiles:
                projected = F.linear(torch.cat((a[lo:hi], b[lo:hi]), dim=0), weights[key].float())
                left.append(projected[:hi-lo])
                right.append(projected[hi-lo:])
            return torch.cat(left, dim=0), torch.cat(right, dim=0)

        qs, ks, vs = [project_pair(conditional_input, null_input, "selfAttn."+name+".weight")
                      for name in ("qProj", "kProj", "vProj")]
        attended = [self.attention(q, k, v, "selfAttn", weights, rotary=(cosine, sine), mask=selfMask)
                    for q, k, v in zip(qs, ks, vs)]
        conditional_update, null_update = project_pair(*attended, "selfAttn.oProj.weight")
        hidden = self.cross_attention(hidden + gate * conditional_update, condition, weights, {}, gain)
        otherHidden = self.cross_attention(otherHidden + gate * null_update, null, weights, {}, gain, single_null=True)
        conditional_input = norm(hidden, weights["mlpNorm.weight"]) * (1+ff_scale) + ff_shift
        null_input = norm(otherHidden, weights["mlpNorm.weight"]) * (1+ff_scale) + ff_shift
        left, right = [], []
        for lo, hi in self.row_tiles:
            both = torch.cat((conditional_input[lo:hi], null_input[lo:hi]), dim=0)
            mlp = F.silu(F.linear(both, weights["mlp.gateProj.weight"].float())) * F.linear(both, weights["mlp.upProj.weight"].float())
            projected = F.linear(mlp, weights["mlp.downProj.weight"].float())
            left.append(projected[:hi-lo])
            right.append(projected[hi-lo:])
        return hidden + ff_gate * torch.cat(left, dim=0), otherHidden + ff_gate * torch.cat(right, dim=0)


class Epilogue(nn.Module):
    def forward(self, hidden, embedding, w):
        shift, scale = (w["scaleShiftTable"].float()[0] + embedding).unbind(0)
        hidden = norm(hidden, w["normOut.weight"]) * (1+scale) + shift
        weight = w["projOut.weight"].float()
        patches = F.linear(hidden, weight.transpose(0, 1).flatten(0, 1))
        return patches.reshape(-1, weight.shape[0]) + w["projOut.bias"].float()


def export(output, d, mobile_seconds=None):
    if output.exists():
        raise FileExistsError(output)
    begin, block, end, adapter = weight_shapes(d)
    converter = coreai_torch.TorchConverter()
    sym_t = torch.export.Dim("patches", min=1, max=7500)
    sym_s = torch.export.Dim("tokens", min=1, max=2305)
    t, s, h = 7, 5, d.width
    row_tiles = None
    if mobile_seconds is not None:
        t, tile = {15: (188, 94), 30: (375, 125)}[mobile_seconds]
        row_tiles = [(start, start + tile) for start in range(0, t, tile)]
        sym_t = torch.export.Dim.STATIC
    def zeros(shape, dtype=torch.float32):
        return torch.zeros(shape, dtype=dtype)
    def sample(shapes, dtype=torch.float16):
        return {k: zeros(v, dtype) for k,v in shapes.items()}
    def fixed(shapes):
        return dict.fromkeys(shapes)
    entries = {}
    def add(name, graph, args, sizes, names, outputs):
        captured = torch.export.export(graph.eval(), args, dynamic_shapes=sizes)
        lowered = captured.run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(lowered, entrypoint_name=name, input_names=names, output_names=outputs)
        entries[name] = names
    def names(shapes):
        return [s.replace(".", "_") for s in shapes]
    add("prepare", Prelude(), (zeros((t,6*d.latent)), zeros((s,d.condition)), zeros((1,d.frequency)),
        zeros((1,d.frequency)), sample(begin)), ({0:sym_t}, {0:sym_s}, None, None, fixed(begin)),
        ["patches","conditioning","time","residualTime"]+names(begin), ["hidden","condition","embedding","modulation"])
    for name, adapted in [("block",False),("adapted",True)]:
        extra = adapter if adapted else {}
        args = (zeros((t,h)), zeros((s,h)), zeros((6,h)), zeros((t,1,d.headDim//2)), zeros((t,1,d.headDim//2)),
                zeros((t,t)), sample(block), sample(extra,torch.float32), zeros((1,)))
        sizes = ({0:sym_t}, {0:sym_s}, None, {0:sym_t}, {0:sym_t}, {0:sym_t,1:sym_t}, fixed(block), fixed(extra), None)
        add(name, DecoderBlock(d,adapted,row_tiles), args, sizes,
            ["hidden","condition","modulation","cosine","sine","selfMask"]+names(block)+names(extra)+["gain"], ["next"])
    if mobile_seconds is not None:
        add("guidedPrepare", GuidedPrelude(), (zeros((t,6*d.latent)), zeros((s,d.condition)), zeros((1,d.condition)),
            zeros((1,d.frequency)), zeros((1,d.frequency)), sample(begin)),
            ({0:sym_t}, {0:sym_s}, None, None, None, fixed(begin)),
            ["patches","conditioning","null","time","residualTime"]+names(begin),
            ["hidden","condition","embedding","modulation","nullCondition"])
        add("guidedBlock", GuidedBlock(d,False,row_tiles), (zeros((t,h)), zeros((t,h)), zeros((s,h)), zeros((1,h)),
            zeros((6,h)), zeros((t,1,d.headDim//2)), zeros((t,1,d.headDim//2)), zeros((t,t)), sample(block), zeros((1,))),
            ({0:sym_t}, {0:sym_t}, {0:sym_s}, None, None, {0:sym_t}, {0:sym_t}, {0:sym_t,1:sym_t}, fixed(block), None),
            ["hidden","otherHidden","condition","nullCondition","modulation","cosine","sine","selfMask"]+names(block)+["gain"],
            ["next","nextNull"])
    add("finish", Epilogue(), (zeros((t,h)), zeros((1,h)), sample(end)), ({0:sym_t},None,fixed(end)),
        ["hidden","embedding"]+names(end), ["velocity"])
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        package = Path(tmp) / "CoreAIDecoder"
        package.mkdir()
        converter.to_coreai().save_asset(package / "Decoder.aimodel")
        manifest = {"formatVersion":1, "architecture":asdict(d), "begin":begin, "block":block, "end":end, "adapter":adapter}
        (package / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        package.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--xl", action="store_true", help="use the XL decoder projection geometry")
    parser.add_argument("--mobile-seconds", type=int, choices=(15, 30), help="export the fixed SFT graph for iPhone and iPad")
    args = parser.parse_args()
    if args.mobile_seconds and (args.xl or args.tiny):
        parser.error("The fixed mobile presets use the full 2B architecture.")
    d = (TINY_XL if args.xl else TINY) if args.tiny else (XL if args.xl else Architecture())
    export(args.output, d, args.mobile_seconds)
