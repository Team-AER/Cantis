"""Custom Core AI Metal kernels for the recurrent scan and packed 4-bit weights."""

from functools import cache

import coreai_torch as core
import torch
from torch import Tensor


def kernel(name, inputs, results, source, reference):
    return core.TorchMetalKernel(
        name,
        inputs.split(),
        results.split(),
        source,
        reference,
        [core.MetalParameter("pos", "uint3", "thread_position_in_grid")],
    )


@cache
def delta(capacity):
    # Each SIMD group holds one row. Metal tensor coordinates run innermost first.
    def reference(
        q: Tensor, k: Tensor, v: Tensor, decay: Tensor, beta: Tensor, prior: Tensor
    ) -> tuple[Tensor, Tensor]:
        out = q.new_zeros(capacity, 16, 128)
        state = prior.clone()
        if isinstance(q.shape[0], torch.SymInt):
            return out, state
        for t in range(q.shape[0]):
            state *= decay[t, :, None, None]
            correction = (v[t] - (state * k[t, :, None]).sum(-1)) * beta[t, :, None]
            state += correction[..., None] * k[t, :, None]
            out[t] = (state * q[t, :, None]).sum(-1)
        return out, state

    return kernel(
        f"cantDelta{capacity}",
        "q k v decay beta prior",
        "y state",
        """
        int col = 4 * pos.x, row = pos.y % 128, h = pos.y / 128;
        float4 s;
        for (int j=0;j<4;j++) s[j] = prior[col+j,row,h];
        for (int t=0;t<q.get_extent(2) && t<y.get_extent(2);t++) {
            float4 key, query;
            for (int j=0;j<4;j++) {
                key[j] = k[col+j,h,t];
                query[j] = q[col+j,h,t];
            }
            s *= decay[h,t];
            float diff = v[row,h,t] - simd_sum(dot(s,key));
            s += key * (diff * beta[h,t]);
            float value = simd_sum(dot(s,query));
            if (pos.x==0) y[row,h,t] = value;
        }
        for (int j=0;j<4;j++) state[col+j,row,h] = s[j];
    """,
        reference,
    )


@cache
def packed(rows, width, vector):
    def dequant(w: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
        shifts = torch.arange(0, 32, 4)
        unpacked = ((w.long().unsqueeze(-1) >> shifts) & 15).reshape(rows, -1, 64)
        return (unpacked * scale[..., None] + bias[..., None]).reshape(rows, width)

    def gemv(x: Tensor, w: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
        return x @ dequant(w, scale, bias).float().T

    if vector:
        return kernel(
            f"cantMV{rows}x{width}",
            "x w scale bias",
            "y",
            """
            int row=pos.y;
            float sum=0;
            for(int word=pos.x;word<w.get_extent(0);word+=32) {
                uint bits=w[word,row];
                float s=scale[word/8,row], b=bias[word/8,row];
                for(int j=0;j<8;j++,bits>>=4)
                    sum += float(x[word*8+j,0]) * float(bfloat(float(bits&15)*s+b));
            }
            float value=simd_sum(sum);
            if(pos.x==0) y[row,0]=value;
        """,
            gemv,
        )
    return kernel(
        f"cantUnpack{rows}x{width}",
        "w scale bias",
        "y",
        """
        int row=pos.y, word=pos.x;
        uint bits=w[word,row];
        float s=scale[word/8,row], b=bias[word/8,row];
        for(int j=0;j<8;j++,bits>>=4)
            y[word*8+j,row]=bfloat(float(bits&15)*s+b);
    """,
        dequant,
    )
