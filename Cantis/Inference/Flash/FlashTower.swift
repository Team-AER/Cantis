import Foundation
import MLX
import MLXNN

/// Single-song Qwen3.5 blocks shared by the looped LM, both text encoders and
/// the bidirectional flow model. Shapes omit the single batch axis until attention.
struct FlashTower {
    let weights: [String: MLXArray]
    let prefix: String
    let quantized: Bool

    // Each logical LM visit owns its own history, including the two passes over
    // the same physical weights. Linear attention keeps three convolution inputs
    // and a recurrent matrix. Full attention keeps rotated keys and values.
    struct Cache {
        var first: MLXArray?
        var second: MLXArray?
    }

    func norm(_ x: MLXArray, _ key: String) -> MLXArray {
        let w = weights[key + ".weight"]!
        if quantized { return MLXFast.rmsNorm(x, weight: w, eps: 1e-6) }
        return MLXFast.rmsNorm(x.asType(.float32), weight: 1 + w.asType(.float32), eps: 1e-6).asType(x.dtype)
    }

    private func project(_ x: MLXArray, _ key: String) -> MLXArray {
        let w = weights[key + ".weight"]!
        if !quantized { return matmul(x, w.T) }
        return quantizedMM(x, w, scales: weights[key + ".scales"]!, biases: weights[key + ".biases"]!,
                           groupSize: 64, bits: 4)
    }

    static let residentLayers = 8

    func forward(_ input: MLXArray, finalNorm: String, audioStart: Int? = nil, streamedFile: URL? = nil) throws -> MLXArray {
        var x = input
        let reverse = MLXArray(Array((0..<input.dim(0)).reversed()))
        for first in stride(from: 0, to: 24, by: 4) {
            let group: FlashTower
            if let streamedFile, first >= Self.residentLayers {
                group = FlashTower(weights: try loadArrays(url: streamedFile), prefix: prefix, quantized: false)
            } else {
                group = self
            }
            for i in first..<(first + 4) {
                try Task.checkCancellation()
                var scratch = Cache()
                x = group.layer(i, x, cache: &scratch, offset: 0, audioStart: audioStart, reverse: reverse)
            }
            eval(x)
        }
        return norm(x, finalNorm)
    }

    func layer(_ i: Int, _ x: MLXArray, cache: inout Cache, offset: Int,
               audioStart: Int? = nil, reverse: MLXArray? = nil) -> MLXArray {
        let base = "\(prefix).layers.\(i)."
        let h = norm(x, base + "input_layernorm")
        var (update, query): (MLXArray, MLXArray)
        if i % 4 == 3 {
            (update, query) = attention(h, base + "self_attn.", &cache, offset, causal: audioStart == nil)
        } else if audioStart != nil, i % 2 == 1, let reverse {
            let (u, q) = recurrent(h[reverse], base + "linear_attn.", &cache)
            (update, query) = (u[reverse], q[reverse])
        } else {
            (update, query) = recurrent(h, base + "linear_attn.", &cache)
        }
        if let start = audioStart, i >= 18 {
            let heads = query.dim(1), width = query.dim(2)
            func bank(_ name: String) -> MLXArray {
                weights[base + name]!.reshaped(16, heads, width).transposed(1, 0, 2)[.newAxis]
            }
            let delta = MLXFast.scaledDotProductAttention(
                queries: query[start...].transposed(1, 0, 2)[.newAxis],
                keys: bank("refiner_key"), values: bank("refiner_value"),
                scale: 1 / sqrt(Float(width)), mask: .none
            )[0].transposed(1, 0, 2).reshaped(-1, 2048)
            let scaled = (delta.asType(.float32) * weights[base + "refiner_scale"]!).asType(x.dtype)
            update = concatenated([update[..<start], update[start...] + scaled], axis: 0)
        }
        let residual = x + update
        let y = norm(residual, base + "post_attention_layernorm")
        let gate = silu(project(y, base + "mlp.gate_proj"))
        return residual + project(gate * project(y, base + "mlp.up_proj"), base + "mlp.down_proj")
    }

    private func attention(_ x: MLXArray, _ p: String, _ cache: inout Cache, _ offset: Int,
                           causal: Bool) -> (MLXArray, MLXArray) {
        func rotate(_ a: MLXArray, _ name: String) -> MLXArray {
            let normalized = norm(a, p + name).transposed(1, 0, 2)[.newAxis]
            return MLXFast.RoPE(normalized, dimensions: 64, traditional: false,
                                base: 10_000_000, scale: 1, offset: offset)
        }
        let pair = project(x, p + "q_proj").reshaped(-1, 8, 512).split(parts: 2, axis: -1)
        let q = rotate(pair[0], "q_norm")
        var k = rotate(project(x, p + "k_proj").reshaped(-1, 2, 256), "k_norm")
        var v = project(x, p + "v_proj").reshaped(-1, 2, 256).transposed(1, 0, 2)[.newAxis]
        if let prevK = cache.first, let prevV = cache.second {
            k = concatenated([prevK, k], axis: 2)
            v = concatenated([prevV, v], axis: 2)
        }
        cache = Cache(first: k, second: v)
        let result = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / 16,
                                                       mask: causal && x.dim(0) > 1 ? .causal : .none)
        let gated = result[0].transposed(1, 0, 2) * sigmoid(pair[1])
        return (project(gated.reshaped(-1, 2048), p + "o_proj"), q[0].transposed(1, 0, 2))
    }

    /// Each SIMD group owns one 128-element value row, four keys per lane.
    /// The sequence is scanned in registers, writing the state once per call.
    private static let delta = MLXFast.metalKernel(
        name: "cantis_flash_delta", inputNames: ["q", "k", "v", "decay", "beta", "prior", "length"],
        outputNames: ["out", "state"], source: """
        uint row = thread_position_in_grid.y;
        uint lane = thread_position_in_grid.x;
        uint head = row / 128;
        uint base = row * 128 + lane * 4;
        float4 s = float4(prior[base], prior[base+1], prior[base+2], prior[base+3]);
        for (int t = 0; t < length; ++t) {
            uint j = t * 16 + head;
            uint a = j * 128 + lane * 4;
            float4 key = float4(k[a], k[a+1], k[a+2], k[a+3]);
            float4 query = float4(q[a], q[a+1], q[a+2], q[a+3]);
            s *= float(decay[j]);
            float diff = float(v[t * 2048 + row]) - simd_sum(dot(s, key));
            s += key * (diff * float(beta[j]));
            float y = simd_sum(dot(s, query));
            if (lane == 0) out[t * 2048 + row] = y;
        }
        for (uint i = 0; i < 4; ++i) state[base+i] = s[i];
        """)

    private func recurrent(_ x: MLXArray, _ p: String, _ cache: inout Cache) -> (MLXArray, MLXArray) {
        let prev = cache.first ?? MLXArray.zeros([3, 6144], dtype: x.dtype)
        let full = concatenated([prev, project(x, p + "in_proj_qkv")], axis: 0)
        let filter = weights[p + "conv1d.weight"]!
        let conv = conv1d(full[.newAxis], quantized ? filter : filter.transposed(0, 2, 1), groups: 6144)
        let qkv = silu(conv).reshaped(-1, 3, 16, 128)
        let raw = qkv[0..., 0]
        let key = qkv[0..., 1]
        let q, k: MLXArray
        if quantized {
            q = MLXFast.rmsNorm(raw, weight: MLXArray.ones([128], dtype: raw.dtype), eps: 1e-6 / 128) * (Float(1) / 128)
            k = MLXFast.rmsNorm(key, weight: MLXArray.ones([128], dtype: raw.dtype), eps: 1e-6 / 128) * (1 / sqrt(Float(128)))
        } else {
            func unit(_ a: MLXArray) -> MLXArray {
                (a * rsqrt(sum(a * a, axis: -1, keepDims: true) + 1e-6)).asType(.float32)
            }
            q = unit(raw) * (1 / sqrt(Float(128)))
            k = unit(key)
        }
        let a = project(x, p + "in_proj_a")
        let dt = softplus((quantized ? a : a.asType(.float32)) + weights[p + "dt_bias"]!)
        let g = exp(-exp(weights[p + "A_log"]!.asType(.float32)) * dt)
        let b = sigmoid(project(x, p + "in_proj_b"))
        let prior = cache.second ?? MLXArray.zeros([16, 128, 128])
        let outputs = Self.delta([q, k, qkv[0..., 2], g, b, prior, Int32(x.dim(0))],
                                 grid: (32, 2048, 1), threadGroup: (32, 4, 1),
                                 outputShapes: [raw.shape, prior.shape], outputDTypes: [.float32, .float32])
        cache = Cache(first: full[x.dim(0)...], second: outputs[1])
        let z = project(x, p + "in_proj_z").reshaped(raw.shape)
        let normWeight = weights[p + "norm.weight"]!
        let y = outputs[0].asType(x.dtype)
        let normalized = quantized ? MLXFast.rmsNorm(y, weight: normWeight, eps: 1e-6)
            : MLXFast.rmsNorm(y.asType(.float32), weight: MLXArray.ones([128], dtype: .float32), eps: 1e-6).asType(x.dtype) * normWeight
        let gated = (normalized * silu(z.asType(.float32))).asType(x.dtype)
        return (project(gated.reshaped(-1, 2048), p + "out_proj"), raw)
    }
}
