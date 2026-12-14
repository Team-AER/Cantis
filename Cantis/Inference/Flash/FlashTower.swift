#if canImport(CoreAI)
import CoreAI
import Foundation

/// The recurrent kernels have fixed tile sizes. Only valid rows advance the
/// convolution history and the scan. Attention always sees the entire context.
struct FlashTower {
    let program: FlashProgram
    let mode: String
    let prefix: String
    private var width: Int { mode == "text" ? 1024 : 2048 }

    struct Cache {
        var previous: NDArray?
        var memory: NDArray?
        var keys = [Float]()
        var values = [Float]()
    }

    func forward(_ input: [Float], audioStart: Int? = nil) async throws -> [Float] {
        var x = input
        for i in 0..<24 {
            var cache = Cache()
            x = try await layer(i, x, cache: &cache, offset: 0, audioStart: audioStart)
        }
        return x
    }

    func layer(_ i: Int, _ x: [Float], cache: inout Cache, offset: Int,
               audioStart: Int? = nil) async throws -> [Float] {
        let length = x.count / width
        let tile = mode == "lm" && length == 1 ? 1 : 128
        let tag = mode + String(tile)
        let base = "\(prefix).layers.\(i)."
        let attention = i % 4 == 3
        let reverse = audioStart != nil && !attention && i % 2 == 1
        let refiner = audioStart != nil && i >= 18 ? "Ref" : ""
        let starts = stride(from: 0, to: length, by: tile)
        func row(_ index: Int) -> Int { reverse ? length - 1 - index : index }
        func input(_ start: Int) -> NDArray {
            var data = [Float]()
            data.reserveCapacity(tile * width)
            for index in start..<min(start + tile, length) {
                let p = row(index) * width
                data.append(contentsOf: x[p..<(p + width)])
            }
            data += repeatElement(0, count: tile * width - data.count)
            return NDArray(scalars: data, shape: [tile, width])
        }
        var queries = [(NDArray, NDArray)]()
        if attention {
            let frequencies = (0..<32).map { pow(Float(10_000_000), -Float($0) / 32) }
            for start in starts {
                let valid = min(tile, length - start)
                let angles = (0..<tile).flatMap { t in frequencies.map { $0 * Float(offset + start + t) } }
                var out = try await program.run(tag + "Q", base, [
                    "x": input(start), "cosine": NDArray(scalars: angles.map { cos($0) }, shape: [tile, 1, 32]),
                    "sine": NDArray(scalars: angles.map { sin($0) }, shape: [tile, 1, 32])
                ])
                queries.append((try out.tensor("query", [tile, 8, 256]), try out.tensor("gate", [tile, 8, 256])))
                cache.keys += try out.tensor("key", [tile, 2, 256]).floats().prefix(valid * 512)
                cache.values += try out.tensor("value", [tile, 2, 256]).floats().prefix(valid * 512)
            }
        }
        let context = offset + length
        var shared = [String: NDArray]()
        if attention {
            shared["k"] = NDArray(scalars: cache.keys, shape: [context, 2, 256])
            shared["v"] = NDArray(scalars: cache.values, shape: [context, 2, 256])
        }
        var result = [Float](repeating: 0, count: x.count)
        for start in starts {
            let valid = min(tile, length - start)
            let active: [Float] = (0..<tile).map { $0 < valid && row(start + $0) >= (audioStart ?? length) ? 1 : 0 }
            var args = shared
            args["active"] = NDArray(scalars: active, shape: [tile, 1])
            args["x"] = input(start)
            if attention {
                (args["q"], args["gate"]) = queries[start / tile]
                var mask = [Float](repeating: 0, count: tile * context)
                if audioStart == nil {
                    for t in 0..<valid {
                        for j in (offset + start + t + 1)..<context { mask[t * context + j] = -1e9 }
                    }
                }
                args["mask"] = NDArray(scalars: mask, shape: [tile, context])
            } else {
                args["prev"] = cache.previous ?? .zeros([3, 6144])
                args["state"] = cache.memory ?? .zeros([16, 128, 128])
                let tail: [Float] = (0..<tile).map { $0 < valid ? 1 : 0 }
                args["tail"] = NDArray(scalars: tail, shape: [tile, 1])
            }
            var out = try await program.run(tag + refiner + (attention ? "A" : "R"), base, args)
            if !attention {
                let history = try out.tensor("history", [tile + 3, 6144]).floats()
                let past = history[(valid * 6144)..<((valid + 3) * 6144)]
                cache.previous = NDArray(scalars: Array(past), shape: [3, 6144])
                cache.memory = try out.tensor("memory", [16, 128, 128])
            }
            let next = try out.tensor("next", [tile, width]).floats()
            for t in 0..<valid {
                let p = row(start + t) * width
                result[p..<(p + width)] = next[(t * width)..<((t + 1) * width)]
            }
        }
        return result
    }
}
#endif
