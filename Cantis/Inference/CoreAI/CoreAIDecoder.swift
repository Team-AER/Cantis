struct DecoderSpecialization: Codable, Sendable {
    let placement: String
    let cacheHit: Bool
    let loadSeconds: Double
}

#if canImport(CoreAI)
import CoreAI
import Foundation
import os

/// Stateless ACE-Step velocity prediction. Sampling and CFG combination belong
/// to the caller. Dynamic graph dimensions keep short clips and prompts short.
@available(macOS 27.0, *)
actor CoreAIDecoder {
    enum BlockExecution: Sendable { case resident, mappedCPU, mappedGPU }

    private struct ProfileInterval {
        private static let signposter = OSSignposter(subsystem: "app.aer.cantis", category: .pointsOfInterest)
        let name: StaticString
        let state: OSSignpostIntervalState?

        init(_ name: StaticString, layer: Int? = nil) {
            self.name = name
            guard Self.signposter.isEnabled else { state = nil; return }
            let id = Self.signposter.makeSignpostID()
            if let layer {
                state = Self.signposter.beginInterval(name, id: id, "Layer \(layer, privacy: .public)")
            } else {
                state = Self.signposter.beginInterval(name, id: id)
            }
        }

        func end() {
            if let state { Self.signposter.endInterval(name, state) }
        }
    }

    private struct Manifest: Decodable {
        struct Architecture: Decodable {
            let width, heads, kvHeads, headDim, intermediate, layers, latent, condition, frequency, window, rank: Int
        }
        let formatVersion: Int
        let architecture: Architecture
        let begin, block, end, adapter: [String: [Int]]
    }
    private typealias Tensors = [String: NDArray]
    private let manifest: Manifest
    private let prepare, block, finish: InferenceFunction
    private let beginWeights, endWeights: Tensors
    private struct MappedWeight {
        let name: String
        let range: Range<Int>
        let shape: [Int]
    }
    private let mappedWeights: [[MappedWeight]]
    /// With mapped blocks, every block's FP32 adapter factors in one resident buffer, bound by range like the weights.
    private let adapterFactors: Data
    private let adapterBindings: [[MappedWeight]]
    private let mappedBase: SafetensorsReader?
    private let layers: [Tensors]
    private let gain: NDArray
    nonisolated let usesPairedGuidance: Bool

    /// baseIdentity is the caller-verified digest of weightsURL. `adapterModel` is the model weightsURL belongs to: an
    /// adapter must have been made for it.
    init(packageURL: URL, weightsURL: URL, adapterURL: URL? = nil, adapterModel: DiTVariant = .turbo, baseIdentity: String,
         blockExecution: BlockExecution = .resident, pairedGuidance: Bool = false,
         onSpecialization: (@Sendable (DecoderSpecialization) async -> Void)? = nil) async throws {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: packageURL.appending(path: "manifest.json")))
        let d = manifest.architecture
        guard manifest.formatVersion == 1, (1...64).contains(d.layers), (1...8192).contains(d.width),
              (1...128).contains(d.heads), (1...d.heads).contains(d.kvHeads), (2...512).contains(d.headDim),
              d.heads * d.headDim <= 8192, d.heads.isMultiple(of: d.kvHeads), d.headDim.isMultiple(of: 2),
              (1...32768).contains(d.intermediate), (1...256).contains(d.latent), (1...8192).contains(d.condition), (2...1024).contains(d.frequency),
              d.frequency.isMultiple(of: 2), (0...7500).contains(d.window), (1...256).contains(d.rank) else {
            throw SafetensorsReader.InvalidTensor("Invalid Core AI decoder architecture.")
        }
        let base = try SafetensorsReader(url: weightsURL)
        // Every problem with the version file is a `SoundAdapterTensorError`, so callers can tell a damaged sound from
        // a damaged model pack.
        let adapter = try adapterURL.map { url in
            do { return try SafetensorsReader(url: url) }
            catch { throw SoundAdapterTensorError(reason: "The version file can’t be read: \(error)") }
        }
        var scale: Float = 0
        if let adapter {
            guard SoundAdapter.model(in: adapter.metadata) == adapterModel, !baseIdentity.isEmpty,
                  adapter.metadata["baseIdentity"] == baseIdentity,
                  adapter.metadata["rank"].flatMap(Int.init) == d.rank,
                  let alpha = adapter.metadata["alpha"].flatMap(Float.init), SoundAdapter.isValidAlpha(alpha),
                  adapter.keys.count == d.layers * manifest.adapter.count else {
                throw SoundAdapterTensorError(reason: "The trained sound does not match this decoder.")
            }
            scale = alpha / Float(d.rank)
        }

        let mapped = blockExecution != .resident
        guard !pairedGuidance || mapped else { throw SafetensorsReader.InvalidTensor("Paired guidance requires mapped weights.") }
        // The paired guidance block has no adapter inputs. With an adapter, guidance takes a second unpaired pass.
        guard !pairedGuidance || adapter == nil else { throw SafetensorsReader.InvalidTensor("Paired guidance can’t apply a personal sound.") }
        usesPairedGuidance = pairedGuidance
        let asset = packageURL.appending(path: "Decoder.aimodel")
        let model = try await Self.load(asset, options: .default, placement: "default", report: onSpecialization)
        let blockModel: AIModel
        switch blockExecution {
        case .resident: blockModel = model
        case .mappedCPU: blockModel = try await Self.load(asset, options: .cpuOnly, placement: "cpu", report: onSpecialization)
        case .mappedGPU: blockModel = try await Self.load(asset, options: .init(preferredComputeUnitKind: .gpu), placement: "gpu", report: onSpecialization)
        }
        let blockName = pairedGuidance ? "guidedBlock" : (adapter == nil ? "block" : "adapted")
        guard let prepare = try model.loadFunction(named: pairedGuidance ? "guidedPrepare" : "prepare"),
              let block = try blockModel.loadFunction(named: blockName),
              let finish = try model.loadFunction(named: "finish") else {
            throw SafetensorsReader.InvalidTensor("Missing Core AI decoder entry point.")
        }
        self.prepare = prepare
        self.block = block
        self.finish = finish
        self.manifest = manifest
        beginWeights = try Self.read(manifest.begin, from: base, prefix: "decoder.")
        endWeights = try Self.read(manifest.end, from: base, prefix: "decoder.")
        self.mappedBase = mapped ? base : nil
        var bindings: [[MappedWeight]] = []
        var factorBindings: [[MappedWeight]] = []
        var factorBytes = Data()
        var layers: [Tensors] = []
        for index in 0..<d.layers {
            try Task.checkCancellation()
            let prefix = "decoder.layers.\(index)."
            if mapped {
                bindings.append(try manifest.block.map { key, shape in
                    let name = "decoder.layers.\(index).\(key)"
                    guard try base.shape(of: name) == shape, try base.dtype(of: name) == "F16" else {
                        throw SafetensorsReader.InvalidTensor("Invalid mapped weight.")
                    }
                    return MappedWeight(name: key.replacingOccurrences(of: ".", with: "_"),
                                        range: try base.byteRange(of: name, elementSize: 2), shape: shape)
                })
                // The `adapted` block binds the mapped base weights and these small resident factors.
                if let adapter {
                    factorBindings.append(try manifest.adapter.map { key, shape in
                        let scalars = try Self.factors(prefix + key, shape: shape, from: adapter)
                        let start = factorBytes.count
                        scalars.withUnsafeBytes { factorBytes.append(contentsOf: $0) }
                        return MappedWeight(name: key.replacingOccurrences(of: ".", with: "_"),
                                            range: start..<factorBytes.count, shape: shape)
                    })
                }
                continue
            }
            var layer = try Self.read(manifest.block, from: base, prefix: prefix)
            if let adapter {
                layer.merge(try Self.read(manifest.adapter, from: adapter, prefix: prefix, factors: true)) { _, new in new }
            }
            layers.append(layer)
        }
        self.mappedWeights = bindings
        self.adapterFactors = factorBytes
        self.adapterBindings = factorBindings
        self.layers = layers
        gain = NDArray(scalars: [scale], shape: [1])
    }

    private static func load(_ asset: URL, options: SpecializationOptions, placement: String,
                             report: (@Sendable (DecoderSpecialization) async -> Void)?) async throws -> AIModel {
        guard let report else { return try await AIModel(contentsOf: asset, options: options) }
        let start = ProcessInfo.processInfo.systemUptime
        let cached = try AIModelCache.default.model(for: asset, options: options)
        let model: AIModel
        if let cached { model = cached } else { model = try await AIModel(contentsOf: asset, options: options) }
        await report(.init(placement: placement, cacheHit: cached != nil,
                           loadSeconds: ProcessInfo.processInfo.systemUptime - start))
        return model
    }

    private static func read(_ shapes: [String: [Int]], from file: SafetensorsReader, prefix: String, factors: Bool = false) throws -> Tensors {
        var values: Tensors = [:]
        for (key, shape) in shapes {
            let filename = prefix + key
            let arg = key.replacingOccurrences(of: ".", with: "_")
            if factors {
                // Checked in full by `factors`, so a bad factor reads as a damaged version.
                values[arg] = NDArray(scalars: try Self.factors(filename, shape: shape, from: file), shape: shape)
                continue
            }
            guard try file.shape(of: filename) == shape else {
                throw SafetensorsReader.InvalidTensor("Unexpected decoder tensor shape for \(filename).")
            }
            guard try file.dtype(of: filename) == "F16" else { throw SafetensorsReader.InvalidTensor("Expected FP16 decoder weights.") }
            values[arg] = try file.withTensorBytes(filename, elementSize: 2) { source in
                // Validate the on-disk extent before asking Core AI to allocate the declared shape.
                var tensor = NDArray(shape: shape, scalarType: .float16)
                try tensor.mutableRawView().withUnsafeMutableBytes { destination, _, strides in
                    var stride = 1
                    for index in shape.indices.reversed() {
                        guard strides[index] == stride else { throw SafetensorsReader.InvalidTensor("Unexpected decoder weight strides.") }
                        stride *= shape[index]
                    }
                    if let start = source.baseAddress { destination.copyMemory(from: start, byteCount: source.count) }
                }
                return tensor
            }
        }
        return values
    }

    /// One adapter factor, checked. Every failure, including a missing tensor, is a `SoundAdapterTensorError`.
    private static func factors(_ name: String, shape: [Int], from file: SafetensorsReader) throws -> [Float] {
        do {
            guard try file.shape(of: name) == shape else { throw SoundAdapterTensorError(reason: "Unexpected shape for \(name).") }
            guard try file.dtype(of: name) == "F32" else { throw SoundAdapterTensorError(reason: "Expected FP32 factor \(name).") }
            let scalars = try file.floats(name)
            guard scalars.allSatisfy(\.isFinite) else { throw SoundAdapterTensorError(reason: "Nonfinite factor \(name).") }
            return scalars
        } catch let error as SoundAdapterTensorError {
            throw error
        } catch {
            throw SoundAdapterTensorError(reason: "Unreadable factor \(name): \(error)")
        }
    }

    // The mapped checkpoint outlives its read-only views.
    // Successive blocks can consume each other's activations directly.
    private func mappedBlock(_ index: Int, reader: borrowing SafetensorsReader,
                             hidden: borrowing NDArray, condition: borrowing NDArray, otherHidden: borrowing NDArray,
                             nullCondition: borrowing NDArray,
                             modulation: borrowing NDArray, cosine: borrowing NDArray,
                             sine: borrowing NDArray, mask: borrowing NDArray) async throws -> InferenceFunction.Outputs {
        let execution = ProfileInterval("Transformer block", layer: index)
        defer { execution.end() }
        let binding = ProfileInterval("Bind block inputs", layer: index)
        let gain = self.gain
        var inputs = InferenceFunction.Inputs()
        inputs.insert(hidden.rawView(), for: "hidden")
        inputs.insert(condition.rawView(), for: "condition")
        if usesPairedGuidance {
            inputs.insert(otherHidden.rawView(), for: "otherHidden")
            inputs.insert(nullCondition.rawView(), for: "nullCondition")
        }
        inputs.insert(modulation.rawView(), for: "modulation")
        inputs.insert(cosine.rawView(), for: "cosine")
        inputs.insert(sine.rawView(), for: "sine")
        inputs.insert(mask.rawView(), for: "selfMask")
        inputs.insert(gain.rawView(), for: "gain")
        let factors = adapterFactors
        if !adapterBindings.isEmpty {
            let bytes = factors.bytes
            for weight in adapterBindings[index] {
                inputs.insert(NDArray.RawView(bytes: bytes.extracting(weight.range), scalarType: .float32, shape: weight.shape),
                              for: weight.name)
            }
        }
        let data = reader.mappedData
        let bytes = data.bytes
        for weight in mappedWeights[index] {
            inputs.insert(NDArray.RawView(bytes: bytes.extracting(weight.range), scalarType: .float16,
                                          shape: weight.shape), for: weight.name)
        }
        binding.end()
        return try await block.run(inputs: inputs)
    }

    func predict(latent: [Float], context: [Float], conditioning: [Float], timestep: Float,
                 frames: Int, conditionTokens: Int) async throws -> [Float] {
        try await predictions(latent: latent, context: context, conditioning: conditioning, nullToken: nil,
                              timestep: timestep, frames: frames, conditionTokens: conditionTokens).conditional
    }

    func predictions(latent: [Float], context: [Float], conditioning: [Float], nullToken: [Float]?, timestep: Float,
                     frames: Int, conditionTokens: Int) async throws -> (conditional: [Float], unconditional: [Float]?) {
        let prediction = ProfileInterval("Denoiser prediction")
        defer { prediction.end() }
        let d = manifest.architecture
        guard (1...15000).contains(frames), (1...2305).contains(conditionTokens), timestep.isFinite,
              (0...1).contains(timestep), latent.count == frames * d.latent, context.count == frames * 2 * d.latent,
              conditioning.count == conditionTokens * d.condition, (nullToken != nil) == usesPairedGuidance,
              nullToken.map({ $0.count == d.condition }) ?? true else {
            throw SafetensorsReader.InvalidTensor("Decoder input dimensions are unsupported.")
        }
        try Task.checkCancellation()
        let count = (frames + 1) / 2
        var patches = [Float](repeating: 0, count: count * 6 * d.latent)
        for i in 0..<frames {
            let p = i * 3 * d.latent, c = i * 2 * d.latent, z = i * d.latent
            patches.replaceSubrange(p..<(p+2*d.latent), with: context[c..<(c+2*d.latent)])
            patches.replaceSubrange((p+2*d.latent)..<(p+3*d.latent), with: latent[z..<(z+d.latent)])
        }
        func timestepFeatures(_ time: Float) -> NDArray {
            let half = d.frequency / 2
            let angles = (0..<half).map { time * 1000 * exp(-log(Float(10000)) * Float($0) / Float(half)) }
            return NDArray(scalars: angles.map(cos) + angles.map(sin), shape: [1,d.frequency])
        }
        var begin = beginWeights
        begin["patches"] = NDArray(scalars: patches, shape: [count,6*d.latent])
        begin["conditioning"] = NDArray(scalars: conditioning, shape: [conditionTokens,d.condition])
        if let nullToken { begin["null"] = NDArray(scalars: nullToken, shape: [1,d.condition]) }
        begin["time"] = timestepFeatures(timestep)
        begin["residualTime"] = timestepFeatures(0)
        var result: InferenceFunction.Outputs
        do {
            let preparation = ProfileInterval("Denoiser prepare")
            defer { preparation.end() }
            result = try await prepare.run(inputs: begin)
        }
        guard var h = result.remove("hidden")?.ndArray, let e = result.remove("embedding")?.ndArray,
              let m = result.remove("modulation")?.ndArray, let c = result.remove("condition")?.ndArray else {
            throw SafetensorsReader.InvalidTensor("The Core AI decoder prelude returned unexpected outputs.")
        }
        let nullCondition = result.remove("nullCondition")?.ndArray
        guard !usesPairedGuidance || nullCondition != nil else { throw SafetensorsReader.InvalidTensor("Missing projected null token.") }
        var otherHidden = h

        let half = d.headDim / 2
        let frequencies = (0..<half).map { exp(-log(Float(1_000_000)) * Float($0) / Float(half)) }
        let angles = (0..<count).flatMap { token in frequencies.map { Float(token) * $0 } }
        let cosine = NDArray(scalars: angles.map(cos), shape: [count,1,half])
        let sine = NDArray(scalars: angles.map(sin), shape: [count,1,half])
        let full = NDArray(scalars: [Float](repeating: 0, count: count*count), shape: [count,count])
        var sliding = full
        if count > d.window + 1 {
            var mask = [Float](repeating: -1e9, count: count*count)
            for row in 0..<count {
                let start = max(0, row - d.window), end = min(count, row + d.window + 1)
                for col in start..<end { mask[row * count + col] = 0 }
            }
            sliding = NDArray(scalars: mask, shape: [count,count])
        }
        for index in 0..<d.layers {
            try Task.checkCancellation()
            var next: InferenceFunction.Outputs
            if let mappedBase {
                next = try await mappedBlock(index, reader: mappedBase, hidden: h, condition: c,
                                             otherHidden: otherHidden, nullCondition: nullCondition ?? c,
                                             modulation: m, cosine: cosine, sine: sine, mask: index.isMultiple(of: 2) ? sliding : full)
            } else {
                var inputs = layers[index]
                inputs["hidden"] = h
                inputs["condition"] = c
                inputs["modulation"] = m
                inputs["cosine"] = cosine
                inputs["sine"] = sine
                inputs["selfMask"] = index.isMultiple(of: 2) ? sliding : full
                inputs["gain"] = gain
                next = try await block.run(inputs: inputs)
            }
            guard let hidden = next.remove("next")?.ndArray else {
                throw SafetensorsReader.InvalidTensor("The Core AI decoder block returned no hidden states.")
            }
            h = hidden
            if usesPairedGuidance {
                guard let alternate = next.remove("nextNull")?.ndArray else { throw SafetensorsReader.InvalidTensor("Missing unconditional activation.") }
                otherHidden = alternate
            }
        }
        let conditional = try await velocity(hidden: h, embedding: e, frames: frames)
        if !usesPairedGuidance { return (conditional, nil) }
        return (conditional, try await velocity(hidden: otherHidden, embedding: e, frames: frames))
    }

    private func velocity(hidden: NDArray, embedding: NDArray, frames: Int) async throws -> [Float] {
        let projection = ProfileInterval("Velocity projection")
        defer { projection.end() }
        let count = (frames + 1) / 2
        let d = manifest.architecture
        var end = endWeights
        end["embedding"] = embedding
        end["hidden"] = hidden
        var final = try await finish.run(inputs: end)
        guard let output = final.remove("velocity")?.ndArray, output.shape == [2*count,d.latent],
              output.scalarType == .float32 else { throw SafetensorsReader.InvalidTensor("Invalid decoder velocity output.") }
        let view = output.view(as: Float.self)
        if let contiguous = view.contiguousElements {
            return contiguous.withUnsafeBufferPointer { Array($0.prefix(frames*d.latent)) }
        }
        var values: [Float] = []
        values.reserveCapacity(frames*d.latent)
        for i in 0..<frames {
            for j in 0..<d.latent { values.append(view[scalarAt: [i,j]]) }
        }
        return values
    }
}
#endif
