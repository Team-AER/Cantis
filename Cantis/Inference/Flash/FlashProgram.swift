#if canImport(CoreAI)
import CoreAI
import Foundation

/// Bind installed safetensors to the weight-free Core AI programs in the app.
struct FlashProgram {
    static var resources: URL {
        #if SWIFT_PACKAGE
        let bundle = Bundle.module
        #else
        let bundle = Bundle.main
        #endif
        return (bundle.resourceURL ?? bundle.bundleURL).appending(path: "FlashPrograms")
    }

    let weights: SafetensorsReader
    private let resident: [String: NDArray]
    private let functions: [String: InferenceFunction]
    private let bindings: [String: [String: String]]

    init(_ name: String, weights: SafetensorsReader, cacheLayers: Bool = false) async throws {
        self.weights = weights
        let url = Self.resources.appending(path: name)
        bindings = try JSONDecoder().decode([String: [String: String]].self, from: Data(contentsOf: url.appendingPathExtension("json")))
        var options = SpecializationOptions(preferredComputeUnitKind: .gpu)
        // Context length changes at each token and decoder windows have a
        // variable tail. Specialize for reshapes before loading any function.
        options.expectFrequentReshapes = true
        let model = try await AIModel(contentsOf: url.appendingPathExtension("aimodel"),
                                      options: options)
        // The wide input and output projections reserve a large GPU workspace.
        // Keep only those two functions on the CPU, leaving all blocks on GPU.
        let cpu = name == "flow"
            ? try await AIModel(contentsOf: url.appendingPathExtension("aimodel"), options: .cpuOnly)
            : nil
        var functions = [String: InferenceFunction]()
        for key in bindings.keys {
            let unit = (key == "prepare" || key == "velocity") ? cpu ?? model : model
            guard let function = try unit.loadFunction(named: key) else {
                throw SafetensorsReader.InvalidTensor("Missing Flash function \(key).")
            }
            functions[key] = function
        }
        self.functions = functions
        var resident = [String: NDArray]()
        // The Mac can retain packed LM layers between token predictions.
        // Low-memory renders and mobile always borrow the mapped checkpoints.
        if cacheLayers {
            for key in weights.keys where key.contains(".layers.") {
                try Task.checkCancellation()
                let shape = try weights.shape(of: key)
                let packed = try weights.dtype(of: key) == "U32"
                let type: NDArray.ScalarType = packed ? .uint32 : .bfloat16
                resident[key] = try weights.withTensorBytes(key, elementSize: packed ? 4 : 2) { src in
                    var tensor = NDArray(shape: shape, scalarType: type)
                    try tensor.mutableRawView().withUnsafeMutableBytes { dst, _, strides in
                        var stride = 1
                        for i in shape.indices.reversed() {
                            guard strides[i] == stride else {
                                throw SafetensorsReader.InvalidTensor("Unexpected Flash weight strides.")
                            }
                            stride *= shape[i]
                        }
                        if let start = src.baseAddress { dst.copyMemory(from: start, byteCount: src.count) }
                    }
                    return tensor
                }
            }
        }
        self.resident = resident
    }

    func run(_ name: String, _ prefix: String, _ values: [String: NDArray]) async throws -> InferenceFunction.Outputs {
        try Task.checkCancellation()
        guard let function = functions[name], let names = bindings[name] else {
            throw SafetensorsReader.InvalidTensor("Missing Flash function \(name).")
        }
        if !resident.isEmpty && prefix.contains(".layers.") {
            var inputs = values
            for (arg, key) in names { inputs[arg] = resident[prefix + key] }
            return try await function.run(inputs: inputs)
        }
        // RawView borrows the storage through the asynchronous call. Keep each
        // owner in this scope, outside the loop binding memory-mapped weights.
        let tensors = Array(values)
        let keys = tensors.map(\.key)
        guard let first = tensors.first?.value, tensors.count <= 7 else {
            throw SafetensorsReader.InvalidTensor("Unexpected Flash input count.")
        }
        let args = tensors.map(\.value) + Array(repeating: first, count: 7 - tensors.count)
        return try await execute(function, name, prefix, names, keys,
                                 args[0], args[1], args[2], args[3], args[4], args[5], args[6])
    }

    private func execute(_ function: InferenceFunction, _ name: String, _ prefix: String,
                         _ names: [String: String], _ keys: [String],
                         _ t0: borrowing NDArray, _ t1: borrowing NDArray, _ t2: borrowing NDArray,
                         _ t3: borrowing NDArray, _ t4: borrowing NDArray, _ t5: borrowing NDArray,
                         _ t6: borrowing NDArray) async throws -> InferenceFunction.Outputs {
        let data = weights.mappedData
        let bytes = data.bytes
        var inputs = InferenceFunction.Inputs()
        for (arg, key) in names {
            let full = prefix + key
            let type: NDArray.ScalarType
            switch try weights.dtype(of: full) {
            case "BF16": type = .bfloat16
            case "F32": type = .float32
            case "U32": type = .uint32
            default: throw SafetensorsReader.InvalidTensor("Unexpected type for \(full).")
            }
            var shape = try weights.shape(of: full)
            var range = try weights.byteRange(of: full, elementSize: type == .bfloat16 ? 2 : 4)
            if key.hasPrefix("embed_tokens.") {
                guard shape.first == 280845 else {
                    throw SafetensorsReader.InvalidTensor("Invalid Flash vocabulary.")
                }
                let split = range.lowerBound + FlashLanguageModel.musicStart * (range.count / shape[0])
                range = name == "music" ? split..<range.upperBound : range.lowerBound..<split
                shape[0] = name == "music" ? 32768 : FlashLanguageModel.musicStart
            }
            inputs.insert(NDArray.RawView(bytes: bytes.extracting(range), scalarType: type,
                                         shape: shape.isEmpty ? [1] : shape), for: arg)
        }
        if keys.count > 0 { inputs.insert(t0.rawView(), for: keys[0]) }
        if keys.count > 1 { inputs.insert(t1.rawView(), for: keys[1]) }
        if keys.count > 2 { inputs.insert(t2.rawView(), for: keys[2]) }
        if keys.count > 3 { inputs.insert(t3.rawView(), for: keys[3]) }
        if keys.count > 4 { inputs.insert(t4.rawView(), for: keys[4]) }
        if keys.count > 5 { inputs.insert(t5.rawView(), for: keys[5]) }
        if keys.count > 6 { inputs.insert(t6.rawView(), for: keys[6]) }
        return try await function.run(inputs: inputs)
    }
}

extension InferenceFunction.Outputs {
    mutating func tensor(_ name: String, _ shape: [Int]) throws -> NDArray {
        guard let x = remove(name)?.ndArray, x.scalarType == .float32, x.shape == shape else {
            throw SafetensorsReader.InvalidTensor("Invalid Flash output \(name).")
        }
        return x
    }
}

extension NDArray {
    func floats() -> [Float] {
        let v = view(as: Float.self)
        if let a = v.contiguousElements { return a.withUnsafeBufferPointer { Array($0) } }
        var result = [Float]()
        var index = Array(repeating: 0, count: shape.count)
        for _ in 0..<shape.reduce(1, *) {
            switch index.count {
            case 1: result.append(v[scalarAt: [index[0]]])
            case 2: result.append(v[scalarAt: [index[0],index[1]]])
            case 3: result.append(v[scalarAt: [index[0],index[1],index[2]]])
            case 4: result.append(v[scalarAt: [index[0],index[1],index[2],index[3]]])
            default: preconditionFailure("Unexpected rank")
            }
            for i in index.indices.reversed() {
                index[i] += 1
                if index[i] < shape[i] { break }
                index[i] = 0
            }
        }
        return result
    }

    static func zeros(_ shape: [Int]) -> NDArray {
        NDArray(scalars: [Float](repeating: 0, count: shape.reduce(1, *)), shape: shape)
    }
}

extension SafetensorsReader {
    /// Gather only the requested embedding rows from the mapped vocabulary.
    func rows(_ name: String, _ ids: [Int], width: Int) throws -> [Float] {
        let shape = try shape(of: name)
        guard try dtype(of: name) == "BF16", shape.count == 2, shape[1] == width,
              ids.allSatisfy({ (0..<shape[0]).contains($0) }) else {
            throw InvalidTensor("Invalid Flash embedding for \(name).")
        }
        return try withTensorBytes(name, elementSize: 2) { bytes in
            var result = [Float]()
            result.reserveCapacity(width * ids.count)
            for id in ids {
                for i in 0..<width {
                    let word = bytes.loadUnaligned(fromByteOffset: 2 * (id * width + i), as: UInt16.self)
                    result.append(Float(bitPattern: UInt32(word) << 16))
                }
            }
            return result
        }
    }
}
#endif
