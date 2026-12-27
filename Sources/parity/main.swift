import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import TinyAyaMLX

struct ParityCase: Decodable {
    let name: String
    let promptIds: [Int32]
    let expected: [Int32]

    enum CodingKeys: String, CodingKey {
        case name
        case promptIds = "prompt_ids"
        case expected
    }
}

struct QuantizationHeader: Decodable {
    let quantization: BaseConfiguration.Quantization
    let modelType: String

    enum CodingKeys: String, CodingKey {
        case quantization
        case modelType = "model_type"
    }
}

func loadModel(at directory: URL) async throws -> any LanguageModel {
    await Cohere2Registration.register()
    let data = try Data(contentsOf: directory.appending(path: "config.json"))
    let header = try JSONDecoder().decode(QuantizationHeader.self, from: data)
    let model = try await LLMTypeRegistry.shared.createModel(
        configuration: data, modelType: header.modelType)
    try await loadWeights(
        modelDirectory: directory, model: model, quantization: header.quantization)
    return model
}

func greedy(_ model: any LanguageModel, promptIds: [Int32], count: Int) throws -> [Int32] {
    let cache = try model.newCache(parameters: nil)
    var logits = model(MLXArray(promptIds)[.newAxis], cache: cache)
    var tokens: [Int32] = []
    for _ in 0 ..< count {
        let next = argMax(logits[0, -1], axis: -1)
        let token = next.item(Int32.self)
        tokens.append(token)
        logits = model(next.reshaped(1, 1), cache: cache)
    }
    return tokens
}

let arguments = CommandLine.arguments
let model = try await loadModel(at: URL(filePath: arguments[1]))
let cases = try JSONDecoder().decode(
    [ParityCase].self, from: Data(contentsOf: URL(filePath: arguments[2])))

var failures = 0
for parityCase in cases {
    let actual = try greedy(model, promptIds: parityCase.promptIds, count: parityCase.expected.count)
    let matching = zip(actual, parityCase.expected).prefix { $0 == $1 }.count
    let passed = matching == parityCase.expected.count
    if !passed { failures += 1 }
    print("\(passed ? "PASS" : "FAIL") \(parityCase.name): \(matching)/\(parityCase.expected.count) tokens match, prompt \(parityCase.promptIds.count) tokens")
    if !passed {
        print("  first difference at token \(matching + 1): expected \(parityCase.expected[matching]), actual \(actual[matching])")
    }
}
exit(failures == 0 ? 0 : 1)
