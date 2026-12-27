import Foundation
import MLXLLM
import MLXLMCommon

public struct Cohere2Configuration: Decodable, Sendable {
    public var hiddenSize = 4096
    public var headDim = 128
    public var hiddenLayers = 32
    public var intermediateSize = 14336
    public var attentionHeads = 32
    public var kvHeads = 8
    public var ropeTheta: Float = 50000
    public var vocabularySize = 256000
    public var layerNormEps: Float = 1e-5
    public var logitScale: Float = 0.0625
    public var attentionBias = false
    public var layerNormBias = false
    public var slidingWindow = 4096
    public var slidingWindowPattern = 4

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case headDim = "head_dim"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case ropeTheta = "rope_theta"
        case vocabularySize = "vocab_size"
        case layerNormEps = "layer_norm_eps"
        case logitScale = "logit_scale"
        case attentionBias = "attention_bias"
        case layerNormBias = "layer_norm_bias"
        case slidingWindow = "sliding_window"
        case slidingWindowPattern = "sliding_window_pattern"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? hiddenSize
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? headDim
        hiddenLayers = try c.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? hiddenLayers
        intermediateSize =
            try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? intermediateSize
        attentionHeads = try c.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? attentionHeads
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? kvHeads
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? ropeTheta
        vocabularySize = try c.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? vocabularySize
        layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? layerNormEps
        logitScale = try c.decodeIfPresent(Float.self, forKey: .logitScale) ?? logitScale
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? attentionBias
        layerNormBias = try c.decodeIfPresent(Bool.self, forKey: .layerNormBias) ?? layerNormBias
        slidingWindow = try c.decodeIfPresent(Int.self, forKey: .slidingWindow) ?? slidingWindow
        slidingWindowPattern =
            try c.decodeIfPresent(Int.self, forKey: .slidingWindowPattern) ?? slidingWindowPattern
    }

    public func isGlobalLayer(_ index: Int) -> Bool {
        index % slidingWindowPattern == slidingWindowPattern - 1
    }
}

public enum Cohere2Registration {
    public static func register() async {
        await LLMTypeRegistry.shared.registerModelType("cohere2") { data in
            Cohere2Model(try JSONDecoder().decode(Cohere2Configuration.self, from: data))
        }
    }
}
