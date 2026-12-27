import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

final class Cohere2Attention: Module {
    let heads: Int
    let kvHeads: Int
    let scale: Float
    let usesSlidingWindow: Bool

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    let rope: RoPE

    init(_ config: Cohere2Configuration, layerIndex: Int) {
        heads = config.attentionHeads
        kvHeads = config.kvHeads
        scale = pow(Float(config.headDim), -0.5)
        usesSlidingWindow = !config.isGlobalLayer(layerIndex)

        let dim = config.hiddenSize
        let headDim = config.headDim
        let bias = config.attentionBias
        _wq.wrappedValue = Linear(dim, heads * headDim, bias: bias)
        _wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: bias)
        _wv.wrappedValue = Linear(dim, kvHeads * headDim, bias: bias)
        _wo.wrappedValue = Linear(heads * headDim, dim, bias: bias)
        rope = RoPE(dimensions: headDim, traditional: true, base: config.ropeTheta)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))

        var queries = wq(x).reshaped(batch, length, heads, -1).transposed(0, 2, 1, 3)
        var keys = wk(x).reshaped(batch, length, kvHeads, -1).transposed(0, 2, 1, 3)
        let values = wv(x).reshaped(batch, length, kvHeads, -1).transposed(0, 2, 1, 3)

        if usesSlidingWindow {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values,
            cache: cache, scale: scale, mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(batch, length, -1)

        return wo(output)
    }
}

final class Cohere2MLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(dimensions: Int, hiddenDimensions: Int) {
        _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
        _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

final class Cohere2Block: Module {
    @ModuleInfo(key: "self_attn") var attention: Cohere2Attention
    let mlp: Cohere2MLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: LayerNorm

    init(_ config: Cohere2Configuration, layerIndex: Int) {
        _attention.wrappedValue = Cohere2Attention(config, layerIndex: layerIndex)
        mlp = Cohere2MLP(dimensions: config.hiddenSize, hiddenDimensions: config.intermediateSize)
        _inputLayerNorm.wrappedValue = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps, bias: config.layerNormBias)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = inputLayerNorm(x)
        return attention(h, mask: mask, cache: cache) + mlp(h) + x
    }
}

public final class Cohere2Inner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [Cohere2Block]
    let norm: LayerNorm
    let config: Cohere2Configuration

    init(_ config: Cohere2Configuration) {
        self.config = config
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        layers = (0 ..< config.hiddenLayers).map { Cohere2Block(config, layerIndex: $0) }
        norm = LayerNorm(
            dimensions: config.hiddenSize, eps: config.layerNormEps, bias: config.layerNormBias)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let pattern = config.slidingWindowPattern
        let globalMask = createAttentionMask(h: h, cache: cache?[pattern - 1])
        let slidingMask = createAttentionMask(
            h: h, cache: cache?[0], windowSize: config.slidingWindow)

        for (index, layer) in layers.enumerated() {
            let mask = config.isGlobalLayer(index) ? globalMask : slidingMask
            h = layer(h, mask: mask, cache: cache?[index])
        }
        return norm(h)
    }
}

public final class Cohere2Model: Module, LLMModel {
    @ModuleInfo public var model: Cohere2Inner
    public let config: Cohere2Configuration
    public var vocabularySize: Int { config.vocabularySize }

    public init(_ config: Cohere2Configuration) {
        self.config = config
        _model.wrappedValue = Cohere2Inner(config)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model.embedTokens.asLinear(model(inputs, cache: cache)) * config.logitScale
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try (0 ..< config.hiddenLayers).map { index in
            config.isGlobalLayer(index)
                ? try makeAttentionKVCache(parameters: parameters)
                : try makeSlidingWindowKVCache(parameters: parameters, window: config.slidingWindow)
        }
    }

    public var loraLayers: [Module] { model.layers }
}
