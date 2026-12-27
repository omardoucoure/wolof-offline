import MLX
import MLXLMCommon

public final class TinyAyaPromptCache: @unchecked Sendable {
    public struct Answer: Sendable {
        public let text: String
        public let reusedTokens: Int
        public let newTokens: Int
    }

    private var tokens: [Int] = []
    private var cache: [KVCache] = []

    public init() {}

    public func warm(_ prompt: String, with container: ModelContainer) async throws {
        Memory.cacheLimit = 64 * 1024 * 1024
        let input = await container.encode(TinyAya.shortPreamblePrompt(prompt))
        try await container.perform { context in
            let fresh = try context.model.newCache(parameters: nil)
            _ = context.model(LMInput.Text(tokens: MLXArray(input)[.newAxis]), cache: fresh, state: nil)
            eval(fresh.flatMap { $0.innerState() })
            self.cache = fresh
            self.tokens = input
        }
    }

    public func choose(_ prompt: String, among options: [String], bonus: [Float], with container: ModelContainer) async throws -> Answer {
        let input = await container.encode(TinyAya.shortPreamblePrompt(prompt))
        return try await container.perform { context in
            let answers = options.map { context.tokenizer.encode(text: $0, addSpecialTokens: false) }
            guard options.count == bonus.count, answers.allSatisfy({ $0.count == 1 }) else { throw ChoiceError.optionIsNotOneToken }
            let shared = min(zip(self.tokens, input).prefix { $0 == $1 }.count, input.count - 1)
            var cache = try context.model.newCache(parameters: nil)
            var reused = 0
            if shared > 0, !self.cache.isEmpty {
                let copies = self.cache.map { $0.copy() }
                let extra = self.tokens.count - shared
                if copies.allSatisfy({ $0.trim(extra) == extra }) {
                    cache = copies
                    reused = shared
                }
            }
            let logits = context.model(LMInput.Text(tokens: MLXArray(Array(input[reused...]))[.newAxis]), cache: cache, state: nil).logits[0, -1]
            let scores = logits[MLXArray(answers.map { $0[0] })].asType(.float32) + MLXArray(bonus)
            let best = argMax(scores, axis: -1).item(Int.self)
            Memory.clearCache()
            return Answer(text: options[best], reusedTokens: reused, newTokens: input.count - reused)
        }
    }

    public enum ChoiceError: Error {
        case optionIsNotOneToken
    }
}
