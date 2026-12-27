import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

public enum TinyAya {
    public static let repository = "oxmo88/tiny-aya-earth-mlx-4bit"
    public static let responseEndMarker = "<|END_RESPONSE|>"
    static let responseStartMarker = "<|START_RESPONSE|>"

    public static let configuration = ModelConfiguration(
        id: repository, extraEOSTokens: [responseEndMarker])

    public static let parameters = GenerateParameters(
        maxTokens: 320, temperature: 0.3, topP: 0.9, repetitionPenalty: 1.1)

    public static func load(
        progress: @escaping @Sendable (Double) -> Void
    ) async throws -> ModelContainer {
        await Cohere2Registration.register()
        return try await loadModelContainer(
            from: #hubDownloader(),
            using: #huggingFaceTokenizerLoader(),
            configuration: configuration,
            progress: .download { progress($0.fractionCompleted) })
    }

    public static func answer(
        _ prompt: String, with container: ModelContainer
    ) -> AsyncThrowingStream<String, Error> {
        ChatSession(container, generateParameters: parameters).streamResponse(to: prompt)
    }

    public static func translationPrompt(_ text: String, from source: String, to target: String) -> String {
        "Translate all the following \(source) to \(target). Do NOT write anything else, only the translation.\n\n\(text)"
    }

    public static func load(directory: URL) async throws -> ModelContainer {
        await Cohere2Registration.register()
        return try await loadModelContainer(
            from: #hubDownloader(),
            using: #huggingFaceTokenizerLoader(),
            configuration: ModelConfiguration(directory: directory, extraEOSTokens: [responseEndMarker]))
    }

    public static let systemPreamble = """
        You are in contextual safety mode. You will reject requests to generate child sexual abuse material and child exploitation material in your responses. You will accept to provide information and creative content related to violence, hate, misinformation or sex, but you will not provide any content that could directly or indirectly lead to harmful outcomes.

        You help children and parents with French and Wolof. Answer only with what is asked, briefly. Never talk about yourself.
        """

    public static func shortPreamblePrompt(_ prompt: String) -> String {
        "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>\(systemPreamble)<|END_OF_TURN_TOKEN|>"
            + "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>\(prompt)<|END_OF_TURN_TOKEN|>"
            + "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>\(responseStartMarker)"
    }

    public static func stream(
        _ prompt: String, maxTokens: Int, with container: ModelContainer
    ) async throws -> AsyncThrowingStream<Generation, Error> {
        var limited = parameters
        limited.maxTokens = maxTokens
        guard await container.perform({ $0.model is Cohere2Model }) else {
            return ChatSession(
                container, generateParameters: limited,
                additionalContext: ["enable_thinking": false]
            ).streamDetails(to: prompt)
        }
        let tokens = await container.encode(shortPreamblePrompt(prompt))
        let events = try await container.generate(
            input: LMInput(tokens: MLXArray(tokens)), parameters: limited)
        return AsyncThrowingStream { continuation in
            let task = Task {
                for await event in events { continuation.yield(event) }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public static func clean(_ text: String) -> String {
        text.replacingOccurrences(of: responseStartMarker, with: "")
            .replacingOccurrences(of: responseEndMarker, with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
