import Foundation
import MLXLMCommon
import TinyAyaMLX

struct Case: Decodable {
    let prompt: String
    let expected: String
}

let arguments = CommandLine.arguments
let container = try await TinyAya.load(directory: URL(filePath: arguments[1]))
let adapter = try LoRAContainer.from(directory: URL(filePath: arguments[2]))
try await container.perform { context in try adapter.load(into: context.model) }
let cases = try String(contentsOf: URL(filePath: arguments[3]), encoding: .utf8).split(separator: "\n").map { try JSONDecoder().decode(Case.self, from: Data($0.utf8)) }
let bias = Float(arguments[4])!
let options = (1...13).map(String.init)
let bonus = options.map { $0 == "13" ? 0 : bias }

let cached = TinyAyaPromptCache()
try await cached.warm(cases[0].prompt, with: container)
var same = 0
for item in cases {
    let reply = try await cached.choose(item.prompt, among: options, bonus: bonus, with: container)
    if reply.text == item.expected { same += 1 } else { print("DIFF python \(item.expected) swift \(reply.text)") }
}
print("same \(same)/\(cases.count)")
