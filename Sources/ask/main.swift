import Foundation
import TinyAyaMLX

let prompt = CommandLine.arguments.dropFirst().joined(separator: " ")
let start = Date()
let container = try await TinyAya.load { fraction in
    print(String(format: "\rdownload %.0f%%", fraction * 100), terminator: "")
}
print(String(format: "\nloaded in %.1f s", Date().timeIntervalSince(start)))

var text = ""
let answerStart = Date()
for try await chunk in TinyAya.answer(prompt, with: container) {
    text += chunk
    print(chunk, terminator: "")
}
print(String(format: "\n---\nanswer in %.1f s\nclean: %@", Date().timeIntervalSince(answerStart), TinyAya.clean(text)))
