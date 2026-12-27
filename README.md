# wolof-offline

Run Cohere Labs' [Tiny Aya Earth](https://huggingface.co/CohereLabs/tiny-aya-earth) fully offline on Mac, iPhone and iPad, in Swift, with [MLX](https://github.com/ml-explore/mlx-swift).

mlx-swift-lm 3.33.0 does not include the `cohere2` architecture. This package adds it at runtime, without modifying the library, and loads the 4-bit weights from [oxmo88/tiny-aya-earth-mlx-4bit](https://huggingface.co/oxmo88/tiny-aya-earth-mlx-4bit) (1.8 GB).

## Use

In Xcode, choose File > Add Package Dependencies, enter `https://github.com/omardoucoure/wolof-offline` and add the `TinyAyaMLX` library. It needs macOS 14 or iOS 17, and Swift 6.2.

```swift
import TinyAyaMLX

let container = try await TinyAya.load { print("download \(Int($0 * 100))%") }

var text = ""
for try await chunk in TinyAya.answer("Traduis en français : Jërëjëf ci sa ndimbal.", with: container) {
    text += chunk
}
print(TinyAya.clean(text))
```

To load another `cohere2` model with mlx-swift-lm, call `await Cohere2Registration.register()` first.

`TinyAya.answer` uses the model's own chat template. `TinyAya.stream` replaces Cohere's default preamble with a shorter one written for a French and Wolof children's app (`TinyAya.systemPreamble`).

## Check it against Python

Greedy decoding in Swift, compared with mlx-lm on the same prompt token ids:

| Case | Prompt tokens | Identical tokens before the first difference |
|---|---|---|
| Wolof, short | 383 | 40/40 |
| French, short | 378 | 37/40 |
| Long, crosses the 4,096-token sliding window | 4,874 | 40/40 |

In the French case, the two best candidates for token 38 are 0.125 nats apart. `parity` exits with 1 when any case differs, so it exits with 1 here.

MLX compiles GPU shaders, so build with `xcodebuild`. If Xcode asks for it, install the toolchain with `xcodebuild -downloadComponent MetalToolchain`.

```bash
hf download oxmo88/tiny-aya-earth-mlx-4bit --local-dir models/tiny-aya-earth-4bit
xcodebuild build -scheme parity -destination 'platform=macOS,arch=arm64' \
  -configuration Release -derivedDataPath .build/xcode -skipMacroValidation
.build/xcode/Build/Products/Release/parity \
  models/tiny-aya-earth-4bit spike/parity-reference.json
```

`spike/parity_reference.py <model folder> <output file>` regenerates the Python reference.

## Speed

iPad Air 11-inch (M3), 4-bit weights, 8 prompts:

| Preamble | Prompt tokens | First token | Decode | Peak memory |
|---|---|---|---|---|
| Cohere default (`answer`) | 386 to 408 | 1.12 to 1.20 s | 20.2 to 21.9 tok/s | 2,776 MB |
| Short (`stream`) | 114 to 139 | 0.41 to 0.50 s | 21.0 to 21.7 tok/s | 2,496 MB |

## Limits

- A native Wolof speaker graded 8 prompts blind: 5 passed. Wolof to French passed 2 of 2, French to Wolof 2 of 4, French chat 1 of 1 and Wolof chat 0 of 1. This is too small to be a benchmark.
- The speed table covers one iPad, not an iPhone.
- The `cachecheck` tool needs a LoRA adapter that is not published.

## License

| Part | License |
|---|---|
| Code in this repo | [MIT](LICENSE). The `cohere2` model code is a port of [mlx-lm](https://github.com/ml-explore/mlx-lm), copyright Apple Inc., MIT ([notice](ThirdPartyNotices.md)) |
| Model weights (not in this repo) | [CC-BY-NC 4.0](https://cohere.com/cohere-labs-cc-by-nc-license) and the [Cohere Labs Acceptable Use Policy](https://docs.cohere.com/docs/c4ai-acceptable-use-policy). Non-commercial use only |

Tiny Aya is the work of Cohere Labs: [technical report](https://arxiv.org/abs/2603.11510). This project is not affiliated with Cohere.
