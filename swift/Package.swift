// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "TinyAya",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TinyAyaMLX", targets: ["TinyAyaMLX"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "TinyAyaMLX",
            dependencies: [
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(name: "ask", dependencies: ["TinyAyaMLX"]),
        .executableTarget(
            name: "cachecheck",
            dependencies: ["TinyAyaMLX", .product(name: "MLXLMCommon", package: "mlx-swift-lm")]),
        .executableTarget(
            name: "parity",
            dependencies: [
                "TinyAyaMLX",
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]
        ),
    ]
)
