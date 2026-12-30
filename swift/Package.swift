// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "Jabr",
    platforms: [.macOS(.v13)],
    products: [
        .library(name: "Jabr", targets: ["Jabr"]),
        .executable(name: "JabrUsage", targets: ["JabrUsage"]),
    ],
    targets: [
        .target(
            name: "CJabrShim",
            path: "Sources/CJabrShim",
            publicHeadersPath: "include"
        ),
        .target(
            name: "Jabr",
            dependencies: ["CJabrShim"],
            path: "Sources/Jabr",
            linkerSettings: [
                .linkedLibrary("dl", .when(platforms: [.linux])),
            ]
        ),
        .executableTarget(
            name: "JabrUsage",
            dependencies: ["Jabr"],
            path: "examples",
            sources: ["Usage.swift"]
        ),
        .testTarget(
            name: "JabrTests",
            dependencies: ["Jabr"],
            path: "Tests/JabrTests"
        ),
    ]
)
