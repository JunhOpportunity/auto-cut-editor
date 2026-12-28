import Foundation
import ImageIO
import Vision

struct Line: Encodable {
    let text: String
    let box: [Double]
}

func read(_ size: Int) throws -> Data {
    var result = Data()
    while result.count < size {
        guard let chunk = try FileHandle.standardInput.read(upToCount: size - result.count),
              !chunk.isEmpty else { break }
        result.append(chunk)
    }
    return result
}

func write(_ lines: [String: [Line]]) throws {
    let output = try JSONEncoder().encode(lines)
    try FileHandle.standardOutput.write(contentsOf: output + Data([10]))
}

func run() throws {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.revision = VNRecognizeTextRequestRevision3
    guard try request.supportedRecognitionLanguages().contains("ko-KR") else {
        throw NSError(domain: "Vision Korean OCR unavailable", code: 1)
    }
    if CommandLine.arguments[1] == "--check" {
        print("ko-KR")
        return
    }
    request.recognitionLanguages = ["ko-KR", "en-US"]
    request.usesLanguageCorrection = false
    request.usesCPUOnly = true
    let regions = try JSONDecoder().decode(
        [String: [Double]].self, from: Data(CommandLine.arguments[1].utf8)
    )

    while true {
        let header = try read(4)
        if header.isEmpty { return }
        guard header.count == 4 else { throw CocoaError(.fileReadCorruptFile) }
        let length = header.reduce(0) { ($0 << 8) | Int($1) }
        let data = try read(length)
        guard data.count == length,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw CocoaError(.fileReadCorruptFile)
        }
        try autoreleasepool {
            var output: [String: [Line]] = [:]
            for (name, region) in regions {
                let width = Double(image.width)
                let height = Double(image.height)
                let rect = CGRect(
                    x: region[0] * width, y: region[1] * height,
                    width: (region[2] - region[0]) * width,
                    height: (region[3] - region[1]) * height
                ).integral
                guard let crop = image.cropping(to: rect) else { continue }
                try VNImageRequestHandler(cgImage: crop, options: [:]).perform([request])
                output[name] = (request.results ?? []).compactMap { observation in
                    guard let candidate = observation.topCandidates(1).first else { return nil }
                    let box = observation.boundingBox
                    return Line(text: candidate.string, box: [
                        (rect.minX + box.minX * rect.width) / width,
                        (rect.minY + (1 - box.maxY) * rect.height) / height,
                        (rect.minX + box.maxX * rect.width) / width,
                        (rect.minY + (1 - box.minY) * rect.height) / height
                    ])
                }
            }
            try write(output)
        }
    }
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("Vision OCR: \(error)\n".utf8))
    exit(1)
}
