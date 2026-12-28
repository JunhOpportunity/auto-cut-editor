import Foundation
import CoreGraphics
import Vision

struct FramePose: Encodable {
    var handsAtMouth = 0
    var handsCoveringMouth = 0
    var mouthRatio: Double? = nil
    var eyeRatio: Double? = nil
    var browGap: Double? = nil
    var face = false
}

func readFrame(_ size: Int) throws -> Data? {
    var bytes = Data()
    while bytes.count < size {
        guard let next = try FileHandle.standardInput.read(upToCount: size - bytes.count),
              !next.isEmpty else {
            if bytes.isEmpty { return nil }
            throw NSError(domain: "VisualPoseIncompleteFrame", code: 1)
        }
        bytes.append(next)
    }
    return bytes
}

func bounds(_ region: VNFaceLandmarkRegion2D?) -> CGRect? {
    guard let points = region?.normalizedPoints, !points.isEmpty,
          let minX = points.map(\.x).min(), let maxX = points.map(\.x).max(),
          let minY = points.map(\.y).min(), let maxY = points.map(\.y).max()
    else { return nil }
    return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
}

func measure(_ image: CGImage, faceRequest: VNDetectFaceLandmarksRequest,
             handRequest: VNDetectHumanHandPoseRequest) throws -> FramePose {
    let handler = VNImageRequestHandler(cgImage: image, orientation: .up)
    try handler.perform([faceRequest])
    var signal = FramePose()
    guard let face = faceRequest.results?.filter({
        $0.boundingBox.width >= 0.14 && $0.boundingBox.height >= 0.19 &&
        $0.boundingBox.midX > 0.30 && $0.boundingBox.midY > 0.23
    }).max(by: {
        $0.boundingBox.width * $0.boundingBox.height < $1.boundingBox.width * $1.boundingBox.height
    }) else { return signal }

    signal.face = true
    let box = face.boundingBox
    let lips = bounds(face.landmarks?.outerLips)
    let mouth = CGPoint(x: lips?.midX ?? 0.5, y: lips?.midY ?? 0.27)
    if let inside = bounds(face.landmarks?.innerLips), let outside = lips, outside.width > 0.12 {
        signal.mouthRatio = Double(inside.height / outside.width)
    }
    if let left = bounds(face.landmarks?.leftEye), let right = bounds(face.landmarks?.rightEye),
       left.width > 0.08, right.width > 0.08 {
        signal.eyeRatio = Double((left.height / left.width + right.height / right.width) / 2)
        if let leftBrow = bounds(face.landmarks?.leftEyebrow),
           let rightBrow = bounds(face.landmarks?.rightEyebrow) {
            signal.browGap = Double(((leftBrow.midY - left.midY) + (rightBrow.midY - right.midY)) / 2)
        }
    }
    try handler.perform([handRequest])
    for hand in handRequest.results ?? [] {
        let joints = try hand.recognizedPoints(.all).values.filter { $0.confidence >= 0.34 }
        let relative = joints.map { CGPoint(
            x: ($0.location.x - box.minX) / box.width,
            y: ($0.location.y - box.minY) / box.height
        ) }
        guard relative.count >= 6 else { continue }
        let mouthHits = relative.filter {
            abs($0.x - mouth.x) <= 0.38 && abs($0.y - mouth.y) <= 0.24
        }.count
        if mouthHits >= 4 {
            signal.handsAtMouth += 1
        }
        // A cheek or hair touch stays on one side. Covering the mouth crosses
        // its horizontal center with several points in the lip-height band.
        let nearby = relative.filter {
            abs($0.x - mouth.x) <= 0.34 && abs($0.y - mouth.y) <= 0.17
        }
        let hasCenter = nearby.contains { abs($0.x - mouth.x) <= 0.13 }
        let lipHeight = nearby.filter {
            abs($0.x - mouth.x) <= 0.24 && abs($0.y - mouth.y) <= 0.105
        }
        let crossesMouth = nearby.contains { $0.x <= mouth.x - 0.10 } &&
                           nearby.contains { $0.x >= mouth.x + 0.10 }
        if nearby.count >= 5 && hasCenter && lipHeight.count >= 2 && crossesMouth {
            signal.handsCoveringMouth += 1
        }
    }
    return signal
}

do {
    guard CommandLine.arguments.count == 3,
          let width = Int(CommandLine.arguments[1]), let height = Int(CommandLine.arguments[2]),
          width > 0, height > 0, width <= 1920, height <= 1080 else {
        throw NSError(domain: "VisualPoseInvalidDimensions", code: 2)
    }
    let faceRequest = VNDetectFaceLandmarksRequest()
    let handRequest = VNDetectHumanHandPoseRequest()
    handRequest.maximumHandCount = 2
    let encoder = JSONEncoder()
    let row = width * 3
    while let data = try readFrame(row * height) {
        try autoreleasepool {
            guard let provider = CGDataProvider(data: data as CFData),
                  let image = CGImage(width: width, height: height, bitsPerComponent: 8,
                                      bitsPerPixel: 24, bytesPerRow: row,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                      provider: provider, decode: nil, shouldInterpolate: false,
                                      intent: .defaultIntent)
            else { throw NSError(domain: "VisualPoseInvalidFrame", code: 3) }
            let signal = try measure(image, faceRequest: faceRequest, handRequest: handRequest)
            var output = try encoder.encode(signal)
            output.append(10)
            try FileHandle.standardOutput.write(contentsOf: output)
        }
    }
} catch {
    FileHandle.standardError.write(Data(("VisualPose: " + String(describing: error) + "\n").utf8))
    exit(1)
}
