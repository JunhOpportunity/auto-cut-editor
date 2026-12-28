import Foundation
import SoundAnalysis
import CoreMedia

struct Cue: Codable {
    let start: Double
    let end: Double
    let label: String
    let confidence: Double
}

struct FileResult: Codable {
    let path: String
    let cues: [Cue]
}

final class Observer: NSObject, SNResultsObserving {
    private let labels: Set<String> = ["laughter", "belly_laugh", "giggle", "speech", "shout", "yell", "gasp"]
    private let done = DispatchSemaphore(value: 0)
    private var values = [Cue]()
    private var error: Error?

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let classification = result as? SNClassificationResult else { return }
        for label in classification.classifications where labels.contains(label.identifier) && label.confidence >= 0.12 {
            values.append(Cue(start: classification.timeRange.start.seconds,
                              end: classification.timeRange.end.seconds,
                              label: label.identifier, confidence: label.confidence))
        }
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {
        self.error = error
        done.signal()
    }

    func requestDidComplete(_ request: SNRequest) { done.signal() }

    func wait() throws -> [Cue] {
        guard done.wait(timeout: .now() + 30) == .success else {
            throw NSError(domain: "AudioClassifier", code: 1)
        }
        if let error { throw error }
        return values
    }
}

do {
    // Reuse the built-in model while analyzing one file at a time.
    let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
    request.overlapFactor = 0.75
    var results = [FileResult]()
    for path in CommandLine.arguments.dropFirst() {
        let analyzer = try SNAudioFileAnalyzer(url: URL(fileURLWithPath: path))
        let observer = Observer()
        try analyzer.add(request, withObserver: observer)
        analyzer.analyze()
        results.append(FileResult(path: path, cues: try observer.wait()))
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(results))
} catch {
    FileHandle.standardError.write(Data(("Sound Analysis: " + String(describing: error) + "\n").utf8))
    exit(1)
}
