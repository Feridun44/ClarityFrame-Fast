// Finds people, faces and text in a folder of PNG frames with Apple's on-device Vision framework.
// usage: v4_detect INPUT_DIR OUTPUT_DIR   ->  OUTPUT_DIR/NAME.png (person mask) and OUTPUT_DIR/boxes.json
import CoreImage
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count == 3 else { fatalError("usage: v4_detect INPUT_DIR OUTPUT_DIR") }
let source = URL(fileURLWithPath: args[1]), target = URL(fileURLWithPath: args[2])
let context = CIContext()
var boxes: [String: [String: [[Double]]]] = [:]
let names = try FileManager.default.contentsOfDirectory(atPath: args[1]).filter { $0.hasSuffix(".png") }.sorted()
for name in names {
    try autoreleasepool {
        let handler = VNImageRequestHandler(url: source.appendingPathComponent(name))
        let people = VNGeneratePersonSegmentationRequest()
        people.qualityLevel = .accurate
        people.outputPixelFormat = kCVPixelFormatType_OneComponent8
        let faces = VNDetectFaceRectanglesRequest(), text = VNRecognizeTextRequest()
        text.recognitionLevel = .accurate
        try handler.perform([people, faces, text])
        // Normalised x, y, width, height with the origin at the top left, then confidence.
        func box(_ o: VNDetectedObjectObservation) -> [Double] {
            let b = o.boundingBox
            return [b.minX, 1 - b.maxY, b.width, b.height, Double(o.confidence)]
        }
        boxes[name] = ["faces": (faces.results ?? []).map(box), "text": (text.results ?? []).map(box)]
        guard let mask = people.results?.first?.pixelBuffer else { throw CocoaError(.featureUnsupported) }
        try context.writePNGRepresentation(of: CIImage(cvPixelBuffer: mask), to: target.appendingPathComponent(name),
                                           format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!)
    }
}
try JSONSerialization.data(withJSONObject: boxes, options: [.sortedKeys]).write(to: target.appendingPathComponent("boxes.json"))
