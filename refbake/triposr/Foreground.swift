import Foundation
import Vision
import CoreImage
import ImageIO

@available(macOS 14.0, *)
func extract(_ url: URL, to target: URL) throws {
    let source = VNImageRequestHandler(url: url,options: [:])
    let request = VNGenerateForegroundInstanceMaskRequest()
    try source.perform([request])
    guard let mask = request.results?.first, !mask.allInstances.isEmpty else {throw NSError(domain: "empty",code: 1)}
    let buffer = try mask.generateScaledMaskForImage(forInstances: mask.allInstances,from: source)
    let img = CIImage(cvPixelBuffer: buffer)
    let ctx = CIContext(options: [.workingColorSpace: NSNull()])
    try ctx.writePNGRepresentation(of: img,to: target,format: .L8,colorSpace: CGColorSpaceCreateDeviceGray(),options: [:])
}
if #available(macOS 14.0,*),CommandLine.arguments.count == 3 {
    do {
        try extract(URL(fileURLWithPath: CommandLine.arguments[1]), to: URL(fileURLWithPath: CommandLine.arguments[2]))
    } catch {
        FileHandle.standardError.write(Data(String(describing: error).utf8))
        exit(2)
    }
} else {
    exit(1)
}
