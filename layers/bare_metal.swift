// Metal with nothing on top: no Python and no MLX. overhead.py builds and runs this.
// It sends tiny jobs to the GPU, waits for them, and prints the typical time in ms.

import Foundation
import Metal

let source = """
    #include <metal_stdlib>
    kernel void tiny(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1; }
    """
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let library = try device.makeLibrary(source: source, options: nil)
let kernel = try device.makeComputePipelineState(function: library.makeFunction(name: "tiny")!)
let numbers = device.makeBuffer(length: 32 * 4, options: .storageModeShared)!
let threads = MTLSize(width: 32, height: 1, depth: 1)

for jobs in CommandLine.arguments.dropFirst().map({ Int($0)! }) {
    var times: [Double] = []
    for _ in 0..<2000 {
        let start = DispatchTime.now().uptimeNanoseconds
        let commands = queue.makeCommandBuffer()!  // a list of jobs for the GPU
        let list = commands.makeComputeCommandEncoder()!
        for _ in 0..<jobs {
            list.setComputePipelineState(kernel)
            list.setBuffer(numbers, offset: 0, index: 0)
            list.dispatchThreads(threads, threadsPerThreadgroup: threads)
        }
        list.endEncoding()
        commands.commit()  // send the list
        commands.waitUntilCompleted()
        times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
    }
    print(times.sorted()[times.count / 2])
}
