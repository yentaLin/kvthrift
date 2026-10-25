// Memory-pressure event logger for Phase 3 F3 (bench/phase3_f3_pressure_events.py).
//
//   tools/bin/pressure_events <out.csv>
//
// Subscribes to DispatchSource.makeMemoryPressureSource(.normal | .warning | .critical)
// and appends "t_ns,level" per event, t_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW),
// the clock behind Python's time.perf_counter_ns on macOS. level uses the event mask
// raw values (1 normal, 2 warning, 4 critical), the same numbers as
// kern.memorystatus_vm_pressure_level. The first line after the header is "t_ns,0"
// (ready). Exits when stdin reaches EOF (the parent closed it or died).
import Dispatch
import Foundation

guard CommandLine.arguments.count == 2,
      let out = FileHandle(forWritingAtPath: {
          let p = CommandLine.arguments[1]
          FileManager.default.createFile(atPath: p, contents: nil)
          return p
      }()) else {
    FileHandle.standardError.write("usage: pressure_events <out.csv>\n".data(using: .utf8)!)
    exit(2)
}

func emit(_ level: UInt) {
    let t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    out.write("\(t),\(level)\n".data(using: .utf8)!)
    try? out.synchronize()
}

out.write("t_ns,level\n".data(using: .utf8)!)
let queue = DispatchQueue(label: "pressure")
let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical],
                                                     queue: queue)
source.setEventHandler { queue.async { emit(source.data.rawValue) } }
source.resume()
queue.sync { emit(0) }

DispatchQueue.global().async {
    while FileHandle.standardInput.availableData.count > 0 {}
    exit(0)
}
dispatchMain()
