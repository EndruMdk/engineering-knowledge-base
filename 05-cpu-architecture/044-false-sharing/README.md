# False Sharing

Two threads update independent counters. How much can their placement in memory affect runtime?

This C++20 experiment compares adjacent atomic counters with counters aligned to separate 64-byte cache lines. In the saved run, the packed layout took 255.078 ms and the split layout took 66.406 ms, a time ratio of approximately 3.84. These are observations from one run on one machine.

## Core Concepts

False sharing occurs when cores access distinct objects within the same coherence block and writes cause avoidable coherence traffic. The objects can be logically independent while their cache line is shared. The original Bolosky and Scott paper also explains why attributing a precise performance cost to false sharing is difficult. [Bolosky and Scott, 1993](https://www.usenix.org/conference/sedms-iv/false-sharing-and-its-effect-shared-memory-performance)

| Access pattern | Consequence |
| --- | --- |
| Different objects, same line, at least one writer | False sharing can occur. |
| Same object, at least one writer | True sharing requires communication for the shared object. |
| Shared reads with no writes | Reads can coexist without write-induced invalidations. |

In a simplified invalidation-based model, a core needs write permission for a line before modifying its counter. A competing core's copy can become invalid even though that core only needs the other counter. Repeated writes by both cores can repeatedly transfer write permission. A frequently updated field beside a field read by other cores can also cause false sharing. Cache-to-cache communication can supply the data through the memory hierarchy. [Linux Kernel documentation](https://kernel.org/doc/html/latest/kernel-hacking/false-sharing.html)

## Memory Layout

The experiment assumes a 64-byte cache line, verified locally using Coreinfo. The program checks the actual addresses before measuring.

```mermaid
flowchart TD
    subgraph Packed
        P0["Thread A"] --> PA["Counter a"]
        P1["Thread B"] --> PB["Counter b"]
        PA --> PL["Same 64-byte line"]
        PB --> PL
    end
    subgraph Split
        S0["Thread A"] --> SA["Counter a in line X"]
        S1["Thread B"] --> SB["Counter b in line Y"]
    end
```

The relevant declarations in [benchmark.cpp](./benchmark.cpp) are

```cpp
struct alignas(64) PackedCounters {
    std::atomic<std::uint64_t> a{0};
    std::atomic<std::uint64_t> b{0};
};

struct SplitCounters {
    alignas(64) std::atomic<std::uint64_t> a{0};
    alignas(64) std::atomic<std::uint64_t> b{0};
};
```

Aligning the packed structure places its beginning on a line boundary. Aligning each split member forces their starting addresses onto distinct boundaries. Padding provides the required spacing. The runtime checks reject an unexpected layout.

For an address represented as an integer, the program computes `address / 64` using integer division. Equal values identify the same aligned 64-byte virtual-address block for these small allocations. The printed values describe layout within a process and can change between runs.

For more general code, C++ provides the implementation-defined `std::hardware_destructive_interference_size` as a recommended separation. It is a compile-time implementation value, so record the target and build configuration when using it. This small experiment explicitly uses the locally verified value of 64. [C++ working draft, hardware interference size](https://eel.is/c++draft/hardware.interference)

## What the Benchmark Does

1. Create fresh packed and split counters initialized to zero.
2. Verify the cache-line layout and that all four atomics are lock-free.
3. Create two worker threads for the packed case. Each increments its own counter 10,000,000 times.
4. Use a barrier with three participants to release both workers when the main thread is ready.
5. Measure elapsed time with `steady_clock`, wait for both workers with `join()`, and print the results.
6. Repeat with the split counters and validate all final values.

Both layouts use the same loop

```cpp
for (std::uint64_t i = 0; i < iterations; ++i) {
    counter.fetch_add(1, std::memory_order_relaxed);
}
```

Relaxed operations retain atomicity without establishing synchronization for other data. Each worker owns one counter, and the main thread reads the results after joining. Atomics keep this experiment focused on repeated atomic read-modify-write operations. Ordinary single-owner counters can also suffer false sharing, although compiler optimization can substantially change a simple ordinary increment loop. [C++ working draft, atomic ordering](https://eel.is/c++draft/atomics.order)

## Build and Run

Use a C++20-capable compiler with standard-library support for `std::barrier`. From this topic folder, with GCC available on `PATH`, run

```powershell
g++ -std=c++20 -O2 -pthread benchmark.cpp -o benchmark.exe
.\benchmark.exe
```

For the local CLion installation, the compiler directory can be added to the current PowerShell session with

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\CLion\bin\mingw\bin;" + $env:PATH
```

To preserve another run separately, use

```powershell
.\benchmark.exe | Tee-Object -FilePath result-next.txt
```

Commit source and recorded measurements. The repository ignores `*.exe` files.

## Recorded Results

The raw console output is preserved in [result.txt](./result.txt). Both variants perform 20,000,000 increments in total.

| Layout | Line index of a | Line index of b | Final a | Final b | Elapsed time |
| --- | --- | --- | --- | --- | --- |
| Packed | 9563602923 | 9563602923 | 10,000,000 | 10,000,000 | 255.078 ms |
| Split | 9563602921 | 9563602922 | 10,000,000 | 10,000,000 | 66.406 ms |

Dividing packed time by split time gives `255.078 / 66.406`, approximately **3.84**. The split layout completed the work in about 26% of the packed time in this run.

Local environment information collected during documentation

| Item | Recorded information |
| --- | --- |
| CPU | Intel Core i7-1355U, read from the local processor registry entry |
| OS | Windows, PowerShell terminal |
| Compiler available locally | CLion-bundled MinGW GCC 13.1.0 |
| Build command used in the walkthrough | `g++ -std=c++20 -O2 -pthread benchmark.cpp -o benchmark.exe` |
| Cache line | 64 bytes, confirmed by the experimenter using Coreinfo |
| Worker placement | OS-managed, no explicit affinity |

The CPU and compiler information was collected after the run. The saved console output itself contains no hardware or compiler metadata.

## Interpretation and Limitations

**Observation.** The address checks confirmed the intended layouts, all counters reached the expected values, and the split case completed faster.

**Interpretation.** The result is consistent with the packed case experiencing additional coherence contention. The layout change removes shared-line placement between the two measured counters.

**Limits of the evidence.** This is one run per layout. There is no warm-up, randomized order, single-thread control, or hardware-event measurement. Packed always runs first. CPU frequency, background load, temperature, and worker placement can affect the ratio. The measurement starts before the main thread reaches the barrier and ends after both joins, so barrier waiting and thread completion contribute to elapsed time. Thread construction occurs before the timer, but a worker may still be starting when timing begins.

Elapsed time alone cannot quantify line transfers or establish how much of the difference came from coherence. The available evidence demonstrates a layout-sensitive workload on this machine. Additional controls would strengthen the causal interpretation.

## Mitigations and Applications

Separating hot fields can reduce contention at the cost of a larger footprint. Grouping data by its owning thread or accumulating locally before merging can reduce frequent shared-memory updates. Choose based on measured access patterns and the required freshness of shared statistics. Linux documents examples involving reference counts, locks, and structure layout, as well as `perf c2c` and `pahole` for investigating contended lines and member offsets. [Linux Kernel documentation](https://kernel.org/doc/html/latest/kernel-hacking/false-sharing.html)

Candidate places to investigate include per-worker statistics, histogram bins, adjacent parallel output elements, and queue bookkeeping fields. Padding deserves measurement because increased spacing can reduce useful locality and increase memory consumption.

## Next Experiments

- Run at least ten trials per layout, alternate their order, and compare medians and spread.
- Add a single-thread control performing the same total number of increments.
- Pin workers to two physical cores of the same type, then compare with an SMT sibling pair.
- On supported native Linux hardware, use `perf c2c` to relate contended-line samples to accessed member offsets.
- Compare padding with local accumulation and a final merge in a parallel histogram.

These extensions have not been measured in the saved result.

## Key Takeaways

1. Independent variables can interact through their memory placement.
2. Coherence works at cache-line granularity, and a write can invalidate neighboring data.
3. Member alignment and structure alignment produce different layouts.
4. Relaxed atomics still participate in hardware coherence.
5. A useful benchmark preserves its raw output and states the scope of its conclusions.

## Check Your Understanding

1. Why can a write to a reference count interfere with reads of a neighboring name field?
2. Why does aligning an entire structure to 64 bytes leave adjacent members in the same line?
3. How would a single-thread control and fixed worker placement strengthen this experiment?

## References

| Source | Reading focus |
| --- | --- |
| [Linux Kernel, False Sharing](https://kernel.org/doc/html/latest/kernel-hacking/false-sharing.html) | Definition, real-world examples, detection, and mitigation tradeoffs. |
| [C++ working draft, Hardware interference size](https://eel.is/c++draft/hardware.interference) | Recommended separation and aligned atomic member example. |
| [C++ working draft, Atomic ordering](https://eel.is/c++draft/atomics.order) | Meaning of relaxed atomic operations. |
| [Bolosky and Scott, False Sharing and its Effect on Shared Memory Performance, USENIX 1993](https://www.usenix.org/conference/sedms-iv/false-sharing-and-its-effect-shared-memory-performance) | Original discussion of definitions and attribution difficulties. |
| [Microsoft Sysinternals, Coreinfo](https://learn.microsoft.com/en-us/sysinternals/downloads/coreinfo) | Inspect cache-line size and processor topology on Windows. |

## Related Topics

- [041 CPU Cache Hierarchy](../041-cpu-cache-hierarchy/) for cache organization and locality.
- [048 NUMA Architecture](../048-numa-architecture/) for the effect of topology on communication cost.
- [051 Profiling and Flame Graphs](../../06-performance-engineering/051-profiling-and-flame-graphs/) for finding performance bottlenecks.
- [052 Microbenchmarking](../../06-performance-engineering/052-microbenchmarking/) for controls and reproducibility.
- [053 Data-Oriented Design](../../06-performance-engineering/053-data-oriented-design/) for layout tradeoffs.
- [071 Memory Ordering](../../08-distributed-systems/071-memory-ordering/) for language-level ordering guarantees.
- [072 Lock-Free Data Structures](../../08-distributed-systems/072-lock-free-data-structures/) for concurrency and scalability.

[Back to CPU Architecture](../README.md)
