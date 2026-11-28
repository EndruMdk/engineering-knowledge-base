#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <thread>

struct alignas(64) PackedCounters {
    std::atomic<std::uint64_t> a{0};
    std::atomic<std::uint64_t> b{0};
};

struct SplitCounters {
    alignas(64) std::atomic<std::uint64_t> a{0};
    alignas(64) std::atomic<std::uint64_t> b{0};
};

void increment(std::atomic<std::uint64_t>& counter, std::uint64_t iterations)
{
    for (std::uint64_t i = 0; i < iterations; ++i) {
        counter.fetch_add(1, std::memory_order_relaxed);
    }
}

double measure(std::atomic<std::uint64_t>& a, std::atomic<std::uint64_t>& b, std::uint64_t iterations)
{
    std::barrier start(3);

    std::thread first([&] {
        start.arrive_and_wait();
        increment(a, iterations);
    });

    std::thread second([&] {
        start.arrive_and_wait();
        increment(b, iterations);
    });

    const auto begin = std::chrono::steady_clock::now();
    start.arrive_and_wait();
    first.join();
    second.join();
    const auto end = std::chrono::steady_clock::now();

    return std::chrono::duration<double, std::milli>(end - begin).count();
}

int main()
{
    constexpr std::uint64_t iterations = 10'000'000;
    PackedCounters packed;
    SplitCounters split;

    const auto packed_line_a = reinterpret_cast<std::uintptr_t>(&packed.a) / 64;
    const auto packed_line_b = reinterpret_cast<std::uintptr_t>(&packed.b) / 64;
    const auto split_line_a = reinterpret_cast<std::uintptr_t>(&split.a) / 64;
    const auto split_line_b = reinterpret_cast<std::uintptr_t>(&split.b) / 64;

    if (packed_line_a != packed_line_b || split_line_a == split_line_b) {
        std::cerr << "Unexpected cache line layout.\n";
        return 1;
    }

    if (!packed.a.is_lock_free() || !packed.b.is_lock_free() ||
        !split.a.is_lock_free() || !split.b.is_lock_free()) {
        std::cerr << "This experiment requires lock-free atomic counters.\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Iterations per thread: " << iterations << "\n\n";

    std::cout << "1. Packed counters (same cache line)\n";
    std::cout << "Cache line indices: " << packed_line_a << ", " << packed_line_b << '\n';
    const double packed_ms = measure(packed.a, packed.b, iterations);
    std::cout << "Counters: " << packed.a.load() << ", " << packed.b.load() << '\n';
    std::cout << "Time: " << packed_ms << " ms\n\n";

    std::cout << "2. Split counters (different cache lines)\n";
    std::cout << "Cache line indices: " << split_line_a << ", " << split_line_b << '\n';
    const double split_ms = measure(split.a, split.b, iterations);
    std::cout << "Counters: " << split.a.load() << ", " << split.b.load() << '\n';
    std::cout << "Time: " << split_ms << " ms\n\n";

    if (packed.a.load() != iterations || packed.b.load() != iterations ||
        split.a.load() != iterations || split.b.load() != iterations) {
        std::cerr << "Unexpected final counter values.\n";
        return 1;
    }

    if (split_ms > 0.0) {
        std::cout << "Packed time / split time: " << packed_ms / split_ms << "x\n";
    }
}
