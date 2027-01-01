// Standalone, no CUDA or model files. Compile with a C++17 compiler.
#include "owner_cache.hpp"
#include <cassert>
#include <vector>

int main() {
    idletoken::OwnerCache<std::vector<int>> bank;
    int live = 10;
    auto exchange = [&](const char* command) {
        return bank.exchange(command, [] { return sizeof(int); },
            [&](auto& image) { image.push_back(live); return sizeof(int); },
            [&] { live = 0; },
            [&](auto& image) { live = image.at(0); return true; });
    };
    static_assert(sizeof(int) == 4);
    assert(exchange("ITKV1 1 2 0 8 0") && !live);
    live = 20;
    assert(exchange("ITKV1 2 2 0 8 0") && !live);
    live = 30;
    // At capacity, protect the incoming owner and evict the other.
    assert(exchange("ITKV1 3 2 1 8 0") && live == 10);
    assert(exchange("ITKV1 4 1 2 8 0") && !live);
    live = 40;
    assert(exchange("ITKV1 5 2 3 8 0") && live == 30);
    // Trim on pressure without touching the active chain.
    assert(exchange("ITKV1 6 0 0 0 0") && live == 30);
    assert(exchange("ITKV1 7 2 5 8 0") && !live);
    assert(exchange("ITKV1 8 0 0 8 7") && !live);
    assert(exchange("ITKV1 9 1 7 8 0") && !live);
    assert(!exchange("ITKV1 9 1 0 8 0")); // replay
    assert(!exchange("ITKV1 10 1 1 8 1")); // stale handle
    assert(!exchange("ITKV1 10 1 0 4294967297 0"));
    for (unsigned n = 10; n <= 18; ++n) {
        live = n;
        assert(exchange(("ITKV1 " + std::to_string(n) + " 2 0 64 0").c_str()));
    }
    assert(exchange("ITKV1 19 1 10 64 0") && !live);
    assert(exchange("ITKV1 20 1 11 64 0") && live == 11);
    assert(exchange("ITKV1 21 1 11 64 0") && !live);
}
