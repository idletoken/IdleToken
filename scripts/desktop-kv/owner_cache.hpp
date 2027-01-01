// IdleToken private stdio protocol for the single-slot CUDA executables.
// Reuse the model's native state representation. No user ID, prompt, pathname
// or caller-selected cache key crosses this interface. An image is single-use.
// The adapter sends only non-repeating, process-local integer handles.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <list>
#include <sstream>
#include <string>
#include <utility>

namespace idletoken {
template<class Image>
class OwnerCache {
    using Clock = std::chrono::steady_clock;
    using Id = unsigned long long;
    struct Entry {
        Id id;
        size_t bytes;
        Image image;
        Clock::time_point parked;
    };
    std::list<Entry> items;
    Id last = 0;
    size_t held = 0;

    void drop(typename std::list<Entry>::iterator i) {
        held -= i->bytes;
        items.erase(i);
    }

    // Park order is LRU: a take removes its image, and the next handoff
    // appends a new one. Protect the incoming owner's image during capture.
    bool room(size_t needed, size_t cap, Id incoming) {
        if (needed > cap) return false;
        while (held > cap - needed || (needed && items.size() >= 8)) {
            auto it = items.begin();
            if (it != items.end() && it->id == incoming) ++it;
            if (it == items.end()) return false;
            drop(it);
        }
        return true;
    }

public:
    // A failed command invalidates the stream. The caller MUST stop the
    // process before another prompt. In particular never run on a half-restored GPU.
    template<class Measure, class Capture, class Clear, class Install>
    bool exchange(const std::string& line, Measure measure, Capture capture,
                  Clear clear, Install install) noexcept {
        try {
            std::istringstream in(line);
            std::string tag, extra;
            Id serial, take, cap, expired;
            unsigned mode;
            // 0 trim only, 1 discard live, 2 park live. 0 as take means cold.
            if (!(in >> tag >> serial >> mode >> take >> cap >> expired) || (in >> extra) ||
                tag != "ITKV1" || serial <= last || take >= serial || cap > (4ULL << 30) ||
                expired >= serial || (take && take <= expired) || mode > 2 || (!mode && take)) return false;
            last = serial;
            const auto now = Clock::now();
            while (!items.empty() && (items.front().id <= expired ||
                       now - items.front().parked >= std::chrono::seconds(300)))
                drop(items.begin());
            if (!room(0, cap, take)) room(0, cap, 0);
            if (mode == 2 && cap) {
                const size_t need = measure();
                if (need && room(need, cap, take)) {
                    try {
                        Image image{};
                        const size_t bytes = capture(image);
                        if (bytes && room(bytes, cap, take)) {
                            items.push_back({serial, bytes, std::move(image), now});
                            held += bytes;
                        }
                    } catch (const std::bad_alloc&) {
                        // Parking is optional. No partial image became visible.
                        items.clear();
                        held = 0;
                    }
                }
            }
            Id restored = 0;
            if (mode) {
                clear();
                for (auto it = items.begin(); it != items.end(); ++it) {
                    if (it->id != take) continue;
                    if (!install(it->image)) return false;
                    restored = it->id;
                    drop(it);
                    break;
                }
            }
            std::ostringstream out;
            out << "CACHE ITKV1 " << serial << ' ' << restored << ' ' << held;
            for (const auto& item : items) out << ' ' << item.id << ':' << item.bytes;
            out << '\n';
            if (!out || std::fputs(out.str().c_str(), stdout) < 0) return false;
            return std::fflush(stdout) == 0;
        } catch (...) {
            return false;
        }
    }
};
} // namespace idletoken
