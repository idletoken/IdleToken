// Shared weight storage for DeepSeek's grouped GGUF prefill and decode.
// No token history, KV, per-user data or separate weight cache lives here.
#pragma once
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace idletoken::deepseek {
using Tier = basalt::core::ExpertTier;

inline bool file_tier(const Tier* tier) {
#if defined(__linux__)
    return tier && tier->reads_open() && !tier->peer() && !tier->frozen() &&
           !tier->route_lossy() && !basalt::core::current_device_integrated();
#else
    (void)tier;
    return false;
#endif
}

// Scope is one routed layer. The native reader owns the buffers, replacement
// policy and failure recovery. Always drain it before the tier can be reused.
class PromptReads {
    Tier* pending_ = nullptr;
    std::vector<int> active_;
    std::size_t ready_ = 0;

    bool wait(std::string& err) {
        auto* tier = pending_;
        pending_ = nullptr;
        return !tier || tier->await_reads(err);
    }

public:
    PromptReads() = default;
    PromptReads(const PromptReads&) = delete;
    PromptReads& operator=(const PromptReads&) = delete;
    ~PromptReads() {
        if (pending_) {
            std::string ignored;
            wait(ignored);
        }
    }

    // The caller already validated and deduplicated ids. A previous layer may
    // have issued early copies from slots this layer could otherwise evict.
    template<class Fence>
    bool prepare(Tier* tier, int layer, const std::vector<int>& ids, bool overlap,
                 Fence fence, std::string& err) {
        if (!file_tier(tier) || ids.size() > Tier::kMaxK) return true;
        const bool missing = std::any_of(ids.begin(), ids.end(), [&](int e) {
            const auto src = tier->locate(layer, e);
            return !src.dev && !src.pinned;
        });
        if (!missing) return true;
        if (overlap) {
            // plan_share removes the CPU jobs. Protect them as well as all GPU
            // jobs when the reader chooses RAM victims after the split.
            active_ = ids;
            return true;
        }
        if (!fence()) return false;
        Tier::Lookup lookup;
        pending_ = tier;
        return tier->lookup(layer, ids.data(), static_cast<int>(ids.size()), lookup, err) && wait(err);
    }

    // Only short tails without early copies reach the partition. Keep the
    // original order in the next-layer hint, then put pending GPU jobs last.
    bool start(Tier* tier, int layer, int experts, std::vector<int>& gpu, std::string& err) {
        if (active_.empty()) return true;
        Tier::Lookup lookup;
        pending_ = tier;
        if (!tier->lookup(layer, active_.data(), static_cast<int>(active_.size()), lookup, err)) return false;
        std::vector<std::uint8_t> reading(experts);
        for (std::size_t i = 0; i < active_.size(); ++i) reading[active_[i]] = lookup.reading[i];
        const auto split = std::stable_partition(gpu.begin(), gpu.end(), [&](int e) { return !reading[e]; });
        ready_ = static_cast<std::size_t>(split - gpu.begin());
        return split != gpu.end() || wait(err);
    }

    // Never form a launch spanning both halves. In particular, wait before
    // entering the loop body when every expert in the first launch is cold.
    bool group_limit(std::size_t first, std::size_t& limit, std::string& err) {
        if (!pending_) return true;
        if (first >= ready_) return wait(err);
        limit = ready_;
        return true;
    }
};
} // namespace idletoken::deepseek
