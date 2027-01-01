// Size an already selected greedy prompt lookup. No draft can end a reply:
// the target still samples every emitted token, including the last one.
#pragma once
#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace idletoken::deepseek {
inline int lookup_rows(const basalt::spec::DraftPolicy& policy, int rows, int match,
                       const std::int32_t* proposal, int count, const std::vector<std::int64_t>& stops,
                       std::int64_t available, bool lookup_only) {
    if (available < 1 || count < 1) return rows;
    const int limit = static_cast<int>(std::min<std::int64_t>(available, count + 1));
    rows = std::min(rows, limit);
    if (stops.empty()) return rows;

    // Row zero consumes the anchor. If proposal[i] is EOS, row i predicts
    // it. A match stops there and a mismatch discards everything after it.
    const auto last = proposal + std::min(count, limit);
    const auto stop = std::find_first_of(proposal, last, stops.begin(), stops.end());
    if (stop == last) return rows;
    const int end = static_cast<int>(stop - proposal) + 1;
    if (end <= rows) return end;
    if (!lookup_only) return rows;

    // The steady-state throughput policy can leave a short final round.
    // Price only the chance of matching *all* preceding drafts, and credit
    // at most one single-row round. Never grow past the proposal or budget.
    const double q = policy.lookup_rate(match);
    double reach = 1.0;
    for (int i = 1; i < end; ++i) reach *= q;
    const double extra = policy.cost_ms(end) - policy.cost_ms(rows);
    return extra < reach * policy.cost_ms(1) ? end : rows;
}
} // namespace idletoken::deepseek
