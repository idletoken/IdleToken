// Host-side bounds for a linear, greedy proposal. The caller has already
// selected a source. Never treat parallel alternatives in a tree as a chain.
#pragma once
#include <algorithm>
#include <cstdint>

namespace idletoken {
// 'rows' includes the anchor, 'drafts' starts immediately after it.
// Row i predicts drafts[i]. If that draft is a stop, either the target
// agrees and decoding ends, or it disagrees and the suffix is rejected.
// In both cases nothing needs to consume the proposed stop as an input.
template<class Token, class IsStop>
inline int linear_rows(int rows, const Token* drafts, std::int64_t remaining, IsStop stop) {
    if (rows <= 1 || remaining <= 0) return rows;
    if (remaining < rows) rows = static_cast<int>(remaining);
    for (int i = 0; i < rows - 1; ++i)
        if (stop(drafts[i])) return i + 1;
    return rows;
}

template<class Token, class Stops>
inline int linear_rows_until(int rows, const Token* drafts, std::int64_t remaining, const Stops& stops) {
    return linear_rows(rows, drafts, remaining, [&](Token id) {
        return std::find(stops.begin(), stops.end(), id) != stops.end();
    });
}
} // namespace idletoken
