// Compile with the pinned Basalt include directory and src/spec/draft_policy.cpp.
#include "basalt_lookup.hpp"
#include <cassert>

int main() {
    using idletoken::deepseek::lookup_rows;
    basalt::spec::DraftPolicy policy(8);
    const std::vector<std::int64_t> stops{11, 12};
    const std::int32_t tail[]{1, 2, 3, 12, 4, 5, 11};

    // With no observations the native off-card policy chooses three rows.
    const auto pick = policy.choose_window(nullptr, 0, 7, 3);
    assert(pick.lookup && pick.t == 3);
    assert(lookup_rows(policy, pick.t, 3, tail, 7, stops, 8, true) == 4);
    assert(lookup_rows(policy, 8, 3, tail, 7, stops, 8, true) == 4);
    assert(lookup_rows(policy, 5, 6, tail + 3, 4, stops, 8, false) == 1);
    // Respect native bounds, a competing neural draft, and expensive tails.
    assert(lookup_rows(policy, 8, 3, tail, 7, stops, 2, true) == 2);
    assert(lookup_rows(policy, 3, 3, tail, 3, stops, 8, true) == 3);
    assert(lookup_rows(policy, 3, 3, tail, 7, stops, 8, false) == 3);
    assert(lookup_rows(policy, 3, 3, tail, 7, {11}, 8, true) == 3);
    assert(lookup_rows(policy, 3, 3, tail, 7, {}, 8, true) == 3);
    // A lower acceptance estimate makes even the one extra row too costly.
    policy.observe(true, 3, 0, 3, 0.0);
    assert(lookup_rows(policy, 3, 3, tail, 7, stops, 8, true) == 3);
}
