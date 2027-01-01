// Preserve every reachable alternative in a best-first Muse proposal.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::spec { class SuffixDrafter; }
namespace basalt::model { class ModelSession; }
namespace basalt::models::museglimmer {
int limit_tree(model::ModelSession&, std::int32_t*, int, std::int64_t, const std::vector<std::int64_t>&,
               const std::int32_t* lookup, int count, const spec::SuffixDrafter* history);
}

namespace idletoken {
// A copied substring can end at a delimiter even when the source text
// continues for many more tokens. Prefer the already computed tree only
// if it shares a prefix, rejects that extension, and strongly predicts a
// stop along its replacement path. A matching sibling always wins the tie.
template<class Tree>
bool ends_before_lookup(const Tree& tree, const std::int32_t* lookup, int count,
                        const std::vector<std::int64_t>& stops) {
    if (tree.n_nodes < 2 || tree.n_nodes > 32 || count < tree.n_nodes || stops.empty()) return false;
    int parent = 0;
    float prob = 1.f;
    bool diverged = false;
    for (int d = 0; d < tree.n_nodes - 1; ++d) {
        int match = -1, best = -1;
        for (int j = parent + 1; j < tree.n_nodes; ++j) {
            if (tree.parent[j] != parent || tree.depth[j] != d + 1) continue;
            if (!diverged && tree.tokens[j] == lookup[d]) match = j;
            if (best < 0 || tree.edge_p[j] > tree.edge_p[best]) best = j;
        }
        if (match >= 0) {
            parent = match;
            continue;
        }
        if (!d || best < 0) return false;
        diverged = true;
        parent = best;
        prob *= tree.edge_p[parent];
        if (!(prob > 0.5f)) return false;
        if (std::find(stops.begin(), stops.end(), tree.tokens[parent]) != stops.end()) return true;
    }
    return false;
}

// A likely branch can re-enter a passage in this request. If the source
// reaches a known stop within the remaining rows, give that exact ending
// a chance in the existing window. Never sacrifice the prefix or append
// EOS itself. The target verifies every replacement, including the stop.
template<class Tree, class Suffix>
bool complete_ending(Tree& tree, std::int32_t* drafts, int rows, std::int64_t remaining,
                     const std::vector<std::int64_t>& stops, const Suffix& history) {
    if (rows < 3 || rows > 32 || tree.n_nodes != rows || tree.parent[0] != -1 ||
        tree.depth[0] != 0 || stops.empty()) return false;
    for (int i = 1; i < rows; ++i) {
        const int p = tree.parent[i];
        if (p < 0 || p >= i || tree.depth[i] != tree.depth[p] + 1 ||
            tree.tokens[i] != drafts[i - 1]) return false;
    }
    std::int32_t path[32], tail[32];
    for (int node = rows - 2; node > 0; --node) {
        const int depth = tree.depth[node];
        if (depth < 4 || depth + 1 >= remaining) continue;
        for (int p = node; p > 0; p = tree.parent[p]) path[tree.depth[p] - 1] = tree.tokens[p];
        int match = 0;
        const int n = history.propose_after(path, depth, rows - node, tail, &match);
        if (n < 2 || n > rows - node) continue;
        int k = 0;
        while (k < n && std::find(stops.begin(), stops.end(), tail[k]) == stops.end()) ++k;
        if (k < 1 || k >= n || k > match || depth + k >= remaining) continue;
        bool covered = false;
        for (int i = node + 1; i < rows; ++i)
            if (tree.parent[i] == node && tree.tokens[i] == tail[0]) covered = true;
        if (covered) continue;
        int p = node;
        for (int j = 0; j < k; ++j) {
            const int i = rows - k + j;
            tree.tokens[i] = drafts[i - 1] = tail[j];
            tree.parent[i] = p;
            tree.depth[i] = tree.depth[p] + 1;
            tree.mask[i] = tree.mask[p] | (std::uint32_t{1} << i);
            tree.edge_p[i] = 0.f; // a lookup has no neural probability
            p = i;
        }
        return true;
    }
    return false;
}

template<class Tree>
int prune_tree(Tree& tree, std::int32_t* drafts, int rows, std::int64_t remaining,
               const std::vector<std::int64_t>& stops) {
    // A truncated offer or an appended continuation may not be a complete tree.
    if (remaining <= 0 || rows != tree.n_nodes || rows < 2 || rows > 32 ||
        tree.parent[0] != -1 || tree.depth[0] != 0) return rows;
    for (int i = 1; i < rows; ++i) {
        const int p = tree.parent[i];
        if (p < 0 || p >= i || tree.depth[i] != tree.depth[p] + 1 ||
            tree.tokens[i] != drafts[i - 1]) return rows;
    }
    // Parent indices precede children. If a parent predicts EOS, its own
    // row supplies that pick. Neither EOS nor its descendants need a row.
    int map[32] = {};
    int n = 1;
    for (int i = 1; i < rows; ++i) {
        const int p = map[tree.parent[i]];
        if (p < 0 || tree.depth[i] >= remaining ||
            std::find(stops.begin(), stops.end(), tree.tokens[i]) != stops.end()) {
            map[i] = -1;
            continue;
        }
        map[i] = n;
        if (i != n) {
            drafts[n - 1] = tree.tokens[n] = tree.tokens[i];
            tree.parent[n] = p;
            tree.depth[n] = tree.depth[i];
            tree.edge_p[n] = tree.edge_p[i];
            tree.mask[n] = tree.mask[p] | (std::uint32_t{1} << n);
        }
        ++n;
    }
    tree.n_nodes = n;
    return n;
}
} // namespace idletoken
