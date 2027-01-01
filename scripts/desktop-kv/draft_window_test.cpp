// Host only. Compile with the pinned Basalt include directory.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt_tree.hpp"
#include "draft_window.hpp"
#include <cassert>

int main() {
    using idletoken::linear_rows_until;
    using idletoken::prune_tree;
    const std::vector<int64_t> stops{8, 9};
    const int32_t proposal[]{1, 2, 9, 3, 8};
    assert(linear_rows_until(6, proposal, 32, stops) == 3);
    assert(linear_rows_until(4, proposal + 2, 32, stops) == 1);
    assert(linear_rows_until(3, proposal, 32, stops) == 3);
    assert(linear_rows_until(6, proposal, 1, stops) == 1);
    assert(linear_rows_until(6, proposal, 6, std::vector<int>{}) == 6);
    assert(linear_rows_until(1, static_cast<const int*>(nullptr), 1, stops) == 1);

    // Only the target emits tokens. An earlier mismatch, EOS itself and
    // rejection of the proposed EOS must all preserve the same output.
    auto verify = [&](int rows, int left, const std::vector<int>& target) {
        std::vector<int> sent;
        for (int i = 0; i < rows && i < left; ++i) {
            const int pick = target.at(i);
            sent.push_back(pick);
            if (pick == 8 || pick == 9 || i + 1 == rows || proposal[i] != pick) break;
        }
        return sent;
    };
    for (const auto& picks : std::vector<std::vector<int>>{{1,2,9}, {1,2,7}, {1,5}, {8}}) {
        for (int left = 1; left <= 6; ++left) {
            const int rows = linear_rows_until(6, proposal, left, stops);
            assert(verify(rows, left, picks) == verify(6, left, picks));
        }
    }
    // Node 2 is EOS. Keep its sibling, nephew and a second root branch.
    using Tree = basalt::kernels::DraftTree;
    // A borrowed continuation matches through the common prefix but keeps
    // going past a probable neural ending. Don't assume node order is depth.
    using idletoken::ends_before_lookup;
    Tree ending{{0,1,4,2,9}, {-1,0,0,1,3}, {0,1,1,2,3},
                {1,3,5,11,27}, {1,.8f,.2f,.9f,.8f}, 5};
    const int32_t spill[]{1,3,4,5,6};
    const int32_t miss[]{6,3,4,5,6};
    assert(ends_before_lookup(ending, spill, 5, stops));
    assert(!ends_before_lookup(ending, spill, 4, stops));
    assert(!ends_before_lookup(ending, miss, 5, stops));
    assert(!ends_before_lookup(ending, spill, 5, {}));
    ending.edge_p[4] = .4f;
    assert(!ends_before_lookup(ending, spill, 5, stops));
    ending.edge_p[4] = .8f;
    ending.parent[2] = 1;
    ending.depth[2] = 2;
    ending.tokens[2] = 3;
    ending.mask[2] = 7;
    assert(!ends_before_lookup(ending, spill, 5, stops));
    // Re-enter an in-scope passage after a non-linear prefix. The source
    // includes EOS, so only the two tokens before it need target rows.
    struct Lookup {
        int32_t end = 9;
        int propose_after(const int32_t* prefix, size_t depth, int room,
                          int32_t* out, int* match) const {
            if (depth != 4 || room < 3 || !std::equal(prefix, prefix + 4, std::vector<int>{1,2,3,4}.begin()))
                return 0;
            *match = 4;
            out[0] = 5; out[1] = 6; out[2] = end;
            return 3;
        }
    };
    Tree passage{{0,1,7,2,3,4,7,7}, {-1,0,0,1,3,4,5,6}, {0,1,1,2,3,4,5,6},
                 {1,3,5,11,27,59,123,251}, {1,.8f,.2f,.8f,.7f,.4f,.3f,.2f}, 8};
    int32_t proposed[]{1,7,2,3,4,7,7};
    assert(!idletoken::complete_ending(passage, proposed, 8, 6, stops, Lookup{}));
    assert(!idletoken::complete_ending(passage, proposed, 8, 7, stops, Lookup{7}));
    assert(idletoken::complete_ending(passage, proposed, 8, 7, stops, Lookup{}));
    assert(proposed[5] == 5 && proposed[6] == 6 && passage.parent[6] == 5 && passage.parent[7] == 6);
    assert(passage.mask[7] == 251 && passage.depth[7] == 6);
    assert(!idletoken::complete_ending(passage, proposed, 8, 7, stops, Lookup{}));

    Tree tree{{0,1,9,2,3,4,5,8}, {-1,0,1,1,2,3,0,6}, {0,1,2,2,3,3,1,2},
              {1,3,7,11,23,43,65,193}, {1,.9f,.8f,.7f,.6f,.5f,.4f,.3f}, 8};
    int32_t ids[]{1,9,2,3,4,5,8};
    assert(prune_tree(tree, ids, 7, 9, stops) == 7 && tree.n_nodes == 8);
    tree.parent[6] = 6;
    assert(prune_tree(tree, ids, 8, 9, stops) == 8 && ids[1] == 9);
    tree.parent[6] = 0;
    assert(prune_tree(tree, ids, 8, 9, stops) == 5 && tree.n_nodes == 5);
    assert(ids[0] == 1 && ids[1] == 2 && ids[2] == 4 && ids[3] == 5);
    assert(tree.parent[3] == 2 && tree.depth[3] == 3 && tree.mask[3] == 15);
    assert(tree.tokens[4] == 5 && tree.parent[4] == 0 && tree.mask[4] == 17 && tree.edge_p[4] == .4f);
    assert(prune_tree(tree, ids, 5, 2, stops) == 3 && ids[1] == 5 && tree.mask[2] == 5);
    assert(prune_tree(tree, ids, 3, 1, stops) == 1 && tree.n_nodes == 1);
}
