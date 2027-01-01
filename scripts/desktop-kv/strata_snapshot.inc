// Included in conversation_snapshot_save after admission, before the first
// K/V transfer. An owner switch always captures fresh rows, including draft.
#if defined(__linux__)
if (owner_snapshot) {
    int device = 0, integrated = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess)
        return fail(error, "cannot query the snapshot device");
    if (integrated) {
        for (size_t j = 0; j < captured.kv.size(); ++j) {
            const bool index = j < layers;
            const auto& state = index ? owned(ss, j) : *draft;
            std::array<uint64_t, 5> parts{};
            if (!conversation_kv_part_sizes(state, g, upto, index, parts, error)) return false;
            auto& layer = captured.kv[j];
            layer.k.resize(parts[0]);
            layer.v.resize(parts[1]);
            layer.k_scale.resize(parts[2]);
            layer.v_scale.resize(parts[3]);
            layer.pooled.resize(parts[4]);
        }
    }
}
#endif
