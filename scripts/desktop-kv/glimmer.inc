// Included in GlimmerEngine::Impl. Save only the valid target and draft
// rows. Rotating windows can wrap, and speculative rows past n are private
// scratch. Their bytes must not be part of another restored conversation.
struct OwnerImage {
    std::vector<int32_t> ids;
    std::vector<uint8_t> data;
    int64_t oldest, draft_oldest, draft_start;
};
idletoken::OwnerCache<OwnerImage> owner_bank;

template<class Copy>
size_t owner_rows(size_t n, int64_t oldest, int64_t draft_start, Copy copy) {
    auto& w = ws[0];
    size_t bytes = 0;
    auto rows = [&](void* raw, size_t stride, size_t cap, size_t first) {
        if (!raw || !cap || !stride || (first < n && n - first > cap))
            throw std::runtime_error("invalid KV layout");
        while (first < n) {
            const size_t at = first % cap;
            const size_t count = std::min(n - first, cap - at);
            copy(static_cast<uint8_t*>(raw) + at * stride, bytes, count * stride);
            first += count;
            bytes += count * stride;
        }
    };
    const auto& cfg = model.cfg;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const bool full = cfg.sw_pattern[l] == 0;
        const KvMode mode = full ? global_kv_mode : swa_kv_mode;
        const size_t stride = kv_row_bytes_for_mode(mode, cfg.n_kv, cfg.head_dim);
        const size_t cap = full ? max_ctx : target_swa_alloc_cap;
        const size_t start = full ? 0 : oldest;
        if (mode == KvMode::Fp16) {
            rows(w.cache_k[l], stride, cap, start);
            rows(w.cache_v[l], stride, cap, start);
        } else {
            rows(w.cache_k8[l], stride, cap, start);
            rows(w.cache_v8[l], stride, cap, start);
        }
    }
    const auto& dc = model.df_cfg;
    if (dc.enabled) {
        const size_t stride = static_cast<size_t>(dc.n_kv) * dc.head_dim * sizeof(__half);
        for (int l = 0; l < dc.n_layers; ++l) {
            rows(w.df_cache_k[l], stride, draft_kv_alloc_cap, draft_start);
            rows(w.df_cache_v[l], stride, draft_kv_alloc_cap, draft_start);
        }
    }
    return bytes;
}

bool owner_exchange(const std::string& line) {
    if (model.num_gpus != 1 || paged_batch_active || cudaSetDevice(0) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) return false;
    const size_t n = cached_prompt.size();
    const int64_t draft_start = std::max(draft_kv_oldest, draft_kv_valid_from);
    size_t bytes = 0;
    return owner_bank.exchange(line, [&]() -> size_t {
        if (kv_corrupted || !n || n != static_cast<size_t>(kv_valid_end)) return 0;
        bytes = owner_rows(n, target_swa_oldest, draft_start, [](uint8_t*, size_t, size_t) {});
        return bytes + n * sizeof(int32_t);
    }, [&](OwnerImage& image) -> size_t {
        image.ids = cached_prompt;
        image.oldest = target_swa_oldest;
        image.draft_oldest = draft_kv_oldest;
        image.draft_start = draft_kv_valid_from;
        image.data.resize(bytes);
        owner_rows(n, target_swa_oldest, draft_start, [&](uint8_t* p, size_t off, size_t len) {
            GLIMMER_CUDA_CHECK(cudaMemcpy(image.data.data() + off, p, len, cudaMemcpyDefault));
        });
        return image.data.capacity() + image.ids.capacity() * sizeof(int32_t);
    }, [&]() {
        invalidate_cache();
    }, [&](OwnerImage& image) {
        const size_t size = image.ids.size();
        ensure_kv_mapped(static_cast<int>(size));
        const size_t copied = owner_rows(size, image.oldest, std::max(image.draft_oldest, image.draft_start),
            [&](uint8_t* p, size_t off, size_t len) {
                if (off + len > image.data.size()) throw std::runtime_error("invalid KV image");
                GLIMMER_CUDA_CHECK(cudaMemcpy(p, image.data.data() + off, len, cudaMemcpyDefault));
            });
        if (copied != image.data.size() || cudaDeviceSynchronize() != cudaSuccess) return false;
        target_swa_oldest = image.oldest;
        draft_kv_oldest = image.draft_oldest;
        draft_kv_valid_from = image.draft_start;
        cached_prompt = std::move(image.ids);
        kv_valid_end = static_cast<int>(size);
        kv_corrupted = false;
        return true;
    });
}
