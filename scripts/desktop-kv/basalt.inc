// Included in session_write.cpp in the pinned Basalt tree.
bool SessionRuntime::owner_exchange() {
    if (batch_on() || solo_busy || solo_out || bs.size() > 1 || disk.enabled() ||
        !conversations || conversations->enabled() || active_slot() != 0)
        return false;
    ckd_finish();
    BSlot* slot = !bs.empty() && bs.front().cached ? &bs.front() : nullptr;
    const auto& ids = slot ? slot->ids : live;
    const auto& images = slot ? slot->imgs : live_imgs;
    auto& marks = slot ? slot->checks : checks;
    const bool conditioned = slot ? slot->cvec : cvec_cached;
    using Image = basalt::core::SavedConversation;
    size_t running = 0, cells = 0;
    return owner_bank.exchange(line, [&]() -> size_t {
        if ((!slot && !live_ok) || (slot && slot->partial) || !images.empty() || ids.empty()) return 0;
        running = session().running_bytes();
        cells = session().cells_bytes((int64_t)ids.size());
        size_t n = running + cells + ids.size() * sizeof(int32_t);
        n += marks.capacity() * sizeof(ConvCheckpoint);
        for (const auto& c : marks) n += c.bytes();
        return n;
    }, [&](Image& image) -> size_t {
        std::string error;
        basalt::core::ConversationSegmentPool ready;
        basalt::core::ConversationSegmentPool* pool = nullptr;
        // After admission, fault in the actual destinations together. On integrated
        // CUDA, alternating fresh host allocations and GPU writes stalls each copy.
        // Only sessions with a native segment plan can use this one-shot pool.
        if (idletoken::prepare_host_pages()) {
            auto sizes = session().park_prefault_sizes((int64_t)ids.size());
            if (!sizes.empty()) {
                image.live.state_a.resize(running, uint8_t{0});
                basalt::core::ConversationPrefault pages(std::move(sizes));
                size_t remaining = cells;
                while (pages.fill_one([&](size_t bytes) {
                    if (bytes > remaining) return false;
                    remaining -= bytes;
                    return true;
                })) {}
                // Drop a partial reserve before the normal allocator retries.
                pages.close(pages.full() ? &ready : nullptr);
                pool = &ready;
            }
        }
        // ckd_finish drained the writers. Every outgoing chain is cleared
        // below, including on discrete GPUs and sessions without a segment plan.
        if (!capture(image, ids, images, {}, conditioned, error, pool)) return 0;
        image.checkpoints = std::move(marks);
        return image.bytes();
    }, [&]() {
        clear_solo_book();
        cur.clear();
        req_imgs.clear();
        conversations->clear();
        if (sfx) sfx->reset();
        for (auto& b : bs) {
            b.cached = false;
            b.end_partial();
            b.ids.clear();
            b.imgs.clear();
            b.checks.clear();
            b.sfx.reset();
        }
    }, [&](Image& image) {
        const int64_t n = (int64_t) image.live.ids.size();
        if (!running_state_fits(n, image.live.state_a.size())) return false;
        for (const auto& c : image.checkpoints)
            if (!running_state_fits((int64_t)c.ids.size(), c.state_a.size())) return false;
        if (!session().restore_cells(image.kv, n).ok() ||
            !restore_running_from(image.live.state_a, n).ok() ||
            !session().set_history(image.live.ids.data(), n).ok()) return false;
        live = std::move(image.live.ids);
        checks = std::move(image.checkpoints);
        cvec_cached = image.cvec;
        live_ok = true;
        solo_idle_wall = Clock::now();
        solo_idle_busy = busy_now();
        return true;
    });
}
