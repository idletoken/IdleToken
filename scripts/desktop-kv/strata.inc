// Included in the main Strata (Qwen4 GGUF / Flash Next) single-slot loop.
if (line.rfind("ITKV1 ", 0) == 0) {
    if (!stages.empty() || multi_gpu || o.batch > 0 || o.prompt_cache <= 0 ||
        conversations.enabled() || spill.enabled() || nan_flush) return 1;
    strata::core::conversation_checkpoint_join(nullptr);
    strata::core::conversation_park_join();
    std::string why;
    if (!ver.wait_commit(why) || cudaDeviceSynchronize() != cudaSuccess) return 1;
    const auto* draft = use_mtp ? &mtp.kv_state() : nullptr;
#ifdef STRATA_WITH_LOOP
    const strata::core::ConversationView view{live, live_imgs, checks, cvec_cached, loop_key_cached};
#else
    const strata::core::ConversationView view{live, live_imgs, checks, cvec_cached};
#endif
    using Image = strata::core::SavedConversation;
    if (!owner_bank.exchange(line, [&]() -> size_t {
        size_t bytes = 0;
        if (!live_ok || live.empty() || !live_imgs.empty() ||
            !strata::core::conversation_snapshot_bytes(view, ss, g, draft, bytes, why)) return 0;
        return bytes;
    }, [&](Image& image) -> size_t {
        // Admission above validated the complete chain. view references checks,
        // so swapping leaves its copy list empty. Strata joins and transfers
        // the departing checkpoints exactly once via its native moved list.
        std::vector<ConvCheckpoint> moved;
        moved.swap(checks);
        if (!strata::core::conversation_snapshot_save(image, view, ss, g, draft, why,
                                                       {}, nullptr, nullptr, &moved, true)) return 0;
        strata::core::conversation_park_join();
        return image.bytes();
    }, [&]() {
        strata::core::conversation_park_join();
        conversations.take_reuse();
        conversations.clear();
        live_ok = false;
        live.clear();
        live_imgs.clear();
        checks.clear();
        if (any_shared_kv()) truncate_main_shared_kv(0, nullptr);
    }, [&](Image& image) {
        const int64_t n = (int64_t) image.live.ids.size();
        if (!kvg_ensure(n + 256, adapt_quiesce)) return false;
        if (any_shared_kv()) {
            const int64_t ps = shared_kv_page_size();
            if (!evict_idle_shared_kv((n + ps - 1) / ps, -1, -1, true, false)) return false;
        }
        if (strata::core::conversation_snapshot_restore(image, ss, g, draft, why) !=
                strata::core::ConversationRestore::restored) return false;
        live = std::move(image.live.ids);
        checks = std::move(image.checkpoints);
        for (const auto& c : checks) check_clock = std::max(check_clock, c.used);
        cvec_cached = image.cvec;
#ifdef STRATA_WITH_LOOP
        loop_key_cached = image.loop_key;
#endif
        live_ok = true;
        return true;
    })) return 1;
    continue;
}
