// Included in the single-sequence DeepSeek loop after background work joins.
if (line.rfind("ITKV1 ", 0) == 0) {
    if (slot_max > 0 || prefix_max > 0) return 1;
    std::string why;
    if (!owner_bank.exchange(line, [&]() -> size_t {
        return held.empty() && !m.tokens().empty() ? m.owner_bytes() : 0;
    }, [&](OwnerImage& image) -> size_t {
        image.n = m.pos();
        if (!m.slot_save(image.data, why)) return 0;
        return image.data.capacity();
    }, [&]() {
        held.clear();
        m.reset();
    }, [&](OwnerImage& image) {
        return m.slot_load(image.data.data(), image.data.size(), image.n, why) && m.pos() == image.n;
    })) return 1;
    continue;
}
