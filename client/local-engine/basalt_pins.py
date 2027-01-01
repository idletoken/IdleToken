"""Basalt and hardware-port single packs: catalog SHA-256 -> (logical bytes, SHA-256 of first 64 KiB)."""

# Embedded dspark/gguf SHA-256 -> (section bytes, GGUF data_start, index SHA-256).
# Recompute only after verifying the entire section against a pinned pack header.
# The index includes the metadata, tensor directory and alignment padding.
DSPARK_INDEXES = {
    "0b53005b39b0ef643b9b75c36a3c0283a80ad12da29f258e52f437021113c011": (
        7959266880, 5263936, "b3b8c5b5743faae49a82dcc2e80a7a74fb927a4d9939572531aefccf07c4d2b8"),
}

HEADERS = {
    # V100, original Qwen4 NVFP4 with hc8 and no int8 dense/head sections.
    "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625": (
        45373384493, "749f1354fe88507ab236b571d2632345f07c43955b2250114c4bbd9e69e7b781"),
    # Qwen4-35B-A3B-NVFP4.basalt
    "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0": (
        34384266513, "648aacc446137f0c2ecb1319d69903048387f65cade09a0895d37f4b50cea92d"),
    # Qwen4-35B-A3B-STQ-4.000bpw-24GB.basalt
    "c9ae003c1aac2af2afe771a63830e9cc8651805addd3cf2baf85a521e4a517cd": (
        32537724296, "22785a1933f9d6b16ee9c3cbab5d34035728f37d684d367380d7a89e8804a72b"),
    # Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt
    "14b16ffb561d76d23ea2adb5700294f5392e88f6ac3ac967667fb97207a6457b": (
        28511192485, "4fe2ed83c92bfc9491d20cd56aba0718ab1c42548c052f342bc39e71698a8750"),
    # Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt
    "59da9b6fe58703615bb3c912536e3465d3b95000a357cabf30a267a2c9f8cfbf": (
        27504559555, "648ff3954c9017d73808a7c52fecdf31672ae420a15ed77b85b21e07b7dd3db2"),
    # Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt
    "2b43b76944a5e5f2f2403db5a8868b5981d1a39c7733f8aa27f47525dae49d87": (
        26497926593, "f9709150753cb1181699f6dfda1d14b6e9e647c5942134e310ff51a510672e5d"),
    # Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt
    "41ad456ae5041dcb445e7176f10ad5f04c5b05e569d8eaa1a2ee0eee07662985": (
        24484660676, "4081a00c01fdca612f24e17f346714a00ffea2969da93b0b4ecdef6516e4067c"),
    # Muse-Glimmer-1.5-30B-NVFP4.basalt
    "81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e": (
        19307681408, "91519d624955cef67a7a0431d8080b658108314449cabe15409aa045c2a66f76"),
    # Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt
    "fe98f7c78d2a61eb1adf5f296472741af2b61e3b7bf3ca89992d68fcf751536a": (
        16449457670, "d4acecde92db89708a95de871d648f3eb2b03857ca9de74de56f36e4019fc558"),
    # Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt
    "5331df43e820378e271b54d5f964c0a4f6859ce45cc21c9a21c9a3fdf40182ed": (
        14878690804, "f80c819b4aa09a758b354ef490955a92825db89c29faac6a38bcc8626340d81c"),
    # Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt
    "fcd33cf49ad1472da038bfe1ac203a44bf8358accbc50c67899dd73b681071ea": (
        13305826627, "cfdad90e63c991066549291cf469cec388d6d5756265d2cd914efb9b136f989a"),
    # Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt
    "6d146e1eaf01decb1660f032704699cd3129d6cff3f37e939eac5516821d038e": (
        11735059552, "ee1b4c2b273262df66c6a4f19e757bcc46c7935d8c24fb4c1ef53f5d50492d2f"),
    # DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt
    "2417c22e6485749cff27a308d6816ef6a02f1ca95412877e2110f5709846b4c3": (
        259957052610, "6aebcc117a2ac77f58b696d83b4858241979a90e0f4d097f19a048b2067b01b2"),
    # Qwen3.8-FN-NVFP4-DQ6_K.basalt
    "177f9b70c63ecd7efd17fc705ad85a8c8253d59e4f04dd10a001b556d15fad33": (
        131681979197, "cbfea6acc4ce6b07b737d00ab85522c62d4cd538f81b4c379d39b1881447408c"),
    # Qwen3.8-FN-UD-IQ2_XS.basalt
    "ae1b92ab1380088be37f2c0b9a436b4249fe93dce4a7978529d59da549bd8a8e": (
        79859347594, "953753bd7d0472e79b98bb035c8d72f826c2f4169cdf5a701b6dd45489b719b6"),
    # Qwen3.8-FN-UD-Q4_K_XL.basalt
    "1e33bd4837ec26f5771509e3f8e2ab911af4562264e6fb8e0993d6711da00c01": (
        115307561176, "1dedd3d2a1bae3ca85941ccc1c606574b43abcdbbf1c2ca8e98c5690cf329c25"),
}
