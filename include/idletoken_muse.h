#ifndef IDLETOKEN_MUSE_H
#define IDLETOKEN_MUSE_H

/* A single measured deployment, not a general-purpose smaller context tier.
 * The training window in the GGUF remains 1M. Both engines budget FP16 KV. */
#define IDLETOKEN_MUSE_ID "muse-glimmer-1.5-30b-gsq-rco"
#define IDLETOKEN_MUSE_GGUF "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
#define IDLETOKEN_MUSE_QUANT "IQ3_XXS"
#define IDLETOKEN_MUSE_SIZE 12627774976ull
#define IDLETOKEN_MUSE_SHA256 "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"
#define IDLETOKEN_MUSE_CTX 8192u
#define IDLETOKEN_MUSE_CUDA_WORKSPACE 650190976ull

#endif
