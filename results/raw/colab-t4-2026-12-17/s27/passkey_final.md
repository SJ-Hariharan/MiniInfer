s27 cell H passkey (E62): COMPLETE. 2fa3bc6 relaunch, stage exit 0 after 5924 s, status "0 5924s". Llama-3.1-8B-Instruct Q4_K_M,
corpus (prose) filler, 4 decoy numbers per prompt, depths 0.1/0.5/0.9, 2 seeds. Prompts sized by MiniInfer's own token count
(probe); 64K prompts 65432-65437 tokens (MiniInfer, chat template applied), 128K prompts 131022-131028; max-ctx 65600 / 131072.
llama.cpp (llama-completion, -fa on, -no-cnv, --no-display-prompt) read the same prompt text (n_filler reused per case, sha256
checked) but without the chat template: ~9 fewer tokens per prompt. KV: MiniInfer int8 = int8-absmax-token-head, llama.cpp int8 = q8_0.

engine    model                              kv    filler  dis     ctx depth   pass decoy  err
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. f16   corpus    4   65536   0.1   2/2      0    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. f16   corpus    4   65536   0.5   1/2      1    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. f16   corpus    4   65536   0.9   2/2      0    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4   65536   0.1   2/2      0    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4   65536   0.5   1/2      1    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4   65536   0.9   2/2      0    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4  131072   0.1   2/2      0    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4  131072   0.5   2/2      0    0
llamacpp  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4  131072   0.9   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. f16   corpus    4   65536   0.1   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. f16   corpus    4   65536   0.5   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. f16   corpus    4   65536   0.9   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4   65536   0.1   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4   65536   0.5   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4   65536   0.9   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4  131072   0.1   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4  131072   0.5   2/2      0    0
mininfer  Meta-Llama-3.1-8B-Instruct-Q4_K_M. int8  corpus    4  131072   0.9   2/2      0    0

Totals: MiniInfer int8 12/12, f16 6/6 (18/18). llama.cpp q8_0 11/12, f16 5/6 (16/18).
Reading: int8 KV (absmax per token-head, sink-protected) loses no retrieval accuracy against f16 on this test, at 64K and at the
model's full 128K context. llama.cpp's two misses are the SAME case (64K, depth 0.5, seed 1) with the SAME answer ("46154", a
decoy) under both f16 and q8_0 KV, so they are not a KV-quantization effect; the likely cause is the different prompt format
(no chat template). This is not evidence that MiniInfer retrieves better than llama.cpp. n = 2 seeds per cell; small.
sha256: llamacpp_8b_f16_corpus_d4.jsonl d642f0014f656f6923679fc2f67f7db4185f2ef4c3d2bf6a221324b20fa1ceeb
        llamacpp_8b_int8_corpus_d4.jsonl 20545e85813c81f153b8827838a2ece3308ed734dc84bf0319f2748250b06ff1
        mininfer_8b_f16_corpus_d4.jsonl 545dce9ee0bd12b4af8748bd5102462034902c5adf8cd99b44a809b8a4127344
        mininfer_8b_int8_corpus_d4.jsonl 8fd4edf239d3db00c3dffa1170eadd30791d93bdb9dd34d434d02ee3808e56ea
        passkey_all.jsonl d798a29b45e203eaa737c23881c08cdf63d8d9b2dfe0158844d4f8640fbf2644
Every case record (36) is transcribed in passkey_poll1.jsonl. Invalid first attempts (sizing/cap errors; llama prompt echo) are
excluded and described there.
