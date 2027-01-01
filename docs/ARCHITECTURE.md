# Architecture notes

## Two forward paths, one set of weights

`Transformer.forward(ids[B, T])` is a plain causal forward pass: no cache, with autograd. It is used for training and for scoring logprobs.
`Transformer.forward_paged(ids[N], positions[N], meta, kv_caches)` is the engine path. All sequences in a step are concatenated into one ragged token list of length N. `AttentionMetadata` records, for each sequence, how many new tokens it has (`query_lens`), its total cached length (`context_lens`), its physical KV blocks (`block_tables`) and where each new token's K/V is written (`slot_mapping`).

Prefill, decode and mixed batches all go through the same attention call. The new queries of a sequence are always its *last* `query_len` tokens, with a causal mask against the full context. `tests/test_model.py` checks that the paged path reproduces the dense path token for token.

## Paged KV cache

For each layer, the cache is a pair of tensors `[num_blocks, block_size, n_kv_heads, head_dim]`. `BlockManager` is a free list over block ids, and each `Sequence` owns a `block_table`. A token at position `p` lives in slot `block_table[p // bs] * bs + p % bs`.

### Prefix caching

A full block is cached under the key `(parent_block_id, token_tuple)`. That identifies its whole prefix exactly, with no hashing and no collisions, because a block id names one prefix while it is referenced. On first allocation, a sequence reuses every matching leading block, increments its refcount, and starts computing after those blocks. Only blocks that end *before* the last prompt token are shared. Every sequence therefore computes at least one token, and writes only into its own blocks, so shared blocks are immutable and no copy-on-write is needed. Sequences admitted in the same step as a block's owner still read correct values, because each layer writes all new K/V before running attention. Freeing walks a block table backwards (children before parents) and drops cache entries when a refcount reaches zero. For GRPO, a prompt of length `P` sampled `G` times costs about `P + G·(P mod block_size)` prefill tokens instead of `G·P`.

## Scheduler

Each step does two things:

1. **Decode**: every running sequence gets one new token. If the cache cannot grow, the most recently admitted sequence is preempted (its blocks are freed and it goes back to the front of the waiting queue). When it is re-admitted it is recomputed from prompt plus outputs so far.
2. **Admit**: waiting sequences are prefilled while the token budget (`max_num_batched_tokens`), sequence cap (`max_num_seqs`) and free blocks allow.

Preemption never changes results: `test_preemption_under_tiny_cache_gives_same_results` checks this.

## Kernels and dispatch

`zengine.kernels` picks Triton when `triton` imports, the tensor is on CUDA, autograd is not needed, and `ZENGINE_DISABLE_TRITON` is unset. Otherwise it uses `kernels/reference.py`. The paged decode kernel runs one program per (sequence, head) with an online softmax over KV blocks. It is used only for pure-decode steps with power-of-two `head_dim` and `block_size`.

Batches containing prompts use the reference path (SDPA per sequence) by default. `ZENGINE_TRITON_PREFILL=1` switches them to `_paged_prefill_kernel`, a flash-attention kernel with grid (sequence, head, query block). It gathers K/V page by page through the block table, applies the causal mask on absolute positions, so chunked-prefill and decode rows share the same launch, and stops each query block's KV loop at its last query row. Tile sizes are measured: on sm75, Triton generates no tensor-core code, and 32×32 tiles were fastest (64×64 spilled and ran 10× slower). Ampere+ defaults to 64×64 for head dim ≤ 64. bf16 on pre-Ampere GPUs always uses the reference.

## Tensor parallelism

| Layer | Split | Forward comm | Backward comm |
|---|---|---|---|
| q/k/v, gate/up (`ColumnParallelLinear`) | output features | none | all-reduce of input grad |
| o, down (`RowParallelLinear`) | input features | all-reduce | none |
| embeddings (`VocabParallelEmbedding`) | vocab | all-reduce | none |
| lm_head (`ColumnParallelLinear(gather_output)`) | vocab | all-gather | slice |

That comes to 2 all-reduces per layer, the Megatron pattern. The engine runs SPMD: every rank schedules identically and samples with the same seed, and since logits are all-gathered, all ranks emit identical tokens without broadcasting them. `tests/test_tensor_parallel.py` runs TP=2 on CPU/gloo and checks logits, gradients and generations against a single process.

## RLVR loop

```
train_step(examples):
  rollout   engine.generate(prompt × G)     # current weights, no sync
  verify    verify_batch(verifier, texts)   # threads; code runs in subprocesses
  advantage (r - mean_g) / (std_g + eps)
  old_lp    dense forward, no grad          # recomputed, not taken from the engine
  update    for epoch: micro-batches → clipped PG (+ k3 KL) → one optimizer step
```

Old logprobs are recomputed with the dense path rather than taken from the engine's sampling logprobs, so the importance ratio compares like with like. The kernels differ numerically, and the engine's logprobs also include temperature and top-p.

## Training memory

- **Chunked logprobs** (`chunked_token_logprobs`): the trainer needs per-token logprobs, not logits. The LM head runs over chunks of only the loss-carrying positions, and each chunk is wrapped in activation checkpointing. The fp32 `[B, T, vocab]` tensor (about 10 GB for 16 × 1K tokens at Qwen's 152K vocabulary) is never materialized.
- **Gradient checkpointing** (`model.gradient_checkpointing = True`) recomputes each decoder layer in backward.
- **LoRA** (`zengine.lora`) follows the wrapped layer's TP sharding. On column-parallel layers, A is replicated and B split, with `copy_to_parallel` summing A's gradient. On row-parallel layers, A is split and B replicated, with `all_reduce` on the partial products. The frozen base doubles as the KL reference (`disable_lora`), so no model copy is needed.
- **Dynamic sampling** (DAPO): groups with identical rewards have zero advantage and teach nothing. With `dynamic_sampling=True`, `train_step(batch, refill=iterator)` replaces them with groups from fresh prompts. Reward metrics come from the first round only, so refilling cannot inflate them.

## Verifier safety

`CodeVerifier` runs each program in a fresh subprocess with a wall-clock timeout, CPU and address-space rlimits (where the OS supports them), an isolated interpreter (`-I`) and a temporary working directory. The pass count is reported next to a random nonce that is sent over stdin and read *before* the generated code runs, so printing a fake score or exiting early earns nothing. This protects against accidents and casual reward hacking. It is **not** a security boundary: use containers or VMs for untrusted code at scale.
