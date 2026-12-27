# MoE Expert Parallelism on Two GPUs

A PyTorch implementation of expert parallelism for a Mixture-of-Experts layer, tested on two Tesla T4 GPUs with NCCL. It measures when splitting experts across GPUs pays off, and how hot experts affect performance.

- With large experts, two GPUs were **1.73× faster** than one. With small experts they were **slower (0.87×)**, because communication took about 71% of the time.
- Two hot experts on the same GPU made the layer **56% slower**. Relocating one of them recovered most of the loss, and replicating both recovered all of it.

## How it works

The layer has 8 experts with top-2 routing. Each GPU owns 4 experts and half of the tokens.

1. **Route:** each GPU picks two experts per token.
2. **Dispatch:** an All-to-All sends each token to the GPU that owns its expert.
3. **Compute:** each GPU runs its own experts.
4. **Combine:** a reverse All-to-All returns the results, which are summed with the router weights.

Each (token, expert) pair is one task, so every token creates two tasks.

## Run

Requires two NVIDIA GPUs. The results below came from a Kaggle notebook with the `GPU T4 x2` accelerator.

```sh
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 ep_bench.py
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 ep_balance.py
```

## When does expert parallelism help?

Hidden size 1024, FP32. The baseline runs the whole layer and all tokens on one GPU. Each value averages about one second of repeated runs after about 1.5 seconds of warm-up, and the two-GPU time is that of the slower GPU.

| Case | Intermediate size | Tokens | 1 GPU (ms) | 2 GPUs (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| A: large experts, many tokens | 2048 | 16,384 | 121.44 | 70.34 | **1.73×** |
| B: small experts, many tokens | 256 | 16,384 | 21.11 | 24.24 | **0.87×** |
| C: large experts, few tokens | 2048 | 256 | 4.12 | 3.00 | **1.37×** |

Stage times, averaged over both GPUs:

| Case | Route (ms) | Dispatch (ms) | Compute (ms) | Combine (ms) | Dispatch + combine |
|---|---:|---:|---:|---:|---:|
| A | 0.64 | 8.61 | 50.21 | 11.05 | 28% |
| B | 0.52 | 8.54 | 6.64 | 8.86 | 71% |
| C | 0.24 | 0.78 | 1.87 | 0.36 | 35% |

Cases A and B move about the same amount of data, so their communication times are similar. Only A has enough compute per token to pay for it. Dispatch and combine include packing, reordering and waiting for the other GPU, not just the transfer.

## Hot experts and load balancing

16,384 tokens and intermediate size 2048. Routing is synthetic: experts 0 and 1 are each drawn with probability 0.35, and the other six with 0.05. By default, both hot experts are on GPU 0.

| Case | Tasks per GPU | Cross-GPU tasks | Compute per GPU (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| Even routing | 16,328 / 16,440 | 16,402 | 50.1 / 49.4 | 67.63 |
| Hot, default placement | 25,075 / 7,693 | 16,535 | 87.4 / 16.9 | **105.17** |
| Hot, one expert relocated | 16,376 / 16,392 | 16,356 | 55.3 / 51.7 | 72.25 |
| Hot, both experts replicated | 16,309 / 16,459 | 5,805 | 56.7 / 54.8 | **67.01** |

- **The slowest GPU sets the pace.** GPU 0 had 1.53× its fair share of tasks, and the total time rose by 1.56×.
- **Relocation** balances the load without extra memory, but cross-GPU traffic stays the same.
- **Replication** balances the load and cuts cross-GPU tasks by 65%, because each GPU can use its local copy. The cost is 25% more expert slots (10 instead of 8).

These are simplified, static versions of the ideas behind expert-parallel load balancing (EPLB) in vLLM and DeepSeek. There is no online load tracking or live weight migration.

## Correctness

Every case is compared with a reference computed without communication, using an absolute tolerance of 1e-5. All seven cases passed. The largest error reported by `ep_bench.py` was 2.38e-07.

## Limitations

- One run on one pair of T4 GPUs. GPU clocks were not recorded, and small differences may be noise.
- Experts run one at a time in a Python loop. Production systems use fused MoE kernels, which would lower compute time and change the balance with communication.
- For the reference check, every GPU holds all experts in memory but uses only its own in the parallel path. Memory savings were not measured.
- A token whose two experts are on the same remote GPU is sent twice.
- The recorded results came from the same code with Chinese output labels. These English versions have not been rerun.
