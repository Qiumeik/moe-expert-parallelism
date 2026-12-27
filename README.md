# MoE Expert Parallelism on Two GPUs

A PyTorch implementation of expert parallelism for a Mixture-of-Experts layer, tested on two Tesla T4 GPUs with NCCL. It measures when splitting experts across GPUs pays off, and how hot experts affect performance.

Results from two separate Kaggle sessions:

- With large experts, two GPUs were **1.73× to 1.81× faster** than one. With small experts there was **no reliable gain (0.87× to 1.09×)**, because communication took about 70% of the time.
- Two hot experts on the same GPU made the layer **56% to 60% slower**. Relocating one of them recovered most of the loss, and replicating both recovered all of it.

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

| Case | Intermediate size | Tokens | Session | 1 GPU (ms) | 2 GPUs (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| A: large experts, many tokens | 2048 | 16,384 | 1 | 121.44 | 70.34 | **1.73×** |
| | | | 2 | 153.34 | 84.69 | **1.81×** |
| B: small experts, many tokens | 256 | 16,384 | 1 | 21.11 | 24.24 | **0.87×** |
| | | | 2 | 27.18 | 24.95 | **1.09×** |
| C: large experts, few tokens | 2048 | 256 | 1 | 4.12 | 3.00 | **1.37×** |
| | | | 2 | 4.80 | 3.22 | **1.49×** |

Stage times, averaged over both GPUs:

| Case | Session | Route (ms) | Dispatch (ms) | Compute (ms) | Combine (ms) | Dispatch + combine |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 0.64 | 8.61 | 50.21 | 11.05 | 28% |
| A | 2 | 0.71 | 8.72 | 58.59 | 16.88 | 30% |
| B | 1 | 0.52 | 8.54 | 6.64 | 8.86 | 71% |
| B | 2 | 0.53 | 8.54 | 7.20 | 9.04 | 69% |
| C | 1 | 0.24 | 0.78 | 1.87 | 0.36 | 35% |
| C | 2 | 0.26 | 0.88 | 2.05 | 0.41 | 36% |

Cases A and B move about the same amount of data, so their dispatch times are similar. Only A has enough compute per token to pay for the communication. Dispatch and combine include packing, reordering and waiting for the other GPU, not just the transfer.

**GPU 0 was slower in session 2.** With even routing, both GPUs had almost the same number of tasks, but GPU 0 needed 64.5 ms of compute and GPU 1 needed 52.2 ms. The single-GPU baseline runs only on GPU 0, so the session 2 speedups are probably overstated. This matters most for case B, where the two-GPU time barely changed between sessions (24.24 and 24.95 ms) while the baseline moved from 21.11 to 27.18 ms. The cause was not determined, because clocks and temperature were not recorded.

## Hot experts and load balancing

16,384 tokens and intermediate size 2048. Routing is synthetic: experts 0 and 1 are each drawn with probability 0.35, and the other six with 0.05. By default, both hot experts are on GPU 0.

| Case | Tasks per GPU | Cross-GPU tasks | Compute per GPU, session 1 (ms) | Compute per GPU, session 2 (ms) | Total, session 1 (ms) | Total, session 2 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Even routing | 16,328 / 16,440 | 16,402 | 50.1 / 49.4 | 64.5 / 52.2 | 67.63 | 82.87 |
| Hot, default placement | 25,075 / 7,693 | 16,535 | 87.4 / 16.9 | 111.3 / 17.2 | **105.17** | **132.27** |
| Hot, one expert relocated | 16,376 / 16,392 | 16,356 | 55.3 / 51.7 | 68.4 / 50.6 | 72.25 | 86.66 |
| Hot, both experts replicated | 16,309 / 16,459 | 5,805 | 56.7 / 54.8 | 70.9 / 49.8 | **67.01** | **81.05** |

- **The slowest GPU sets the pace.** GPU 0 had 1.53× its fair share of tasks, and the total time rose to 1.56× and 1.60× the even-routing time.
- **Relocation** balances the load without extra memory, but cross-GPU traffic stays the same.
- **Replication** balances the load and cuts cross-GPU tasks by 65%, because each GPU can use its local copy. The cost is 25% more expert slots (10 instead of 8).

These are simplified, static versions of the ideas behind expert-parallel load balancing (EPLB) in vLLM and DeepSeek. There is no online load tracking or live weight migration.

## Correctness

Every case is compared with a reference computed without communication, using an absolute tolerance of 1e-5. All seven cases passed. The largest error reported by `ep_bench.py` was 2.38e-07.

## Limitations

- Two sessions on pairs of T4 GPUs. GPU clocks and temperature were not recorded, and small differences may be noise.
- Experts run one at a time in a Python loop. Production systems use fused MoE kernels, which would lower compute time and change the balance with communication.
- For the reference check, every GPU holds all experts in memory but uses only its own in the parallel path. Memory savings were not measured.
- A token whose two experts are on the same remote GPU is sent twice.
- Session 1 used the same code with Chinese output labels. Session 2 ran the scripts in this repository, cloned from GitHub.
