"""Expert parallelism on two GPUs versus a single-GPU MoE layer.

Run: OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 ep_bench.py
"""
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """Gated MLP."""
    def __init__(self, hidden, inter):
        super().__init__()
        self.w1 = nn.Linear(hidden, inter, bias=False)   # gate
        self.w3 = nn.Linear(hidden, inter, bias=False)   # up
        self.w2 = nn.Linear(inter, hidden, bias=False)   # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """Single-GPU layer: correctness reference and speed baseline."""
    def __init__(self, hidden, inter, num_experts=8, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(hidden, inter) for _ in range(num_experts)])

    def route(self, x):
        top_scores, topk_ids = self.router(x).topk(self.top_k, dim=-1)
        return topk_ids, top_scores.softmax(dim=-1)

    def forward(self, x):
        topk_ids, topk_weights = self.route(x)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(topk_ids == e)
            if token.numel():
                out.index_add_(0, token, expert(x[token]) * topk_weights[token, slot, None])
        return out


def exchange(data, send, recv):
    received = data.new_empty((sum(recv), *data.shape[1:]))
    dist.all_to_all_single(received, data, recv, send)
    return received


def ep_forward(moe, x, rank, world, marks=None):
    """Expert-parallel forward pass. Each rank runs only the experts it owns."""
    def mark():
        if marks is not None:
            torch.cuda.synchronize()
            marks.append(time.perf_counter())

    per = len(moe.experts) // world
    mark()
    # 1. Route
    topk_ids, topk_weights = moe.route(x)
    token = torch.arange(len(x), device=x.device).repeat_interleave(moe.top_k)
    expert, weight = topk_ids.flatten(), topk_weights.flatten()
    mark()
    # 2. Dispatch: group by destination rank, then All-to-All
    dest = expert // per
    order = dest.argsort(stable=True)
    token, expert, weight = token[order], expert[order], weight[order]
    send = torch.bincount(dest, minlength=world)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    send, recv = send.tolist(), recv.tolist()
    got_x = exchange(x[token], send, recv)
    got_expert = exchange(expert, send, recv)
    mark()
    # 3. Compute with local experts
    result = torch.zeros_like(got_x)
    for i in range(per):
        rows = torch.where(got_expert == rank * per + i)[0]
        if rows.numel():
            result[rows] = moe.experts[rank * per + i](got_x[rows])
    mark()
    # 4. Combine: reverse All-to-All, then weighted sum
    back = exchange(result, recv, send)
    out = torch.zeros_like(x)
    out.index_add_(0, token, back * weight[:, None])
    mark()
    return out, send, recv


def timed(fn, n):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / n


def bench(fn, shared, device):
    """Warm up for about 1.5 s, then time about 1 s. Reports the slowest rank."""
    fn()
    t = torch.tensor([timed(fn, 5)], device=device)
    if shared:
        dist.broadcast(t, 0)                      # Ranks must run equal iterations.
    t = t.item()
    timed(fn, min(max(int(1.5 / t), 10), 3000))
    result = torch.tensor([timed(fn, min(max(int(1.0 / t), 10), 1000))], device=device)
    if shared:
        dist.all_reduce(result, dist.ReduceOp.MAX)
    return result.item() * 1000


@torch.no_grad()
def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl')
    world = dist.get_world_size()
    hidden = 1024

    for name, inter, tokens in [('A: large experts, many tokens', 2048, 16384),
                                ('B: small experts, many tokens', 256, 16384),
                                ('C: large experts, few tokens', 2048, 256)]:
        torch.manual_seed(0)
        moe = MoE(hidden, inter).to(device)
        x_all = torch.randn(tokens, hidden).to(device)
        x = x_all.chunk(world)[rank]

        out, send, recv = ep_forward(moe, x, rank, world)
        error = (out - moe(x_all).chunk(world)[rank]).abs().max()
        dist.all_reduce(error, dist.ReduceOp.MAX)

        # Baseline: GPU 0 processes every token while GPU 1 waits.
        single = bench(lambda: moe(x_all), False, device) if rank == 0 else 0.0
        dist.barrier(device_ids=[rank])
        ep = bench(lambda: ep_forward(moe, x, rank, world), True, device)

        # Per-stage timing, averaged over both ranks.
        steps = torch.zeros(4, device=device, dtype=torch.float64)
        for _ in range(20):
            marks = []
            ep_forward(moe, x, rank, world, marks)
            steps += torch.tensor([b - a for a, b in zip(marks, marks[1:])],
                                  device=device, dtype=torch.float64)
        dist.all_reduce(steps)
        steps = (steps / 20 / world * 1000).tolist()

        loads = [None] * world
        dist.all_gather_object(loads, sum(recv))
        if rank == 0:
            print(f'\n{name} (intermediate {inter}, {tokens} tokens)')
            print(f'  {"PASS" if error.item() < 1e-5 else "FAIL"}  max error = {error.item():.2e}   tasks per GPU {loads}')
            print(f'  1 GPU {single:.2f} ms   2 GPUs {ep:.2f} ms   speedup {single / ep:.2f}x')
            print('  route {:.2f}   dispatch {:.2f}   compute {:.2f}   combine {:.2f} ms'.format(*steps))
        del moe, x_all, x, out
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
