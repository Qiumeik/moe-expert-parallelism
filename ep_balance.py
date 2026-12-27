"""Hot experts: load imbalance, expert relocation and expert replication.

Run: OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 ep_balance.py
"""
import os

import torch
import torch.distributed as dist

from ep_bench import MoE, bench, ep_forward


class Placed:
    """Maps logical experts to physical slots. placement[slot] = logical expert."""
    def __init__(self, moe, ids, weights, placement, rank, world):
        self.top_k = moe.top_k
        self.experts = [moe.experts[e] for e in placement]
        per = len(placement) // world
        slot = {}
        for s, e in enumerate(placement):
            if e not in slot or s // per == rank:    # Prefer a local replica.
                slot[e] = s
        table = torch.tensor([slot[e] for e in range(len(moe.experts))], device=ids.device)
        self.ids, self.weights = table[ids], weights

    def route(self, x):
        return self.ids, self.weights


@torch.no_grad()
def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl')
    world, n, hidden = dist.get_world_size(), 8192, 1024

    torch.manual_seed(0)
    moe = MoE(hidden, 2048).to(device)
    torch.manual_seed(100 + rank)
    x = torch.randn(n, hidden, device=device)
    weights = torch.full((n, 2), 0.5, device=device)
    even = torch.multinomial(torch.ones(n, 8, device=device), 2)
    hot_p = torch.tensor([0.35, 0.35] + [0.05] * 6, device=device)   # Experts 0 and 1 are hot.
    hot = torch.multinomial(hot_p.expand(n, 8), 2)

    cases = [('even', even, [0, 1, 2, 3, 4, 5, 6, 7]),
             ('hot, default placement', hot, [0, 1, 2, 3, 4, 5, 6, 7]),
             ('hot, relocated', hot, [0, 2, 3, 4, 1, 5, 6, 7]),
             ('hot, replicated', hot, [0, 1, 2, 3, 4, 0, 1, 5, 6, 7])]

    for name, ids, placement in cases:
        placed = Placed(moe, ids, weights, placement, rank, world)
        out, send, recv = ep_forward(placed, x, rank, world)

        expected = torch.zeros_like(x)               # Reference without communication.
        for e, expert in enumerate(moe.experts):
            token, _ = torch.where(ids == e)
            expected.index_add_(0, token, expert(x[token]) * 0.5)
        error = (out - expected).abs().max()
        dist.all_reduce(error, dist.ReduceOp.MAX)

        total = bench(lambda: ep_forward(placed, x, rank, world), True, device)
        compute = 0.0
        for _ in range(20):
            marks = []
            ep_forward(placed, x, rank, world, marks)
            compute += (marks[3] - marks[2]) * 1000 / 20

        info = [None] * world
        dist.all_gather_object(info, (sum(recv), sum(send) - send[rank], compute))
        if rank == 0:
            print(f'\n{name}  {"PASS" if error.item() < 1e-5 else "FAIL"}  total {total:.2f} ms')
            print(f'  tasks {[i[0] for i in info]}   cross-GPU tasks {sum(i[1] for i in info)}'
                  f'   compute {[round(i[2], 1) for i in info]} ms')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
