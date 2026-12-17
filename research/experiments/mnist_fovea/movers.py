"""
Can better eye movements read a digit in fewer patches?

A frozen reader turns the patches seen so far into P(digit). A mover picks the next of four moves.

Readers   chmm     a CHMM fine-tuned by finetune.py (belief over its states; not told positions)
          dense    the dense network of run_fovea.py, told each patch's position
Movers    random
          greedy   the move with the largest expected drop in digit entropy, one step ahead. Needs a
                   reader that predicts the next patch, so chmm only.
          learned  a small network on the reader's state, trained by actor-critic. Its reward is the
                   rise in P(true digit) at each step, discounted, so earlier is better.
All movers obey the same rule: stay on the 7x7 grid and never go straight back.

Usage
    python movers.py greedy softmax_handbuilt          # random and greedy with that fine-tuned CHMM
    python movers.py learn chmm --model softmax_handbuilt
    python movers.py learn dense
    python movers.py animate                           # results/mover_dense.gif
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as nnf

import run_fovea as F

DISCOUNT = 0.95
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)


class CHMMReader:
    """Filtered belief over all hidden states [B, N]."""

    def __init__(self, T, R, Pi):
        self.T, self.R, self.Pi = T, R, Pi
        self.size = len(Pi)

    def _see(self, x, symbol):
        x = x.view(len(x), F.PATCH_SYMBOLS, -1)
        b = torch.zeros_like(x)
        rows = torch.arange(len(x), device=x.device)
        block = x[rows, symbol]
        b[rows, symbol] = block / block.sum(1, keepdim=True)
        self.belief = b.flatten(1)
        self.ahead = (self.T @ self.belief.T).permute(2, 0, 1)              # next state for each move [B, 4, N]

    def reset(self, pos, symbol):
        self._see(self.Pi.expand(len(symbol), -1), symbol)

    def observe(self, move, pos, symbol):
        self._see(self.ahead[torch.arange(len(move), device=move.device), move], symbol)

    def digit(self):
        p = self.belief @ self.R.T
        return p / p.sum(1, keepdim=True)

    def features(self):
        return self.belief.sqrt()

    def gain(self):
        """Expected drop in digit entropy for each move [B, 4]."""
        B = len(self.belief)
        ahead = self.ahead.reshape(B, 4, F.PATCH_SYMBOLS, -1)
        joint = torch.einsum("bmsc,dsc->bmsd", ahead, self.R.view(F.DIGITS, F.PATCH_SYMBOLS, -1))
        after = (ahead.sum(-1) * F.entropy(joint / joint.sum(-1, keepdim=True).clamp_min(1e-30))).sum(-1)
        return F.entropy(self.digit())[:, None] - after


class DenseReader:
    """A map of the symbols seen at each position [B, 49 * 16]."""

    def __init__(self, net):
        self.net, self.size = net, F.GRID ** 2 * F.PATCH_SYMBOLS

    def reset(self, pos, symbol):
        self.seen = torch.zeros(len(symbol), self.size, device=symbol.device)
        self.observe(None, pos, symbol)

    def observe(self, move, pos, symbol):
        self.seen = self.seen.clone()
        self.seen[torch.arange(len(pos), device=pos.device), pos * F.PATCH_SYMBOLS + symbol] = 1

    def digit(self):
        return self.net(self.seen).softmax(1)

    def features(self):
        return self.seen


class Mover(torch.nn.Module):
    """Move logits and a value estimate from the reader's state and its P(digit)."""

    def __init__(self, size):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(size + F.DIGITS, 256), torch.nn.ReLU(), torch.nn.Linear(256, 5))

    def forward(self, reader, p):
        out = self.net(torch.cat([reader.features(), p], 1))
        return out[:, :4], out[:, 4]


def look(reader, grid, choose, n, g):
    """Read images [B, 49] for n patches. choose(reader, p, ok, noise) -> move [B].

    Returns P(digit) [B, n, 10] and positions [B, n]."""
    dev, B = grid.device, len(grid)
    rows, steps = torch.arange(B, device=dev), F.MOVES.to(dev)
    rc = torch.full((B, 2), F.GRID // 2, device=dev)
    last = torch.full((B,), -1, device=dev)
    probs, positions = [], []
    for t in range(n):
        pos = rc[:, 0] * F.GRID + rc[:, 1]
        with torch.no_grad():
            reader.observe(last, pos, grid[rows, pos]) if t else reader.reset(pos, grid[rows, pos])
            probs.append(reader.digit())
        positions.append(pos)
        if t == n - 1:
            break
        to = rc[:, None] + steps
        ok = ((to >= 0) & (to < F.GRID)).all(-1) & ((torch.arange(4, device=dev) != (last[:, None] + 2) % 4) | (last[:, None] < 0))
        last = choose(reader, probs[-1], ok, torch.rand(B, 4, generator=g).to(dev))
        rc = to[rows, last]
    return torch.stack(probs, 1), torch.stack(positions, 1)


def random_move(reader, p, ok, noise):
    return torch.where(ok, noise, -1.0).argmax(1)


def greedy_move(reader, p, ok, noise):
    return torch.where(ok, reader.gain() + 1e-4 * noise, -1.0).argmax(1)


def learned_move(mover):
    """Samples from the mover's distribution (Gumbel trick), as in training."""
    def choose(reader, p, ok, noise):
        logits, _ = mover(reader, p)
        return torch.where(ok, logits - (-noise.clamp(1e-9, 1 - 1e-7).log()).log(), -1e9).argmax(1)
    return choose


def episode_loss(reader, mover, grid, digit, n, g):
    """Actor-critic loss over one batch of walks."""
    logp, values, entropies = [], [], []

    def choose(reader, p, ok, noise):
        logits, value = mover(reader, p)
        logits = logits.masked_fill(~ok, -1e9).log_softmax(1)
        move = (logits.detach() - (-noise.clamp(1e-9, 1 - 1e-7).log()).log()).argmax(1)
        logp.append(logits.gather(1, move[:, None])[:, 0])
        values.append(value)
        entropies.append(F.entropy(logits.exp()))
        return move

    probs, _ = look(reader, grid, choose, n, g)
    right = probs[torch.arange(len(grid), device=grid.device), :, digit]
    returns, tail = [], 0
    for r in (right[:, 1:] - right[:, :-1]).flip(1).unbind(1):
        tail = r + DISCOUNT * tail
        returns.insert(0, tail)
    returns, values = torch.stack(returns, 1), torch.stack(values, 1)
    edge = returns - values.detach()
    edge = edge / edge.std().clamp_min(1e-6)
    return -(torch.stack(logp, 1) * edge).mean() + nnf.mse_loss(values, returns) - 0.01 * torch.stack(entropies, 1).mean()


@torch.no_grad()
def score(reader, choose, split, seed, device):
    """Accuracy and mean new places by patch, and (patches, accuracy) when stopping at each confidence."""
    g, n = torch.Generator().manual_seed(seed), F.MAX_PATCHES
    P, Pos = [], []
    for grid in split[0].split(500):
        p, pos = look(reader, grid.to(device), choose, n, g)
        if not torch.isfinite(p).all():
            raise FloatingPointError("non-finite digit probabilities")
        P.append(p.cpu()), Pos.append(pos.cpu())
    P, Pos = torch.cat(P), torch.cat(Pos)
    hit = (P.argmax(-1) == split[1][:, None]).float()
    places = torch.stack([torch.zeros(len(Pos), F.GRID ** 2).scatter_(1, Pos[:, :k], 1.0).sum(1).mean() for k in range(1, n + 1)])
    stops = []
    for c in THRESHOLDS:
        sure = P.max(-1).values >= c
        at = torch.where(sure.any(1), sure.float().argmax(1), n - 1)
        stops.append((at.float().mean().item() + 1, hit.gather(1, at[:, None]).mean().item()))
    return {"accuracy": hit.mean(0).numpy(), "places": places.numpy(), "stops": np.array(stops)}


def load_chmm(name, device):
    d = np.load(os.path.join(F.OUT, f"finetune_{name}.npz"))
    T, R, Pi = (torch.tensor(d[k].astype(np.float32)) for k in ("T", "R", "Pi"))
    return CHMMReader((T / T.sum(1, keepdim=True)).to(device), (R / R.sum(0)).to(device), (Pi / Pi.sum()).to(device))


def dense_net():
    return torch.nn.Sequential(torch.nn.Linear(F.GRID ** 2 * F.PATCH_SYMBOLS, 256), torch.nn.ReLU(), torch.nn.Linear(256, F.DIGITS))


def train_dense(data, device):
    """The dense_pos control of run_fovea.py with its selected learning rate."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    net = dense_net()
    opt = torch.optim.Adam(net.parameters(), lr=F.best_lr("dense_pos"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10 * 215)
    for _ in range(10):
        for o, a, p, d in F.batches(data["train"], 256, g):
            opt.zero_grad()
            nnf.cross_entropy(net(F.dense_input(o, a, p, True)), d).backward()
            opt.step()
            sched.step()
    return DenseReader(net.requires_grad_(False).to(device))


def save(reader, mover, seed, result):
    np.savez_compressed(os.path.join(F.OUT, f"movers_{reader}_{mover}_{seed}.npz"), **result)
    a = result["accuracy"]
    print(f"{reader} {mover} seed={seed} SAVED test n=4 {a[3]:.3f} n=8 {a[7]:.3f} n=16 {a[15]:.3f} n=32 {a[31]:.3f}", flush=True)


def learn(args, data):
    reader = load_chmm(args.model, args.device) if args.reader == "chmm" else train_dense(data, args.device)
    if args.reader == "dense":
        save("dense", "random", args.seed, score(reader, random_move, data["test"], 9002, args.device))
    torch.manual_seed(args.seed)
    g, t0 = torch.Generator().manual_seed(args.seed), time.time()
    mover = Mover(reader.size).to(args.device)
    opt = torch.optim.Adam(mover.parameters(), lr=args.lr)
    val = tuple(x[:2000] for x in data["val"])
    for i in range(1, args.passes + 1):
        for idx in torch.randperm(55_000, generator=g).split(512):
            grid, digit = (x[idx].to(args.device) for x in data["train"])
            loss = episode_loss(reader, mover, grid, digit, F.MAX_PATCHES, g)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite mover loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = score(reader, learned_move(mover), val, 9001, args.device)["accuracy"]
        print(f"{args.reader} learned seed={args.seed} pass={i} val acc n=8 {a[7]:.3f} n=16 {a[15]:.3f} n=32 {a[31]:.3f} [{time.time() - t0:.0f}s]", flush=True)
    torch.save({"mover": mover.state_dict(), "net": reader.net.state_dict() if args.reader == "dense" else None},
               os.path.join(F.OUT, f"mover_{args.reader}_{args.seed}.pt"))
    save(args.reader, "learned", args.seed, score(reader, learned_move(mover), data["test"], 9002, args.device))


@torch.no_grad()
def animate():
    """The dense reader on the first test image of each digit, with random and learned moves."""
    data, _ = F.load()
    grid, digit = data["test"]
    pick = F.first_of_each(digit)
    saved = torch.load(os.path.join(F.OUT, "mover_dense_0.pt"))
    reader = DenseReader(dense_net())
    mover = Mover(reader.size)
    reader.net.load_state_dict(saved["net"])
    mover.load_state_dict(saved["mover"])
    runs = [look(reader, grid[pick], choose, F.MAX_PATCHES, torch.Generator().manual_seed(0)) for choose in (random_move, learned_move(mover))]
    F.draw_walks(runs, ("random moves", "learned moves"), pick, "Dense reader, told each patch's position.", "mover_dense", 2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("greedy")
    t.add_argument("model")
    l = sub.add_parser("learn")
    l.add_argument("reader", choices=["chmm", "dense"])
    l.add_argument("--model", default="softmax_handbuilt")
    l.add_argument("--seed", type=int, default=0)
    l.add_argument("--passes", type=int, default=6)
    l.add_argument("--lr", type=float, default=1e-3)
    for x in (t, l):
        x.add_argument("--device", default="mps")
    sub.add_parser("animate")
    args = ap.parse_args()
    if args.cmd == "animate":
        return animate()
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.45)                     # fail instead of swapping
    data, _ = F.load()
    if args.cmd == "greedy":
        reader = load_chmm(args.model, args.device)
        for name, choose in (("random", random_move), ("greedy", greedy_move)):
            save("chmm", name, 0, score(reader, choose, data["test"], 9002, args.device))
    else:
        learn(args, data)


if __name__ == "__main__":
    main()
