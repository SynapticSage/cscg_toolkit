"""
Compute and training time of each reader and mover in movers.py.

FLOPs come from torch's FlopCounterMode: matrix products only, counted as implemented (so the CHMM's
mostly-zero belief is charged as a dense input). Indexing, softmax, normalising the CHMM's table and
optimizer updates are not counted. Times are measured per update and multiplied by the number of
updates, so run this on an idle machine.

    python cost.py flops      # any time
    python cost.py time       # idle machine only; adds seconds on cpu and mps
"""

import json
import os
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

import finetune as Q
import movers as M
import run_fovea as F
import tracking

FILE = os.path.join(F.OUT, "costs.json")
READER_UPDATES = {"chmm": 10 * 215, "gru": 30 * 215, "dense": 10 * 215, "patch": 10 * 215, "belief": 10 * 215, "patch_belief": 10 * 215}
MOVER_UPDATES = 10 * 108
NEEDS_CHMM = ("belief", "patch_belief")


def jobs(name, data, device):
    """One training update of the reader, one of its mover, and reading 500 images, as functions."""
    g = torch.Generator().manual_seed(0)
    grid, digit, pixels = (x[:512].to(device) for x in data["train"])
    reader = M.make_reader(name, "em_handbuilt", device)
    mover = M.Mover(reader.size).to(device)
    mover_opt = torch.optim.Adam(mover.parameters(), lr=1e-3)
    reader_opt = None if reader.net is None else torch.optim.Adam(reader.net.parameters(), lr=1e-3)
    obs, moves, pos = F.walk(data["train"][0][:256], 16, g)                 # walks average 16.5 patches

    def train_reader():
        if name == "chmm":                                                  # EM: one batch of expected counts
            Q.gradients(chmm, obs.to(device), moves.to(device), digit[:256])
            return
        reader_opt.zero_grad()
        if name == "dense":
            loss = torch.nn.functional.cross_entropy(reader.net(F.dense_input(obs, moves, pos, True).to(device)), digit[:256])
        else:
            p, _ = M.look(reader, grid[:256], M.random_move, F.MAX_PATCHES, g, pixels[:256], grad=True)
            loss = -p[torch.arange(256, device=device), :, digit[:256]].clamp_min(1e-12).log().mean()
        loss.backward()
        reader_opt.step()

    def train_mover():
        mover_opt.zero_grad()
        M.episode_loss(reader, mover, grid, digit, F.MAX_PATCHES, g, pixels).backward()
        mover_opt.step()

    def read(choose):
        def run():
            with torch.no_grad():
                M.look(reader, grid[:500], choose, F.MAX_PATCHES, g, pixels[:500])
        return run

    if name == "chmm":
        chmm = (reader.T, reader.R.flatten(1), reader.Pi.flatten())
    out = {"train_reader": train_reader, "train_mover": train_mover, "read": read(M.learned_move(mover))}
    if name == "chmm":
        out["read_greedy"] = read(M.greedy_move)
    count = sum(p.numel() for p in reader.net.parameters()) if reader.net is not None else sum(p.numel() for p in chmm)
    return out, count, sum(p.numel() for p in mover.parameters())


def flops(data):
    table = {}
    for name in M.READERS:
        todo, reader_size, mover_size = jobs(name, data, "cpu")
        row = {"reader_parameters": reader_size, "mover_parameters": mover_size}
        for k, f in todo.items():
            with FlopCounterMode(display=False) as c:
                f()
            row[k] = c.get_total_flops()
        table[name] = {"reader_parameters": reader_size, "mover_parameters": mover_size,
                       "flops_per_patch": row["read"] / 500 / F.MAX_PATCHES,
                       "train_reader_flops": row["train_reader"] * READER_UPDATES[name], "train_mover_flops": row["train_mover"] * MOVER_UPDATES}
        if name == "chmm":
            table[name]["flops_per_patch_greedy"] = row["read_greedy"] / 500 / F.MAX_PATCHES
    for name in NEEDS_CHMM:
        table[name]["train_chmm_first_flops"] = table["chmm"]["train_reader_flops"]
    return table


def seconds(f, device, repeats=8):
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    f(), f(), sync()                                                        # warm up
    t = time.perf_counter()
    for _ in range(repeats):
        f()
    sync()
    return (time.perf_counter() - t) / repeats


def timing(data, table):
    if os.getloadavg()[0] > 6:
        print(f"WARNING: load average is {os.getloadavg()[0]:.0f}; times will be too long", flush=True)
    for device in ("cpu", "mps"):
        for name in M.READERS:
            todo, _, _ = jobs(name, data, device)
            table[name][f"{device}_reader_minutes"] = seconds(todo["train_reader"], device) * READER_UPDATES[name] / 60
            table[name][f"{device}_mover_minutes"] = seconds(todo["train_mover"], device) * MOVER_UPDATES / 60
            table[name][f"{device}_ms_per_image"] = seconds(todo["read"], device) * 2          # 500 images, 32 patches each
            print(device, name, {k: round(v, 3) for k, v in table[name].items() if k.startswith(device)}, flush=True)
    return table


def main():
    data = M.load_data()
    if sys.argv[1] == "flops":
        table = flops(data)
    else:
        torch.mps.set_per_process_memory_fraction(0.45)
        with open(FILE) as f:
            table = timing(data, json.load(f))
    with open(FILE, "w") as f:
        json.dump(table, f, indent=2)
    tracking.attach(tracking.study(*F.ABOUT, *M.STUDY), FILE, __file__)
    for k, v in table.items():
        print(k, {a: f"{b:.3g}" for a, b in v.items()})


if __name__ == "__main__":
    main()
