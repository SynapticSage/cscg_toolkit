"""python -m pytest test_run_fovea.py"""

import jax.numpy as jnp
import numpy as np
import torch

import finetune
import movers
import run_fovea as R
from chmm_jax.core import _em_step
from chmm_jax.pytorch_bridge import TorchCHMM


def _model_and_data(B=6, n=15):
    g = torch.Generator().manual_seed(0)
    m = TorchCHMM(5 * 4, 3, n_observations=5, seed=0)
    return m, torch.randint(0, 5, (B, n), generator=g), torch.randint(0, 3, (B, n - 1), generator=g)


def test_forward_matches_toolkit():
    """Same log-likelihood and same gradients as TorchCHMM.forward_batch."""
    m, obs, acts = _model_and_data()
    ref = m.forward_batch(obs, acts)[0]
    ref.sum().backward()
    grads = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    ll = R.forward(m.transition_matrix(), m.Pi_x, obs, acts, 5)[0]
    ll.sum().backward()
    assert torch.allclose(ll, ref, atol=1e-4)
    for p, want in zip(m.parameters(), grads):
        assert torch.allclose(p.grad, want, atol=1e-4)


def test_em_step_matches_toolkit():
    m, obs, acts = _model_and_data(B=1, n=200)
    T, _ = R.em_step(m.transition_matrix().detach(), m.Pi_x.detach(), [(obs, acts)], 2e-3, 5)
    chmm = m.chmm._replace(pseudocount=2e-3)
    want = _em_step(chmm, jnp.array(obs[0].numpy()), jnp.array(acts[0].numpy())).T
    assert np.allclose(T.numpy(), np.array(want), atol=1e-4)


def test_walk_reads_the_grid_it_moves_over():
    """Each image's grid holds its own positions, so symbols must equal integrated moves."""
    grid = torch.arange(49).expand(500, 49)
    obs, moves, pos = R.walk(grid, 32, torch.Generator().manual_seed(0))
    step = torch.tensor([1, 7, -1, -7])
    assert torch.equal(obs, pos) and (obs[:, 0] == 24).all()
    assert torch.equal(obs[:, 1:] - obs[:, :-1], step[moves])
    row, col = pos // 7, pos % 7
    assert ((row[:, 1:] - row[:, :-1]).abs() + (col[:, 1:] - col[:, :-1]).abs() == 1).all()   # no wrapping
    assert (moves[:, 1:] != (moves[:, :-1] + 2) % 4).all()                                      # no reversal


def test_digit_probs_match_sequence_likelihoods():
    """P(digit | patches) by readout equals the ratio of joint likelihoods, at every length."""
    C = 3
    m = TorchCHMM(R.SYMBOLS * C, R.ACTIONS, n_observations=R.SYMBOLS, seed=1)
    T, Pi = m.transition_matrix().detach(), m.Pi_x.detach()
    obs, moves, _ = R.walk(torch.randint(0, R.PATCH_SYMBOLS, (4, 49)), 6, torch.Generator().manual_seed(0))
    p = R.digit_probs(T, Pi, obs, moves)
    for n in (1, 6):
        joint = torch.stack([R.forward(T, Pi, *R.with_digit(obs[:, :n], moves[:, :n - 1], torch.full((4,), d)), R.SYMBOLS)[0]
                             for d in range(10)], 1)
        assert torch.allclose(p[:, n - 1], joint.softmax(1), atol=1e-5)


def test_handbuilt_is_a_chmm(monkeypatch):
    """Its shortcut gives the same digit beliefs as running the full transition table through the
    CHMM forward pass, on a small 3x3 grid with 4 symbols and 2 digits."""
    for name, value in {"GRID": 3, "PATCH_SYMBOLS": 4, "DIGITS": 2, "SYMBOLS": 6}.items():
        monkeypatch.setattr(R, name, value)
    g = torch.Generator().manual_seed(0)
    grid, digit = torch.randint(0, 4, (50, 9), generator=g), torch.randint(0, 2, (50,), generator=g)
    table = R.handbuilt_table((grid, digit))
    C = 9 * 2                                               # clone = 2 * position + digit
    T, Pi = torch.zeros(R.ACTIONS, 6 * C, 6 * C), torch.zeros(6 * C)
    for d in range(2):
        for s in range(4):
            Pi[s * C + 2 * 4 + d] = table[4, d, s] / 2      # starts at the centre
            for p in range(9):
                T[R.READ, (4 + d) * C, s * C + 2 * p + d] = 1
                for a, (dr, dc) in enumerate(R.MOVES.tolist()):
                    r, c = p // 3 + dr, p % 3 + dc
                    if 0 <= r < 3 and 0 <= c < 3:
                        for s2 in range(4):
                            T[a, s2 * C + 2 * (3 * r + c) + d, s * C + 2 * p + d] = table[3 * r + c, d, s2]
    for chosen in (False, True):
        probs, pos = R.foveate(table, grid, chosen, False, g, n=8)
        step = pos[:, 1:] - pos[:, :-1]
        moves = torch.stack([(step == v) for v in (1, 3, -1, -3)], -1).long().argmax(-1)
        assert torch.allclose(R.digit_probs(T, Pi, grid.gather(1, pos), moves), probs, atol=1e-4)


def test_finetune_start_and_gradients(monkeypatch):
    """With every state kept and no leak, the compact start gives the hand-built model's beliefs.
    Chunked gradients in free coordinates equal those of the full model with digit symbols."""
    for name, value in {"GRID": 3, "PATCH_SYMBOLS": 4, "DIGITS": 2, "SYMBOLS": 6}.items():
        monkeypatch.setattr(R, name, value)
    monkeypatch.setattr(finetune, "CHUNK", 7)
    g = torch.Generator().manual_seed(0)
    grid, digit = torch.randint(0, 4, (50, 9), generator=g), torch.randint(0, 2, (50,), generator=g)
    table = R.handbuilt_table((grid, digit))
    obs, moves, pos = R.walk(grid, 8, g)
    T, Rd, Pi = finetune.handbuilt(table, 18, 0.0, torch.ones(9))
    _, belief = R.forward(T, Pi, obs, moves, 4)
    p = torch.einsum("dbnc,bnc->bnd", Rd.view(2, 4, 18)[:, obs], belief)
    assert torch.allclose(p, R.foveate_fixed(table, obs, pos), atol=1e-4)

    T, Rd, Pi = finetune.handbuilt(table, 10, 0.1, torch.ones(9))            # trimmed and leaky
    full, C = torch.zeros(R.ACTIONS, 60, 60), 10
    full[:4, :40, :40], full[R.READ, 40::C, :40] = T, Rd
    full, full_pi = full.requires_grad_(), torch.cat([Pi, torch.zeros(20)]).requires_grad_()
    want = R.forward(full, full_pi, *R.with_digit(obs, moves, digit), 6)[0].sum()
    want.backward()
    ll, (gT, gR, gPi) = finetune.gradients((T, Rd, Pi), obs, moves, digit)
    assert abs(ll - want.item()) < 1e-2
    assert torch.allclose(gT, full.grad[:4, :40, :40], rtol=1e-3, atol=1e-3)
    assert torch.allclose(gR, full.grad[R.READ, 40::C, :40], rtol=1e-3, atol=1e-3)
    assert torch.allclose(gPi, full_pi.grad[:40], rtol=1e-3, atol=1e-3)

    _, (gT, gR, _) = finetune.gradients((T, Rd, Pi), obs[:, :1], moves[:, :0], digit)     # a one-patch walk
    assert (gT == 0).all() and (gR != 0).any()


def test_movers_match_handbuilt_rule(monkeypatch):
    """On an exact hand-built CHMM, the general greedy mover and belief update give the same walks
    and digit beliefs as run_fovea.foveate, which computes them from the (position, digit) table."""
    for name, value in {"GRID": 3, "PATCH_SYMBOLS": 4, "DIGITS": 2, "SYMBOLS": 6}.items():
        monkeypatch.setattr(R, name, value)
    g = torch.Generator().manual_seed(0)
    grid, digit = torch.randint(0, 4, (50, 9), generator=g), torch.randint(0, 2, (50,), generator=g)
    table = R.handbuilt_table((grid, digit))
    reader = movers.CHMMReader(*finetune.handbuilt(table, 18, 0.0, torch.ones(9)))
    for chosen, choose in ((False, movers.random_move), (True, movers.greedy_move)):
        want, want_pos = R.foveate(table, grid, chosen, False, torch.Generator().manual_seed(1), n=8)
        p, pos = movers.look(reader, grid, choose, 8, torch.Generator().manual_seed(1))
        assert torch.equal(pos, want_pos)
        assert torch.allclose(p, want, atol=1e-4)


def test_mover_learns_where_the_digit_is(monkeypatch):
    """Only the place right of the centre tells the digit; the learned mover must go there first."""
    for name, value in {"GRID": 3, "PATCH_SYMBOLS": 4, "DIGITS": 2, "SYMBOLS": 6}.items():
        monkeypatch.setattr(R, name, value)
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    grid, digit = torch.randint(0, 4, (2000, 9), generator=g), torch.randint(0, 2, (2000,), generator=g)
    grid[:, 5] = digit
    reader = movers.CHMMReader(*finetune.handbuilt(R.handbuilt_table((grid, digit)), 18, 0.0, torch.ones(9)))
    mover = movers.Mover(reader.size)
    opt = torch.optim.Adam(mover.parameters(), lr=3e-3)
    for _ in range(150):
        idx = torch.randint(0, 2000, (256,), generator=g)
        loss = movers.episode_loss(reader, mover, grid[idx], digit[idx], 5, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        _, pos = movers.look(reader, grid, movers.learned_move(mover), 2, g)
    assert (pos[:, 1] == 5).float().mean() > 0.9


def test_recurrent_and_belief_readers():
    """The GRU and dense control nets see what they should, and training reaches their weights."""
    g = torch.Generator().manual_seed(0)
    grid, digit = torch.randint(0, 16, (8, 49), generator=g), torch.randint(0, 10, (8,), generator=g)
    pixels = torch.rand(8, 49, 25, generator=g)
    N = 16 * 3
    chmm = movers.CHMMReader(finetune.random_like(torch.empty(4, N, N)), finetune.random_like(torch.empty(10, N)), torch.full((N,), 1 / N))
    readers = {"gru": movers.GRUReader(), "patch": movers.ControlReader(None, True), "belief": movers.ControlReader(chmm, False),
               "both": movers.ControlReader(chmm, True)}
    assert [r.size for r in readers.values()] == [256, 25, N, N + 25]
    for name, r in readers.items():
        p, pos = movers.look(r, grid, movers.random_move, 6, torch.Generator().manual_seed(1), pixels, grad=True)
        (-p[torch.arange(8), :, digit].log().mean()).backward()
        assert all(w.grad is not None and w.grad.abs().sum() > 0 for w in r.net.parameters()), name
        if name in ("patch", "both"):
            assert torch.equal(r.features()[:, -25:], pixels[torch.arange(8), pos[:, -1]])
        if name in ("belief", "both"):                              # only clones of the current symbol are active
            active = (r.features()[:, :N].view(8, 16, 3) > 0).any(-1)
            assert torch.equal(active.long().argmax(1), grid[torch.arange(8), pos[:, -1]]) and (active.sum(1) == 1).all()
