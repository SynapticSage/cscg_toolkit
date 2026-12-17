"""
Tests for square-root (sphere) coordinates of T in the PyTorch bridge.

Method: Lázaro-Gredilla, Miconi, Zheng, Sun & George (2026), "Latent Credit
Assignment: Gradient Descent on the Sphere Learns Plannable Cognitive Maps
under Strong Aliasing" (Astera Institute).
"""

import numpy as np
import pytest
import torch

from chmm_jax import init_chmm
from chmm_jax.pytorch_bridge import TorchCHMM, TorchCHMMFromPretrained, TorchCHMMSensory


def _seqs(n_obs=9, n_actions=4, B=4, T=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, n_obs, (B, T), generator=g)
    acts = torch.randint(0, n_actions, (B, T - 1), generator=g)
    return obs, acts


def test_rejects_unknown_parameterization():
    with pytest.raises(ValueError, match="parameterization"):
        TorchCHMM(n_states=27, n_actions=4, parameterization="logit")


def test_sqrt_is_the_default():
    chmm = init_chmm(n_clones=np.full(9, 3), n_observations=9, n_actions=4, seed=7)
    models = TorchCHMM(27, 4), TorchCHMMSensory(27), TorchCHMMFromPretrained(chmm)
    assert all(m.parameterization == "sqrt" for m in models)


def test_sqrt_reproduces_initial_T_and_likelihood():
    """At init both parameterizations encode the same T, so the same log-likelihood."""
    soft = TorchCHMM(n_states=27, n_actions=4, seed=3, parameterization="softmax")
    sqrt = TorchCHMM(n_states=27, n_actions=4, seed=3, parameterization="sqrt")
    T_ref = torch.from_numpy(np.array(soft.chmm.T)).float()

    T = sqrt.transition_matrix()
    assert torch.allclose(T, T_ref, atol=1e-6)
    assert torch.allclose(T.sum(dim=-2), torch.ones_like(T.sum(dim=-2)), atol=1e-5)
    assert torch.allclose(sqrt.T_sqrt.norm(dim=-2), torch.full((4, 27), 2.0), atol=1e-5)

    obs, acts = _seqs()
    ll_soft, _ = soft.forward_batch(obs, acts)
    ll_sqrt, _ = sqrt.forward_batch(obs, acts)
    assert torch.allclose(ll_soft, ll_sqrt, rtol=1e-4)


@pytest.mark.parametrize("parameterization", ["softmax", "sqrt"])
def test_one_step_follows_its_flow(parameterization):
    """Paper Eq. 5: per column, a plain gradient step of size eta changes log p by
         sqrt:    -eta * (g - gbar)                                (natural gradient)
         softmax: -eta * [p (g - gbar) - sum_j p_j^2 (g_j - gbar)]
    to first order, where g = dloss/dp and gbar = sum_k p_k g_k.
    The missing factor p in the sqrt line is the whole point of the method."""
    torch.manual_seed(0)
    m = TorchCHMM(n_states=27, n_actions=4, seed=1, parameterization=parameterization)
    m = m.double()
    param = m.T_sqrt if parameterization == "sqrt" else m.log_T_logits

    G = torch.randn(4, 27, 27, dtype=torch.float64)  # loss = <G, T>, so g = G
    p = m.transition_matrix().detach()
    (G * m.transition_matrix()).sum().backward()

    eta = 1e-5
    with torch.no_grad():
        param -= eta * param.grad
    dlogp = torch.log(m.transition_matrix().detach()) - torch.log(p)

    centered = G - (p * G).sum(dim=-2, keepdim=True)
    if parameterization == "sqrt":
        predicted = -eta * centered
    else:
        predicted = -eta * (p * centered - (p**2 * centered).sum(dim=-2, keepdim=True))
    assert torch.allclose(dlogp, predicted, rtol=1e-3, atol=1e-10)


def test_sqrt_stays_on_sphere_and_learns_under_adam():
    """Adam steps leave the sphere; the next use of T puts u back on it, T stays valid."""
    m = TorchCHMM(n_states=27, n_actions=4, seed=2, parameterization="sqrt")
    opt = torch.optim.Adam([m.T_sqrt], lr=0.05)
    obs, acts = _seqs(B=8, T=20, seed=5)

    losses = []
    for _ in range(15):
        opt.zero_grad()
        loss = -m.forward_batch(obs, acts)[0].mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    T = m.transition_matrix()
    assert torch.allclose(m.T_sqrt.norm(dim=-2), torch.full((4, 27), 2.0), atol=1e-5)
    assert torch.all(T >= 0)
    assert torch.allclose(T.sum(dim=-2), torch.ones(4, 27), atol=1e-5)
    assert all(np.isfinite(losses))
    assert losses[-1] < losses[0] - 0.5, losses


@pytest.mark.parametrize("parameterization", ["softmax", "sqrt"])
def test_initial_distribution_survives_training(parameterization):
    """Regression: Pi_x was a raw parameter. Adam pushed the entries of symbols that never
    start a sequence below zero, and the first sequence that did start there gave NaN."""
    m = TorchCHMM(n_states=27, n_actions=4, seed=2, parameterization=parameterization)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    obs, acts = _seqs(B=8, T=10)
    obs[:, 0] = 0
    for _ in range(30):
        opt.zero_grad()
        (-m.forward_batch(obs, acts)[0].mean()).backward()
        opt.step()

    Pi_x = m.Pi_x.detach()
    assert torch.all(Pi_x >= 0)
    assert Pi_x.sum().item() == pytest.approx(1, abs=1e-5)
    obs[:, 0] = 5
    assert torch.all(torch.isfinite(m.forward_batch(obs, acts)[0]))


def test_two_forwards_then_one_backward():
    """The on-sphere rescale must not break a backward through an earlier forward."""
    m = TorchCHMM(n_states=27, n_actions=4, seed=2, parameterization="sqrt")
    with torch.no_grad():
        m.T_sqrt.mul_(1.7)  # off the sphere, as after an optimizer step
    obs, acts = _seqs()
    loss = -(m.forward_batch(obs, acts)[0].sum() + m.forward_batch(obs, acts)[0].sum())
    loss.backward()
    assert torch.all(torch.isfinite(m.T_sqrt.grad))


def test_update_from_chmm_and_pretrained_and_sensory():
    chmm = init_chmm(n_clones=np.full(9, 3), n_observations=9, n_actions=4, seed=7)
    T_ref = torch.from_numpy(np.array(chmm.T)).float()

    m = TorchCHMM(n_states=27, n_actions=4, seed=1, parameterization="sqrt")
    m.update_from_chmm(chmm)
    assert torch.allclose(m.transition_matrix(), T_ref, atol=1e-6)

    pre = TorchCHMMFromPretrained(chmm, parameterization="sqrt")
    assert torch.allclose(pre.transition_matrix(), T_ref, atol=1e-6)

    sens = TorchCHMMSensory(n_states=27, parameterization="sqrt")
    T = sens.transition_matrix()
    assert T.shape == (27, 27)
    assert torch.allclose(T.sum(dim=0), torch.ones(27), atol=1e-5)
    ll, _ = sens(torch.tensor([0, 1, 2, 3, 4, 5]))
    assert torch.isfinite(ll)
