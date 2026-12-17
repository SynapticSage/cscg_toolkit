"""
PyTorch integration via custom autograd function.

Enables using JAX CHMM modules within PyTorch neural networks with full gradient flow.

Uses constrained parameterization to maintain probability constraints:
- T[a, dest, source] = P(dest|source, a); each source column sums to 1
- Pi_x (initial distribution) is parameterized the same way as T
- parameterization="softmax": T = softmax(log_T_logits, dim=-2)
- parameterization="sqrt" (default): T = u**2 / ||u||**2 per column, u = T_sqrt kept
  on the sphere ||u|| = 2 ("square-root coordinates"). Plain gradient steps
  on u follow the natural gradient, so small-but-correct transitions grow
  under latent credit (aliasing), where softmax stalls. Method from:
  Lázaro-Gredilla, Miconi, Zheng, Sun & George (2026), "Latent Credit
  Assignment: Gradient Descent on the Sphere Learns Plannable Cognitive
  Maps under Strong Aliasing", Astera Institute. https://thestacks.org/
  publications/gradient-descent-on-the-sphere-learns-cognitive-maps-under-strong-aliasing-01m88e4b9eg2g6mvyj5n4b22vr

Created: 2025-11-03
Modified: 2025-11-17
"""

from functools import partial

import torch
import torch.nn as nn
import jax
import jax.numpy as jnp
import numpy as np

from .core import CHMM, init_chmm, forward_backward, forward_backward_soft
from .message_passing import viterbi
from .batching import forward_batch, forward_backward_soft_batch, _forward_backward_single


_SPHERE_RADIUS = 2.0  # radius at which ||u|| maps isometrically to Fisher-Rao


class _SimplexParams:
    """Free parameters of T and Pi_x, and the map from them to probabilities.

    Both are constrained the same way; each column (dim=-2) is one distribution
    (dest given source for T, the single column of initial states for Pi_x).

    "sqrt" follows Lázaro-Gredilla et al. (2026), Eq. 1 and Sec. 5: each
    column is u**2 / ||u||**2, and u is rescaled to ||u|| = 2 before every
    use, which is equivalent to their rescale-after-every-step because the
    map ignores ||u||. Rescaling keeps the step size fixed; without it the
    effective learning rate drifts as ||u|| grows.
    """

    def _init_params(self, T: torch.Tensor, Pi_x: torch.Tensor, parameterization: str):
        if parameterization not in ("softmax", "sqrt"):
            raise ValueError(
                f"parameterization must be 'softmax' or 'sqrt', got {parameterization!r}"
            )
        self.parameterization = parameterization
        if parameterization == "softmax":
            self.log_T_logits = nn.Parameter(self._to_free(T))
            self.log_Pi_logits = nn.Parameter(self._to_free(Pi_x[:, None]))
        else:
            self.T_sqrt = nn.Parameter(self._to_free(T))
            self.Pi_sqrt = nn.Parameter(self._to_free(Pi_x[:, None]))

    def _set_params(self, T: torch.Tensor, Pi_x: torch.Tensor):
        softmax = self.parameterization == "softmax"
        (self.log_T_logits if softmax else self.T_sqrt).data = self._to_free(T)
        (self.log_Pi_logits if softmax else self.Pi_sqrt).data = self._to_free(Pi_x[:, None])

    def _to_free(self, p: torch.Tensor) -> torch.Tensor:
        # The 1e-10 floor keeps exact zeros trainable: in sqrt coordinates
        # dL/du_k is proportional to u_k, so a zero coordinate never moves.
        if self.parameterization == "softmax":
            return torch.log(p + 1e-10)
        u = torch.sqrt(p + 1e-10)
        return _SPHERE_RADIUS * u / u.norm(dim=-2, keepdim=True)

    def _to_probs(self, free: torch.Tensor) -> torch.Tensor:
        if self.parameterization == "softmax":
            return torch.softmax(free, dim=-2)
        with torch.no_grad():
            norm = free.norm(dim=-2, keepdim=True)
            # Skip when already on the sphere: an in-place write would bump
            # the version and break a backward through an earlier forward.
            if not torch.allclose(norm, torch.full_like(norm, _SPHERE_RADIUS)):
                free.mul_(_SPHERE_RADIUS / norm)
        u2 = free * free
        return u2 / u2.sum(dim=-2, keepdim=True)

    def transition_matrix(self) -> torch.Tensor:
        """Current T as probabilities (differentiable w.r.t. the free parameters)."""
        return self._to_probs(self.log_T_logits if self.parameterization == "softmax" else self.T_sqrt)

    @property
    def Pi_x(self) -> torch.Tensor:
        """Current initial distribution [n_states] (differentiable)."""
        return self._to_probs(self.log_Pi_logits if self.parameterization == "softmax" else self.Pi_sqrt)[:, 0]


class JAXFunction(torch.autograd.Function):
    """Custom PyTorch autograd function that wraps JAX computation.

    Enables gradient flow from PyTorch through JAX functions.
    """

    @staticmethod
    def forward(ctx, T_torch, Pi_x_torch, chmm, observations_jax, actions_jax):
        """Forward pass: PyTorch -> JAX -> PyTorch.

        Args:
            ctx: PyTorch autograd context
            T_torch: Transition matrix (PyTorch tensor)
            Pi_x_torch: Initial state distribution (PyTorch tensor)
            chmm: Base CHMM (for structure info)
            observations_jax: Observation sequence (JAX array)
            actions_jax: Action sequence (JAX array)

        Returns:
            log_likelihood, posteriors (as PyTorch tensors)
        """
        # Convert PyTorch tensors to JAX arrays
        T_jax = jnp.array(T_torch.detach().cpu().numpy())
        Pi_x_jax = jnp.array(Pi_x_torch.detach().cpu().numpy())

        # Create CHMM with current parameters
        chmm_current = chmm._replace(T=T_jax, Pi_x=Pi_x_jax)

        # Define function for JAX to differentiate
        def jax_fn(T, Pi_x):
            chmm_temp = chmm._replace(T=T, Pi_x=Pi_x)
            log_lik, posteriors = forward_backward(
                chmm_temp,
                observations_jax,
                actions_jax
            )
            return log_lik, posteriors

        # Compute forward pass and gradients
        (log_lik, posteriors), vjp_fn = jax.vjp(jax_fn, T_jax, Pi_x_jax)

        # Save for backward
        ctx.vjp_fn = vjp_fn
        ctx.save_for_backward(T_torch, Pi_x_torch)

        # Convert results to PyTorch
        log_lik_torch = torch.from_numpy(np.array(log_lik)).float()
        posteriors_torch = torch.from_numpy(np.array(posteriors)).float()

        # Enable gradient tracking
        log_lik_torch.requires_grad = T_torch.requires_grad or Pi_x_torch.requires_grad

        return log_lik_torch, posteriors_torch

    @staticmethod
    def backward(ctx, grad_log_lik, grad_posteriors):
        """Backward pass: compute gradients via JAX vjp.

        Args:
            ctx: PyTorch autograd context
            grad_log_lik: Gradient w.r.t. log_likelihood
            grad_posteriors: Gradient w.r.t. posteriors

        Returns:
            Gradients for (T, Pi_x, chmm, observations, actions)
        """
        T_torch, Pi_x_torch = ctx.saved_tensors

        # Convert PyTorch gradients to JAX
        grad_log_lik_jax = jnp.array(grad_log_lik.cpu().numpy())
        grad_posteriors_jax = jnp.array(grad_posteriors.cpu().numpy())

        # Combine gradients (both outputs contribute)
        grad_output = (grad_log_lik_jax, grad_posteriors_jax)

        # Compute gradients via VJP
        grad_T_jax, grad_Pi_x_jax = ctx.vjp_fn(grad_output)

        # Convert back to PyTorch
        grad_T = torch.from_numpy(np.array(grad_T_jax)).float() if T_torch.requires_grad else None
        grad_Pi_x = torch.from_numpy(np.array(grad_Pi_x_jax)).float() if Pi_x_torch.requires_grad else None

        # Return gradients (None for non-differentiable inputs)
        return grad_T, grad_Pi_x, None, None, None


@partial(jax.jit, static_argnums=0)
def _batch_forward_backward(n_clones, T, Pi_x, observations, actions):
    """Jitted: re-tracing on every call used to cost far more than the computation."""
    return jax.vmap(
        lambda o, a: _forward_backward_single(T, Pi_x, np.array(n_clones), o, a)
    )(observations, actions)


@partial(jax.jit, static_argnums=0)
def _batch_forward_backward_vjp(n_clones, T, Pi_x, observations, actions, cotangents):
    _, vjp_fn = jax.vjp(
        lambda T, Pi_x: _batch_forward_backward(n_clones, T, Pi_x, observations, actions), T, Pi_x
    )
    return vjp_fn(cotangents)


class JAXFunctionBatch(torch.autograd.Function):
    """Custom PyTorch autograd function for batched JAX computation.

    Uses vmap for 10-50x speedup on same-length sequences.
    """

    @staticmethod
    def forward(ctx, T_torch, Pi_x_torch, chmm, observations_jax, actions_jax):
        """Forward pass: batched PyTorch -> JAX -> PyTorch.

        Args:
            ctx: PyTorch autograd context
            T_torch: Transition matrix (PyTorch tensor)
            Pi_x_torch: Initial state distribution (PyTorch tensor)
            chmm: Base CHMM (for structure info)
            observations_jax: Batched observations [B, T] (JAX array)
            actions_jax: Batched actions [B, T-1] (JAX array)

        Returns:
            log_likelihoods [B], posteriors [B, T, max_block_size] (as PyTorch tensors)
        """
        # Convert PyTorch tensors to JAX arrays
        T_jax = jnp.array(T_torch.detach().cpu().numpy())
        Pi_x_jax = jnp.array(Pi_x_torch.detach().cpu().numpy())

        # n_clones is hashable here so jit can treat it as static (it sets shapes)
        ctx.jax_args = (
            tuple(np.asarray(chmm.n_clones).tolist()), T_jax, Pi_x_jax, observations_jax, actions_jax
        )
        log_liks, posteriors = _batch_forward_backward(*ctx.jax_args)

        # Save for backward
        ctx.save_for_backward(T_torch, Pi_x_torch)

        # Convert results to PyTorch
        log_liks_torch = torch.from_numpy(np.array(log_liks)).float()
        posteriors_torch = torch.from_numpy(np.array(posteriors)).float()

        # Enable gradient tracking
        log_liks_torch.requires_grad = T_torch.requires_grad or Pi_x_torch.requires_grad

        return log_liks_torch, posteriors_torch

    @staticmethod
    def backward(ctx, grad_log_liks, grad_posteriors):
        """Backward pass: compute gradients via JAX vjp.

        Args:
            ctx: PyTorch autograd context
            grad_log_liks: Gradient w.r.t. log_likelihoods [B]
            grad_posteriors: Gradient w.r.t. posteriors [B, T, max_block_size]

        Returns:
            Gradients for (T, Pi_x, chmm, observations, actions)
        """
        T_torch, Pi_x_torch = ctx.saved_tensors

        # Convert PyTorch gradients to JAX
        grad_log_liks_jax = jnp.array(grad_log_liks.cpu().numpy())
        grad_posteriors_jax = jnp.array(grad_posteriors.cpu().numpy())

        # Combine gradients (both outputs contribute)
        grad_output = (grad_log_liks_jax, grad_posteriors_jax)

        # Compute gradients via VJP
        grad_T_jax, grad_Pi_x_jax = _batch_forward_backward_vjp(*ctx.jax_args, grad_output)

        # Convert back to PyTorch
        grad_T = torch.from_numpy(np.array(grad_T_jax)).float() if T_torch.requires_grad else None
        grad_Pi_x = torch.from_numpy(np.array(grad_Pi_x_jax)).float() if Pi_x_torch.requires_grad else None

        # Return gradients (None for non-differentiable inputs)
        return grad_T, grad_Pi_x, None, None, None


class JAXFunctionSoft(torch.autograd.Function):
    """Custom autograd function for soft-observation CHMM.

    Differentiates through (T, Pi_x, log_obs_weights) -- enabling gradient
    flow from the CHMM log-likelihood back to the encoder that produces
    observation weights.
    """

    @staticmethod
    def forward(ctx, T_torch, Pi_x_torch, log_obs_weights_torch, chmm, actions_jax):
        """Forward pass with soft observation weights.

        Args:
            ctx: PyTorch autograd context
            T_torch: Transition matrix (PyTorch tensor, requires_grad)
            Pi_x_torch: Initial state distribution (PyTorch tensor, requires_grad)
            log_obs_weights_torch: [T, n_obs] log emission weights (requires_grad)
            chmm: Base CHMM (for structure info, not differentiable)
            actions_jax: Action sequence (JAX array, not differentiable)

        Returns:
            log_likelihood, posteriors [T, n_states] (as PyTorch tensors)
        """
        T_jax = jnp.array(T_torch.detach().cpu().numpy())
        Pi_x_jax = jnp.array(Pi_x_torch.detach().cpu().numpy())
        log_w_jax = jnp.array(log_obs_weights_torch.detach().cpu().numpy())

        chmm_current = chmm._replace(T=T_jax, Pi_x=Pi_x_jax)

        # Differentiate through T, Pi_x, AND log_obs_weights
        def jax_fn(T, Pi_x, log_w):
            chmm_temp = chmm._replace(T=T, Pi_x=Pi_x)
            log_lik, posteriors = forward_backward_soft(chmm_temp, log_w, actions_jax)
            return log_lik, posteriors

        (log_lik, posteriors), vjp_fn = jax.vjp(jax_fn, T_jax, Pi_x_jax, log_w_jax)

        ctx.vjp_fn = vjp_fn
        ctx.save_for_backward(T_torch, Pi_x_torch, log_obs_weights_torch)

        log_lik_torch = torch.from_numpy(np.array(log_lik)).float()
        posteriors_torch = torch.from_numpy(np.array(posteriors)).float()

        log_lik_torch.requires_grad = (
            T_torch.requires_grad or Pi_x_torch.requires_grad
            or log_obs_weights_torch.requires_grad
        )

        return log_lik_torch, posteriors_torch

    @staticmethod
    def backward(ctx, grad_log_lik, grad_posteriors):
        """Backward: gradients flow to T, Pi_x, AND log_obs_weights."""
        T_torch, Pi_x_torch, log_w_torch = ctx.saved_tensors

        grad_log_lik_jax = jnp.array(grad_log_lik.cpu().numpy())
        grad_posteriors_jax = jnp.array(grad_posteriors.cpu().numpy())

        grad_T_jax, grad_Pi_x_jax, grad_w_jax = ctx.vjp_fn(
            (grad_log_lik_jax, grad_posteriors_jax)
        )

        grad_T = torch.from_numpy(np.array(grad_T_jax)).float() if T_torch.requires_grad else None
        grad_Pi_x = torch.from_numpy(np.array(grad_Pi_x_jax)).float() if Pi_x_torch.requires_grad else None
        grad_w = torch.from_numpy(np.array(grad_w_jax)).float() if log_w_torch.requires_grad else None

        return grad_T, grad_Pi_x, grad_w, None, None


@partial(jax.jit, static_argnums=0)
def _soft_batch_forward_backward(n_clones, T, Pi_x, log_obs_weights, actions):
    """Jitted for the same reason as _batch_forward_backward."""
    chmm = CHMM(n_clones=np.array(n_clones), T=T, Pi_x=Pi_x, C=None, Pi_a=None, pseudocount=None)
    return forward_backward_soft_batch(chmm, log_obs_weights, actions)


@partial(jax.jit, static_argnums=0)
def _soft_batch_forward_backward_vjp(n_clones, T, Pi_x, log_obs_weights, actions, cotangents):
    _, vjp_fn = jax.vjp(
        lambda T, Pi_x, log_w: _soft_batch_forward_backward(n_clones, T, Pi_x, log_w, actions),
        T, Pi_x, log_obs_weights,
    )
    return vjp_fn(cotangents)


class JAXFunctionSoftBatch(torch.autograd.Function):
    """Batched soft-observation CHMM via vmap for PyTorch.

    Differentiates through (T, Pi_x, log_obs_weights) for the entire batch
    in a single JAX call, avoiding per-sample Python roundtrips.
    """

    @staticmethod
    def forward(ctx, T_torch, Pi_x_torch, log_obs_weights_torch, chmm, actions_jax):
        """Forward: [B, T, n_obs] -> [B], [B, T, n_states]."""
        T_jax = jnp.array(T_torch.detach().cpu().numpy())
        Pi_x_jax = jnp.array(Pi_x_torch.detach().cpu().numpy())
        log_w_jax = jnp.array(log_obs_weights_torch.detach().cpu().numpy())

        ctx.jax_args = (
            tuple(np.asarray(chmm.n_clones).tolist()), T_jax, Pi_x_jax, log_w_jax, actions_jax
        )
        log_liks, posteriors = _soft_batch_forward_backward(*ctx.jax_args)

        ctx.save_for_backward(T_torch, Pi_x_torch, log_obs_weights_torch)

        log_liks_torch = torch.from_numpy(np.array(log_liks)).float()
        posteriors_torch = torch.from_numpy(np.array(posteriors)).float()

        log_liks_torch.requires_grad = (
            T_torch.requires_grad or Pi_x_torch.requires_grad
            or log_obs_weights_torch.requires_grad
        )

        return log_liks_torch, posteriors_torch

    @staticmethod
    def backward(ctx, grad_log_liks, grad_posteriors):
        """Backward: gradients to T, Pi_x, and log_obs_weights [B, T, n_obs]."""
        T_torch, Pi_x_torch, log_w_torch = ctx.saved_tensors

        grad_T_jax, grad_Pi_x_jax, grad_w_jax = _soft_batch_forward_backward_vjp(
            *ctx.jax_args,
            (jnp.array(grad_log_liks.cpu().numpy()),
             jnp.array(grad_posteriors.cpu().numpy()))
        )

        grad_T = torch.from_numpy(np.array(grad_T_jax)).float() if T_torch.requires_grad else None
        grad_Pi_x = torch.from_numpy(np.array(grad_Pi_x_jax)).float() if Pi_x_torch.requires_grad else None
        grad_w = torch.from_numpy(np.array(grad_w_jax)).float() if log_w_torch.requires_grad else None

        return grad_T, grad_Pi_x, grad_w, None, None


class TorchCHMM(_SimplexParams, nn.Module):
    """PyTorch wrapper for JAX CHMM.

    Enables using CHMM within PyTorch models with automatic gradient flow.

    Example:
        ```python
        import torch
        import torch.nn as nn
        from chmm_jax.pytorch_bridge import TorchCHMM

        class HybridModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(64, 9)
                self.chmm = TorchCHMM(n_states=27, n_actions=4)
                self.decoder = nn.Linear(27, 10)

            def forward(self, x, actions):
                obs = self.encoder(x)  # (batch, T, 9)
                log_lik, posteriors = self.chmm(obs, actions)
                output = self.decoder(posteriors.mean(dim=1))
                return output, log_lik
        ```

    Args:
        n_states: Total number of hidden states
        n_actions: Number of actions
        n_observations: Number of observations (default: n_states // 3)
        pseudocount: Smoothing parameter
        seed: Random seed
        parameterization: "sqrt" (default; square-root coordinates on the
            sphere) or "softmax"; see module docstring
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        n_observations: int = None,
        pseudocount: float = 1e-10,
        seed: int = 42,
        parameterization: str = "sqrt",
    ):
        super().__init__()

        if n_observations is None:
            # Default: 3 clones per observation
            assert n_states % 3 == 0, "n_states must be divisible by 3 for default n_observations"
            n_observations = n_states // 3

        # Initialize CHMM with uniform clones
        n_clones = jnp.full(n_observations, n_states // n_observations, dtype=jnp.int32)
        self.chmm = init_chmm(
            n_clones=n_clones,
            n_observations=n_observations,
            n_actions=n_actions,
            pseudocount=pseudocount,
            seed=seed
        )

        # Register JAX parameters as constrained PyTorch parameters
        T_init = torch.from_numpy(np.array(self.chmm.T)).float()
        Pi_x_init = torch.from_numpy(np.array(self.chmm.Pi_x)).float()
        self._init_params(T_init, Pi_x_init, parameterization)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through CHMM.

        Args:
            observations: Observation sequence [T] (int64)
            actions: Action sequence [T-1] (int64)

        Returns:
            log_likelihood: Log P(observations, actions)
            posteriors: Posterior state probabilities [varies] (compressed)
        """
        T = self.transition_matrix()

        # Convert observations and actions to JAX arrays
        obs_jax = jnp.array(observations.detach().cpu().numpy(), dtype=jnp.int32)
        actions_jax = jnp.array(actions.detach().cpu().numpy(), dtype=jnp.int32)

        # Call custom autograd function
        log_lik, posteriors = JAXFunction.apply(
            T,
            self.Pi_x,
            self.chmm,
            obs_jax,
            actions_jax
        )

        return log_lik, posteriors

    def forward_soft(
        self,
        log_obs_weights: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with soft observation weights (end-to-end differentiable).

        Unlike forward(), gradients flow through log_obs_weights back to the
        encoder. This enables true end-to-end training of encoder -> CHMM -> decoder.

        Args:
            log_obs_weights: [T, n_obs] log emission weights from encoder
                (any real values; not required to be log-probabilities)
            actions: Action sequence [T-1] (int64)

        Returns:
            log_likelihood: Log P(sequence | weights)
            posteriors: Full-state posterior probabilities [T, n_states]
        """
        n_obs = log_obs_weights.shape[-1]
        n_obs_expected = self.chmm.n_observations
        if n_obs != n_obs_expected:
            raise ValueError(
                f"log_obs_weights has {n_obs} observations but CHMM expects "
                f"{n_obs_expected}. Pass n_observations={n_obs} to TorchCHMM()."
            )

        T = self.transition_matrix()

        actions_jax = jnp.array(actions.detach().cpu().numpy(), dtype=jnp.int32)

        log_lik, posteriors = JAXFunctionSoft.apply(
            T,
            self.Pi_x,
            log_obs_weights,
            self.chmm,
            actions_jax,
        )

        return log_lik, posteriors

    def forward_soft_batch(
        self,
        log_obs_weights: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched soft forward-backward (end-to-end differentiable, vmap).

        Processes the entire batch in a single JAX call via vmap, avoiding
        per-sample Python roundtrips. 10-50x faster than looping forward_soft().

        Args:
            log_obs_weights: [B, T, n_obs] from encoder (requires_grad)
            actions: [B, T-1] batched, OR [T-1] shared across batch

        Returns:
            log_likelihoods: [B]
            posteriors: [B, T, n_states]
        """
        n_obs = self.chmm.n_observations
        assert log_obs_weights.shape[-1] == n_obs, (
            f"log_obs_weights last dim ({log_obs_weights.shape[-1]}) "
            f"!= n_observations ({n_obs})"
        )

        T = self.transition_matrix()

        actions_jax = jnp.array(actions.detach().cpu().numpy(), dtype=jnp.int32)

        log_liks, posteriors = JAXFunctionSoftBatch.apply(
            T,
            self.Pi_x,
            log_obs_weights,
            self.chmm,
            actions_jax,
        )

        return log_liks, posteriors

    @torch.no_grad()
    def viterbi(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode most likely state sequence (inference only, no gradients).

        Uses Viterbi algorithm (max-product message passing) to find the single
        most likely path through the hidden states. This is useful for:
        - Post-training analysis and interpretability
        - Debugging what the model learned
        - Clone pruning (identifying unused states)
        - Planning and vicarious evaluation

        Note: This method does NOT support gradient flow. Use forward() for
        training with backpropagation through forward-backward algorithm.

        Args:
            observations: Observation sequence [T] (int64)
            actions: Action sequence [T-1] (int64)

        Returns:
            states: Most likely state sequence [T] (int64, global state indices)
            log_prob: Log probability of the most likely path (float32)

        Example:
            ```python
            # After training
            model.eval()
            with torch.no_grad():
                states, log_prob = model.chmm.viterbi(test_obs, test_actions)
                print(f"Most likely path: {states}")
                print(f"Path log-probability: {log_prob}")
            ```
        """
        # Convert to JAX arrays
        obs_jax = jnp.array(observations.cpu().numpy(), dtype=jnp.int32)
        actions_jax = jnp.array(actions.cpu().numpy(), dtype=jnp.int32)

        # Get current parameters from PyTorch
        T = self.transition_matrix()
        T_jax = jnp.array(T.detach().cpu().numpy())
        Pi_x_jax = jnp.array(self.Pi_x.detach().cpu().numpy())

        # Call JAX Viterbi
        states_jax, log_prob_jax = viterbi(
            T_jax,
            Pi_x_jax,
            self.chmm.n_clones,
            obs_jax,
            actions_jax
        )

        # Convert back to PyTorch
        states_torch = torch.from_numpy(np.array(states_jax)).long()
        log_prob_torch = torch.from_numpy(np.array(log_prob_jax)).float()

        return states_torch, log_prob_torch

    def forward_batch(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched forward pass through CHMM with vmap parallelization.

        Processes multiple sequences in parallel for 10-50x speedup.
        All sequences must be the same length.

        Args:
            observations: Batched observations [B, T] (int64)
            actions: Batched actions [B, T-1] (int64)

        Returns:
            log_likelihoods: Log P(observations, actions) per sequence [B]
            posteriors: Posterior state probabilities [B, T, max_block_size] (padded)

        Example:
            ```python
            # Batch of 3 sequences, all length 5
            obs = torch.tensor([[0, 1, 2, 5, 4], [4, 3, 6, 7, 8], [1, 2, 3, 4, 5]])
            acts = torch.tensor([[2, 2, 1, 3], [3, 1, 2, 1], [0, 1, 3, 2]])
            log_liks, posteriors = model.chmm.forward_batch(obs, acts)
            # log_liks.shape: (3,)
            # posteriors.shape: (3, 5, max_block_size)
            ```
        """
        T = self.transition_matrix()

        # Convert observations and actions to JAX arrays
        obs_jax = jnp.array(observations.detach().cpu().numpy(), dtype=jnp.int32)
        actions_jax = jnp.array(actions.detach().cpu().numpy(), dtype=jnp.int32)

        # Call custom autograd function for batched processing
        log_liks, posteriors = JAXFunctionBatch.apply(
            T,
            self.Pi_x,
            self.chmm,
            obs_jax,
            actions_jax
        )

        return log_liks, posteriors

    def update_from_chmm(self, chmm: CHMM):
        """Update PyTorch parameters from a JAX CHMM.

        Useful after EM training in JAX.

        Args:
            chmm: Trained JAX CHMM
        """
        self.chmm = chmm
        self._set_params(
            torch.from_numpy(np.array(chmm.T)).float(),
            torch.from_numpy(np.array(chmm.Pi_x)).float(),
        )


class TorchCHMMFromPretrained(_SimplexParams, nn.Module):
    """Load a pretrained JAX CHMM into PyTorch.

    Args:
        chmm: Pretrained JAX CHMM
        parameterization: "sqrt" (default) or "softmax" (see module docstring)
    """

    def __init__(self, chmm: CHMM, parameterization: str = "sqrt"):
        super().__init__()

        self.chmm = chmm

        # Register parameters with constrained parameterization
        T_init = torch.from_numpy(np.array(chmm.T)).float()
        Pi_x_init = torch.from_numpy(np.array(chmm.Pi_x)).float()
        self._init_params(T_init, Pi_x_init, parameterization)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass."""
        T = self.transition_matrix()

        obs_jax = jnp.array(observations.detach().cpu().numpy(), dtype=jnp.int32)
        actions_jax = jnp.array(actions.detach().cpu().numpy(), dtype=jnp.int32)

        log_lik, posteriors = JAXFunction.apply(
            T,
            self.Pi_x,
            self.chmm,
            obs_jax,
            actions_jax
        )

        return log_lik, posteriors

    @torch.no_grad()
    def viterbi(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode most likely state sequence (inference only, no gradients).

        See TorchCHMM.viterbi() for full documentation.
        """
        T = self.transition_matrix()

        obs_jax = jnp.array(observations.cpu().numpy(), dtype=jnp.int32)
        actions_jax = jnp.array(actions.cpu().numpy(), dtype=jnp.int32)

        T_jax = jnp.array(T.detach().cpu().numpy())
        Pi_x_jax = jnp.array(self.Pi_x.detach().cpu().numpy())

        states_jax, log_prob_jax = viterbi(
            T_jax,
            Pi_x_jax,
            self.chmm.n_clones,
            obs_jax,
            actions_jax
        )

        states_torch = torch.from_numpy(np.array(states_jax)).long()
        log_prob_torch = torch.from_numpy(np.array(log_prob_jax)).float()

        return states_torch, log_prob_torch

    def forward_batch(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched forward pass with vmap parallelization.

        See TorchCHMM.forward_batch() for full documentation.
        """
        T = self.transition_matrix()

        obs_jax = jnp.array(observations.detach().cpu().numpy(), dtype=jnp.int32)
        actions_jax = jnp.array(actions.detach().cpu().numpy(), dtype=jnp.int32)

        log_liks, posteriors = JAXFunctionBatch.apply(
            T,
            self.Pi_x,
            self.chmm,
            obs_jax,
            actions_jax
        )

        return log_liks, posteriors


class TorchCHMMSensory(_SimplexParams, nn.Module):
    """PyTorch wrapper for sensory-only CHMM (no action conditioning).

    For passive perception tasks where observations form a sequence but there's
    no action control - e.g., language modeling, time series, video understanding.

    This marginalizes over actions, learning P(z_{n+1}|z_n) directly instead of
    P(z_{n+1}|z_n, a). Equivalent to a standard CHMM (Dedieu et al. 2019).

    Example:
        ```python
        import torch
        from chmm_jax.pytorch_bridge import TorchCHMMSensory

        # Sensory-only CHMM
        chmm = TorchCHMMSensory(n_states=81)

        # Process observation sequence (no actions needed)
        observations = torch.randint(0, 9, (100,))
        log_lik, posteriors = chmm(observations)
        ```

    Args:
        n_states: Total number of hidden states
        n_observations: Number of observations (default: n_states // 3)
        pseudocount: Smoothing parameter
        seed: Random seed
        parameterization: "sqrt" (default; square-root coordinates on the
            sphere) or "softmax"; see module docstring
    """

    def __init__(
        self,
        n_states: int,
        n_observations: int = None,
        pseudocount: float = 1e-10,
        seed: int = 42,
        parameterization: str = "sqrt",
    ):
        super().__init__()

        if n_observations is None:
            # Default: 3 clones per observation
            assert n_states % 3 == 0, "n_states must be divisible by 3 for default n_observations"
            n_observations = n_states // 3

        # Initialize CHMM with single dummy action dimension
        n_clones = jnp.full(n_observations, n_states // n_observations, dtype=jnp.int32)
        self.chmm = init_chmm(
            n_clones=n_clones,
            n_observations=n_observations,
            n_actions=1,  # Single dummy action
            pseudocount=pseudocount,
            seed=seed
        )

        # Extract transition matrix (marginalized over single action)
        # T shape: (n_actions=1, n_states, n_states)
        # We take T[0] to get (n_states, n_states) sensory transition matrix
        T_sensory = self.chmm.T[0]

        # Register as PyTorch parameters with constrained parameterization
        T_init = torch.from_numpy(np.array(T_sensory)).float()
        Pi_x_init = torch.from_numpy(np.array(self.chmm.Pi_x)).float()
        self._init_params(T_init, Pi_x_init, parameterization)

    def forward(
        self,
        observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through sensory CHMM.

        Args:
            observations: Observation sequence [T] (int64)

        Returns:
            log_likelihood: Log P(observations)
            posteriors: Posterior state probabilities [varies] (compressed)
        """
        T = self.transition_matrix()

        # Convert observations to JAX
        obs_jax = jnp.array(observations.detach().cpu().numpy(), dtype=jnp.int32)

        # Create dummy action sequence (all zeros, since we have single action)
        actions_jax = jnp.zeros(len(obs_jax) - 1, dtype=jnp.int32)

        # Add action dimension back for JAXFunction
        T_with_action = T.unsqueeze(0)  # (1, n_states, n_states)

        # Call standard forward_backward with dummy actions
        log_lik, posteriors = JAXFunction.apply(
            T_with_action,
            self.Pi_x,
            self.chmm,
            obs_jax,
            actions_jax
        )

        return log_lik, posteriors

    @torch.no_grad()
    def viterbi(
        self,
        observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode most likely state sequence for sensory-only CHMM.

        Uses Viterbi algorithm to find the most likely path through states
        given only observations (no action conditioning).

        Args:
            observations: Observation sequence [T] (int64)

        Returns:
            states: Most likely state sequence [T] (int64, global state indices)
            log_prob: Log probability of the most likely path (float32)

        Example:
            ```python
            # After training sensory CHMM
            model.eval()
            with torch.no_grad():
                states, log_prob = model.viterbi(test_obs)
                print(f"Most likely path: {states}")
            ```
        """
        T = self.transition_matrix()

        obs_jax = jnp.array(observations.cpu().numpy(), dtype=jnp.int32)

        # Create dummy actions (all zeros, since we have single action dimension)
        actions_jax = jnp.zeros(len(obs_jax) - 1, dtype=jnp.int32)

        # Get current parameters (add action dimension back)
        T_jax = jnp.array(T.detach().cpu().numpy())[None, :, :]  # (1, n_states, n_states)
        Pi_x_jax = jnp.array(self.Pi_x.detach().cpu().numpy())

        # Call JAX Viterbi with dummy actions
        states_jax, log_prob_jax = viterbi(
            T_jax,
            Pi_x_jax,
            self.chmm.n_clones,
            obs_jax,
            actions_jax
        )

        # Convert back to PyTorch
        states_torch = torch.from_numpy(np.array(states_jax)).long()
        log_prob_torch = torch.from_numpy(np.array(log_prob_jax)).float()

        return states_torch, log_prob_torch

    def forward_batch(
        self,
        observations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched forward pass for sensory-only CHMM with vmap parallelization.

        Processes multiple observation sequences in parallel for 10-50x speedup.
        All sequences must be the same length.

        Args:
            observations: Batched observations [B, T] (int64)

        Returns:
            log_likelihoods: Log P(observations) per sequence [B]
            posteriors: Posterior state probabilities [B, T, max_block_size] (padded)

        Example:
            ```python
            # Batch of 3 sequences, all length 5
            obs = torch.tensor([[0, 1, 2, 5, 4], [4, 3, 6, 7, 8], [1, 2, 3, 4, 5]])
            log_liks, posteriors = model.forward_batch(obs)
            # log_liks.shape: (3,)
            # posteriors.shape: (3, 5, max_block_size)
            ```
        """
        T = self.transition_matrix()

        # Convert observations to JAX
        obs_jax = jnp.array(observations.detach().cpu().numpy(), dtype=jnp.int32)

        # Create dummy action sequences (all zeros, since we have single action)
        batch_size, seq_len = observations.shape
        actions_jax = jnp.zeros((batch_size, seq_len - 1), dtype=jnp.int32)

        # Add action dimension back for JAXFunctionBatch
        T_with_action = T.unsqueeze(0)  # (1, n_states, n_states)

        # Call batched forward_backward with dummy actions
        log_liks, posteriors = JAXFunctionBatch.apply(
            T_with_action,
            self.Pi_x,
            self.chmm,
            obs_jax,
            actions_jax
        )

        return log_liks, posteriors

    def update_from_chmm(self, chmm: CHMM):
        """Update PyTorch parameters from a JAX CHMM.

        Useful after EM training in JAX.

        Args:
            chmm: Trained JAX CHMM (must have single action dimension)
        """
        assert chmm.T.shape[0] == 1, "Sensory CHMM must have single action dimension"

        self.chmm = chmm
        self._set_params(
            torch.from_numpy(np.array(chmm.T[0])).float(),
            torch.from_numpy(np.array(chmm.Pi_x)).float(),
        )
