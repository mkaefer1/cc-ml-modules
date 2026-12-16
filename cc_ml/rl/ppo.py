"""PPO (Schulman et al. 2017): generalized advantage estimation and the clipped-surrogate update.

Per round: the critic's values of all states give the advantages (GAE, gamma and lambda per trajectory); then a few
epochs of minibatch steps maximize the clipped surrogate of the probability ratio new/old policy, plus an entropy
bonus, and fit the critic to the returns. The old policy's log-probabilities come from the logged mean (the policy
ns-3 ran) and the round's standard deviation.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from cc_ml.rl.policy import Critic, GaussianPolicy
from cc_ml.rl.rollout import Round


# ------------------------------------------------------------------------------------------------------------------
# Types
# ------------------------------------------------------------------------------------------------------------------
@dataclass
class Batch:
    """A round's decisions prepared for the PPO update, as flat tensors (one row per decision).

    Attributes:
        obs: [N, n_features] the states: the policy's input.
        cobs: [N, n_critic_inputs] the critic's input: the states plus the episode's context (see critic_input).
        act: [N] the actions taken.
        old_logp: [N] log-probability of each action under the policy that took it (the logged mean and the round's
            sigma); the denominator of PPO's ratio.
        adv: [N] advantages (GAE), not yet normalized.
        ret: [N] returns: advantage + value, the critic's targets.
        old_v: [N] the critic's values when the batch was built.
    """
    obs: torch.Tensor      # [N, n_features]
    cobs: torch.Tensor     # [N, critic inputs]
    act: torch.Tensor      # [N]
    old_logp: torch.Tensor
    adv: torch.Tensor
    ret: torch.Tensor
    old_v: torch.Tensor


# ------------------------------------------------------------------------------------------------------------------
# PPO: advantages and update
# ------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def build_batch(rnd: Round, critic: Critic, log_std: float, cfg: dict[str, Any], use_ctx: bool) -> Batch:
    """Computes advantages and returns of a round, and flattens it into a Batch.

    Per trajectory, with V the critic:
        delta_i = r_i + gamma x V(s_{i+1}) - V(s_i)      V after the last decision: V(last_obs), or 0 if terminal
        A_i = delta_i + gamma x lambda x A_{i+1}          (generalized advantage estimation, computed backwards)
        return_i = A_i + V(s_i)
    gamma (ppo.gamma, 0.99) sets the horizon (about 100 decisions = 1.6 ms), lambda (ppo.lam, 0.95) trades the
    variance of the advantages against their bias. Runs without gradients.

    The old log-probabilities come from the logged mean mu and the round's sigma, i.e. the policy ns-3 actually ran.

    Args:
        rnd: the round.
        critic: the value network.
        log_std: log of the sigma the round's actions were sampled with.
        cfg: the [ppo] section (gamma, lam).
        use_ctx: give the critic the episode context ([policy].critic_context).

    Returns:
        The Batch.
    """
    gamma, lam = float(cfg["gamma"]), float(cfg["lam"])
    obs, cobs, act, mu, adv, ret, vals = [], [], [], [], [], [], []
    for ep in rnd.episodes:
        for tr, r in zip(ep.trajs, ep.rewards):
            co = critic_input(tr.obs, ep.context, use_ctx)
            v = critic(torch.from_numpy(np.ascontiguousarray(co))).numpy()
            if tr.terminal:
                v_last = 0.0
            else:
                cl = critic_input(tr.last_obs[None, :], ep.context, use_ctx)
                v_last = float(critic(torch.from_numpy(np.ascontiguousarray(cl))).item())
            v_next = np.append(v[1:], v_last)
            delta = r + gamma * v_next - v
            a = np.zeros_like(delta)
            g = 0.0
            for i in range(len(delta) - 1, -1, -1):
                g = delta[i] + gamma * lam * g
                a[i] = g
            obs.append(tr.obs)
            cobs.append(co)
            act.append(tr.act)
            mu.append(tr.mu)
            adv.append(a)
            ret.append(a + v)
            vals.append(v)

    def t(xs: list[np.ndarray]) -> torch.Tensor:
        """Concatenates per-trajectory arrays into one float32 tensor."""
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs).astype(np.float32)))
    a_t, mu_t = t(act), t(mu)
    old_logp = torch.distributions.Normal(mu_t, torch.tensor(log_std).exp()).log_prob(a_t)
    return Batch(t(obs), t(cobs), a_t, old_logp, t(adv), t(ret), t(vals))


def update(policy: GaussianPolicy, critic: Critic, opt_pi: torch.optim.Optimizer, opt_v: torch.optim.Optimizer,
           b: Batch, cfg: dict[str, Any], log_std_min: float, critic_only: bool,
           gen: torch.Generator) -> dict[str, float]:
    """One PPO update of policy and critic on a round's batch.

    ppo.epochs passes over the batch, in random minibatches of ppo.minibatch decisions. Per minibatch:
      - critic: loss 0.5 x (V(s) - return)^2, scaled by value_coef, its own optimizer step;
      - policy (unless critic_only): ratio = pi_new(a|s) / pi_old(a|s), clipped surrogate
        -min(ratio x A, clip(ratio, 1 - clip, 1 + clip) x A), minus entropy x the policy's entropy; then
        log_std is kept at least log_std_min.
    Advantages are normalized over the batch. Gradients are clipped to max_grad_norm. If the mean approximate KL of
    an epoch exceeds target_kl, the remaining epochs are skipped (the policy moved far enough for this data).

    Args:
        policy: the policy (GaussianPolicy or QuantPolicy); trained in place.
        critic: the critic; trained in place.
        opt_pi, opt_v: their optimizers.
        b: the batch (build_batch).
        cfg: the [ppo] section.
        log_std_min: lower bound of log_std ([policy].log_std_min).
        critic_only: train the critic only (critic warm-up rounds).
        gen: random generator of the minibatch order (part of the checkpoint, so a resumed run continues the same).

    Returns:
        Statistics for the log, means over the minibatches: value_loss; policy_loss, entropy, approx_kl and
        clip_frac (NaN in critic-only rounds); explained_variance of the critic after the update; log_std; and
        early_stop_epoch (the number of epochs run before the KL stopped the update; 0 if it ran all epochs).
    """
    n = len(b.act)
    mb = min(int(cfg["minibatch"]), n)
    clip, ent_c, v_c = float(cfg["clip"]), float(cfg["entropy"]), float(cfg["value_coef"])
    adv = (b.adv - b.adv.mean()) / (b.adv.std() + 1e-8)
    stats: dict[str, list[float]] = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl",
                                                     "clip_frac")}
    stopped = 0
    for epoch in range(int(cfg["epochs"])):
        perm = torch.randperm(n, generator=gen)
        kls = []
        for s in range(0, n, mb):
            idx = perm[s:s + mb]
            v = critic(b.cobs[idx])
            v_loss = 0.5 * ((v - b.ret[idx]) ** 2).mean()
            opt_v.zero_grad()
            (v_c * v_loss).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg["max_grad_norm"]))
            opt_v.step()
            stats["value_loss"].append(v_loss.item())
            if critic_only:
                continue
            d = policy.dist(b.obs[idx])
            logp = d.log_prob(b.act[idx])
            ratio = (logp - b.old_logp[idx]).exp()
            a = adv[idx]
            surr = torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
            ent = d.entropy().mean()
            loss = -surr.mean() - ent_c * ent
            opt_pi.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(cfg["max_grad_norm"]))
            opt_pi.step()
            with torch.no_grad():
                policy.log_std.clamp_(min=log_std_min)
                kl = ((ratio - 1) - (logp - b.old_logp[idx])).mean().item()
            kls.append(kl)
            stats["policy_loss"].append(-surr.mean().item())
            stats["entropy"].append(ent.item())
            stats["approx_kl"].append(kl)
            stats["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
        if not critic_only and kls and np.mean(kls) > float(cfg["target_kl"]):
            stopped = epoch + 1
            break
    with torch.no_grad():
        var = b.ret.var()
        ev = 1 - (b.ret - critic(b.cobs)).var() / var if var > 0 else torch.tensor(0.0)
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
    out["explained_variance"] = float(ev)
    out["log_std"] = float(policy.log_std.item())
    out["early_stop_epoch"] = stopped
    return out


# ------------------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------------------
def critic_input(obs: np.ndarray, ctx: np.ndarray, use_ctx: bool) -> np.ndarray:
    """The critic's input: the states, plus the episode's context appended to every row if enabled.

    Args:
        obs: [T, n_features] states.
        ctx: the episode's context (rollout.context_of).
        use_ctx: append it.

    Returns:
        [T, n_features] or [T, n_features + len(ctx)].
    """
    if not use_ctx:
        return obs
    return np.concatenate([obs, np.broadcast_to(ctx, (obs.shape[0], ctx.shape[0]))], axis=1)
