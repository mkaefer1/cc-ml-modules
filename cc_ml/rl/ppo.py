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


@dataclass
class Batch:
    obs: torch.Tensor      # [N, n_features]
    cobs: torch.Tensor     # [N, critic inputs]
    act: torch.Tensor      # [N]
    old_logp: torch.Tensor
    adv: torch.Tensor
    ret: torch.Tensor
    old_v: torch.Tensor


def critic_input(obs: np.ndarray, ctx: np.ndarray, use_ctx: bool) -> np.ndarray:
    if not use_ctx:
        return obs
    return np.concatenate([obs, np.broadcast_to(ctx, (obs.shape[0], ctx.shape[0]))], axis=1)


@torch.no_grad()
def build_batch(rnd: Round, critic: Critic, log_std: float, cfg: dict[str, Any], use_ctx: bool) -> Batch:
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
        return torch.from_numpy(np.ascontiguousarray(np.concatenate(xs).astype(np.float32)))
    a_t, mu_t = t(act), t(mu)
    old_logp = torch.distributions.Normal(mu_t, torch.tensor(log_std).exp()).log_prob(a_t)
    return Batch(t(obs), t(cobs), a_t, old_logp, t(adv), t(ret), t(vals))


def update(policy: GaussianPolicy, critic: Critic, opt_pi: torch.optim.Optimizer, opt_v: torch.optim.Optimizer,
           b: Batch, cfg: dict[str, Any], log_std_min: float, critic_only: bool,
           gen: torch.Generator) -> dict[str, float]:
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
