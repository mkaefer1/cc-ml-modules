"""Reinforcement learning of CC modules with PPO in ns-3 (ccml rl, rl-eval, rl-export). See wiki/rl-training.md.

    policy.py       float policy (Gaussian MLP) and critic, the MLP file ns-3 reads, warm start from the actor
    config.py       rl.toml of a module
    env.py          episodes: sampling the environment, running ns-3 (rdma_rl_link)
    transitions.py  reading the decision log of a run into transitions
    reward.py       the reward of a decision interval
    rollout.py      one round of episodes in parallel
    ppo.py          the PPO update (GAE, clipped surrogate, value loss, entropy)
    train.py        ccml rl: the training loop, logs, checkpoints, resume
    evaluate.py     ccml rl-eval: a policy, the module's network and DCQCN on fixed scenarios
    export.py       ccml rl-export: the float policy distilled into the module's quantized actor
    toy.py          a small Python link model, to test the PPO loop without ns-3 (ccml rl --toy)
"""
