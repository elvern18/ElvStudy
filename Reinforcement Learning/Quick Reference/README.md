# Quick Reference: Q-Learning Overestimation & Key RL Concepts

## Q-Learning Update Rule

$$
Q(s,a) \leftarrow r(s,a) + \gamma \max_{\hat{a}} Q(s', \hat{a})
$$

## Why Overestimation Happens

- NN approximation adds noise: $Q^{\text{approx}}(s', \hat{a}) = Q^{\text{target}}(s', \hat{a}) + Y_{s'}^{\hat{a}}$
- The $\max$ operator preferentially selects actions with positive noise (they win the max competition)
- Even if noise is zero-mean per action, $\mathbb{E}[\max_i X_i] \geq \max_i \mathbb{E}[X_i]$ (Jensen's inequality, max is convex)
- More actions → worse overestimation
- Bias compounds through bootstrapping — inflated Q-values feed into other targets

## Fixes

| Method | How it works |
| --- | --- |
| **Double Q-learning / Double DQN** | Decouple action selection (online net $Q_\theta$) from evaluation (target net $Q_{\theta^-}$). Breaks noise correlation. |
| **Clipped Double Q (TD3, SAC)** | Two Q-networks, take $\min$ of both as target. Deliberately underestimates as counter-bias. Standard for continuous control. |
| **Averaged Q-learning** | Ensemble of Q-estimates, average to reduce variance. |
| **Distributional RL (C51, QR-DQN)** | Model full return distribution, implicitly reduces overestimation. |

## Double DQN Target

- Vanilla: $y = r + \gamma Q_\theta(s', \arg\max_a Q_\theta(s', a))$ — same net picks and evaluates
- Double: $y = r + \gamma Q_{\theta^-}(s', \arg\max_a Q_\theta(s', a))$ — online picks, target evaluates

## Network Update Frequencies

|  | Online $Q_\theta$ | Target $Q_{\theta^-}$ |
| --- | --- | --- |
| **When** | Every step (or every few steps) | Much less frequently |
| **Hard update (DQN)** | — | Every $C$ steps (e.g. 10,000), copy $\theta^- \leftarrow \theta$ |
| **Soft update (TD3/SAC)** | — | Every step, Polyak: $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$, $\tau \approx 0.005$ |

Target net must be stable — too fast = non-stationary targets, divergence. Too slow = stale targets, slow learning.

## What "Gradient Step" Means

- One forward pass → compute loss → backward pass → optimizer update, on a **minibatch**
- Off-policy (DQN/TD3/SAC): typically 1 gradient step per env step, on a sampled minibatch from replay buffer
- On-policy (PPO/GRPO): collect a full rollout → multiple epochs of gradient steps on that batch → discard → collect fresh data

## On-Policy vs Off-Policy

|  | On-policy (PPO, GRPO) | Off-policy (DQN, TD3, SAC) |
| --- | --- | --- |
| **Data source** | Current policy only | Any policy (including older self) |
| **Replay buffer** | No (discard after update) | Yes |
| **Sample efficiency** | Low (need fresh data each time) | High (reuse old data) |
| **Key concept** | Behavior policy = target policy | Behavior policy $\beta \neq$ target policy $\pi$ |

## What's in the Replay Buffer

- $(s, a, r, s')$ tuples — reward and next state are **ground truth** from the environment
- Q-values are **not stored** — computed by current network at training time
- Only stores what happened for the action taken — no counterfactual rewards for other actions
