# RL Policies

## Definitions

Objective: $J = \mathbb{E}\left[\sum_{t=0}^{T} \gamma^t r_t\right]$ — maximise expected discounted returns

Value function: $V^\pi(s) = \mathbb{E}_\pi\left[\sum_{l=0}^{T-t} \gamma^l r_{t+l} \mid s_t = s\right]$

Measures how good it is to be in state $s$ under policy $\pi$.

From this, one can derive advantages, which estimate whether a particular action was better or worse than expected.

For LLMs, the setup is often simplified substantially:

- Parametrized model: $\pi_\theta$
- Sampling responses $y \sim \pi_\theta(\cdot \mid x)$ given a prompt $x \sim \mathcal{D}$ from our dataset
- Reward: $r(x, y)$
- Objective: $J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\left[r(x, y)\right]$

In LLMs, states can be *(prompt + previously generated tokens)* and actions are the next token.
However, in practice, it is usually not possible to assign meaningful rewards to individual tokens, and instead we only provide one reward for the complete response given the prompt.
The reward would be zero for all tokens except the last, making the per-token MDP setup unnecessarily complicated.

---

## 1. REINFORCE

Core idea: Weighted SFT — reinforce on-policy samples proportional to their reward instead of fixed targets.

REINFORCE Objective:

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\left[r(x, y)\right]
$$

Gradient:

$$
\nabla_\theta J = \mathbb{E}_{y \sim \pi_\theta}\left[\nabla_\theta \log \pi_\theta(y \mid x) \cdot (r(x, y) - b(x))\right]
$$

- $b(x)$ is a baseline (e.g., average of rewards) — reduces variance without changing expected gradient ⇒ deeper explanation: [Reducing Variance (Improving the Gradient)](../Policy%20Gradient/README.md#reducing-variance-improving-the-gradient)
- $r - b$ is the simplest advantage estimate
- For comparison, gradient of SFT is $\nabla_\theta L_{\text{SFT}}(\theta) = -\nabla_\theta \log \pi_\theta(y^* \mid x)$

Key properties:

- No critic, no clipping, no trust region
- High variance — main weakness
- Foundation of all policy gradient methods

Remember: SFT gradient is just $-\nabla \log \pi_\theta(y^* \mid x)$ on fixed targets. REINFORCE replaces $y^*$ with sampled $y$ and weights by reward.

---

## 2. PPO

Core idea: Reuse rollouts across multiple gradient steps via importance sampling + clipped trust region.

Objective:

$$
J^{\text{PPO}} = \mathbb{E}_t\left[\min\left(\rho_t \hat{A}_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]
$$

- $\rho_t = \pi_\theta(a \mid s) / \pi_{\theta_\text{old}}(a \mid s)$ — Importance Sampling ratio between current and rollout policy
- Ratio = 1 on first step, drifts as you update $\theta$

Clipping logic (the 4 cases):

|  | Not clipped | Clipped |
| --- | --- | --- |
| $+A$ (good) | Normal update | Already reinforced enough → zero grad |
| $-A$ (bad) | Normal update | Already penalized enough → zero grad |

Advantage: Generalized Advantage Estimator (GAE) with a learned critic (value model).

KL regularisation variant: Often add $-\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ to prevent drift from base model.

- $\pi_{\text{ref}}$ is the model before RL training. Preserves general capabilities and helps control distribution shift relative to the reward model. In reasoning RL, the KL penalty is often set much smaller or omitted entirely.

PPO has 4 large components in memory — trainable policy, rollout policy, reference policy, value model.

Remember: PPO = importance-weighted policy gradient + trust region mask. Clipping stops gradients when you've moved too far.

---

## 3. GRPO

Core idea: Replace the critic with group-relative normalization — compare each response to its siblings.

For each prompt $x \sim \mathcal{D}$, GRPO samples a group of $G$ responses $\{y_1, \ldots, y_G\}$, computes rewards $r_i = r(x, y_i)$, and **normalizes rewards within the group** to obtain advantages.

Objective: Same clipped IS form as PPO, just with group-normalized advantages.

$$
J^{\text{GRPO}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\left[\frac{1}{G}\sum_{i=1}^{G} \min\left(\rho_i(\theta) \hat{A}_i,\; \text{clip}(\rho_i(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_i\right) - \beta \cdot D_{\text{KL}}(\pi_\theta(\cdot \mid x) \| \pi_{\text{ref}}(\cdot \mid x))\right]
$$

Advantage:

$$
\hat{A}_i = \frac{r_i - \mu_G}{\sigma_G}
$$

- Sample $G$ responses per prompt, normalize rewards within the group
- No learned value model needed

Why it works:

- Subtracting mean → prompt-relative signal (0.8 reward means different things for easy vs hard prompts)
- Dividing by std → scale-invariant across tasks
- Main reason for success: removed the critic → ~50% memory savings

Memory: 3 models (no value model)

Watch out for: Length bias from sample-level loss averaging (fixed by Dr. GRPO), std normalization overweighting easy prompts.

Remember: GRPO's main contribution is practical — killing the critic made large-scale reasoning RL feasible.

---

## 4. RLOO

Core idea: Leave-one-out baseline — advantage for response $i$ uses the mean of the *other* $K-1$ responses.

Advantage:

$$
\hat{A}_i = r_i - \frac{1}{K-1}\sum_{j \neq i} r_j
$$

Key differences from GRPO:

- No std normalization (just mean subtraction)
- No PPO-style clipping — pure REINFORCE update
- Authors argue clipping is active <5% of the time anyway

Objective:

$$
J^{\text{RLOO}} = \mathbb{E}\left[\frac{1}{K}\sum_{i=1}^K \nabla_\theta \log \pi_\theta(y_i \mid x) \cdot \hat{A}_i\right]
$$

Remember: RLOO says "PPO might be overkill for LLMs" — models start from strong pretrained checkpoints, not random init, so heavy variance reduction machinery may be unnecessary.

---

## 5. Dr. GRPO

Core idea: Fix two subtle normalization biases in GRPO that cause verbosity.

Problem 1 — Sample-level loss averaging:

- Sequence reward spread over all tokens → long correct responses get weak per-token reinforcement, long incorrect responses get weak per-token penalty
- Creates incentive: correct → be short, incorrect → be verbose

Fix: Divide by a fixed constant (max tokens) instead of sequence length.

Problem 2 — Std normalization:

- Low-variance prompts (model almost always correct) get huge normalized advantages from tiny reward differences
- Nearly-solved prompts get disproportionate gradient signal

Fix: Drop the std division entirely.

Advantage:

$$
\hat{A}_i = r_i - \mu_G
$$

Remember: "Seemingly innocuous normalizations are not neutral." Loss aggregation is part of the method, not an implementation detail.

---

## 6. DAPO

Core idea: Four targeted fixes to GRPO — token-level aggregation, asymmetric clipping, overlong reward shaping, dynamic sampling.

Fix 1 — Token-level aggregation: Divide by total token count (similar to Dr. GRPO but uses actual token count, not a constant).

Fix 2 — Asymmetric clipping: $\epsilon_{\text{low}}=0.2$, $\epsilon_{\text{high}}=0.28$

- Symmetric clipping is too restrictive for low-probability tokens
- Token at $p=0.01$ can only reach $p=0.012$ before clipping with $\epsilon=0.2$
- Wider upper bound lets rare but useful reasoning tokens (e.g., "Wait", "Recheck") grow faster

Fix 3 — Overlong reward shaping: Soft penalty zone before hard length cutoff instead of treating truncated = wrong.

Fix 4 — Dynamic sampling: Keep sampling until each prompt has mixed correct/incorrect outcomes → every prompt contributes gradient. Improves step efficiency but may increase wall-clock time.

Remember: DAPO's asymmetric clipping insight — symmetric trust regions disproportionately suppress rare tokens that may be critical for reasoning forks.

---

## 7. CISPO (MiniMax, 2025)

Core idea: Decouple clipping from gradient flow — clip the IS *weight* but don't mask the gradient.

Problem with PPO clipping: Tokens outside the clip range get zero gradient. But these are often the most informative tokens (reasoning pivots like "However", "Wait", "Aha" that have low base probability).

Objective:

$$
J^{\text{CISPO}} = \mathbb{E}\left[\text{sg}(\hat{\rho}_t) \cdot \hat{A}_t \cdot \log \pi_\theta(a_t \mid s_t)\right]
$$

- $\hat{\rho}_t = \text{clip}(\rho_t, 1-\epsilon_l, 1+\epsilon_h)$
- $\text{sg}(\cdot)$ = stop-gradient
- Only upper clipping $\epsilon_h$ matters in practice

vs PPO: PPO clips objective → zero grad. CISPO clips weight → gradient still flows, just bounded.

Result: 2x step-efficiency improvement over DAPO in MiniMax experiments.

Remember: CISPO = "keep the trust region intuition, but clip the weight rather than deleting the update." Soft alternative to PPO's hard masking.

---

## 8. MaxRL (Tajwar et al., 2026)

Core idea: Standard RL optimizes pass@1. Maximum likelihood optimizes an infinite mixture of pass@k. MaxRL interpolates between them.

Key insight:

$$
\log p_\theta(x) = -\sum_{k=1}^{\infty} \frac{(1-p_\theta(x))^k}{k}
$$

Standard RL = first-order term only. MLE = all terms.

Truncated objective: $J^{(T)} = -\sum_{k=1}^T \frac{(1-p_\theta(x))^k}{k}$

- $T=1$ → standard RL
- $T \to \infty$ → MLE
- $T=N$ (number of rollouts) → what MaxRL actually uses

Estimator: Average score functions of *successful* trajectories only:

$$
\hat{g}_N = \frac{1}{K}\sum_{i: r_i = 1} \nabla_\theta \log \pi_\theta(y_i \mid x)
$$

Effective advantage: $\hat{A}_i \propto \frac{r_i - \hat{r}}{\hat{r}}$ where $\hat{r} = K/N$

- Hard prompts (low $\hat{r}$) → successful rollouts get massive weight
- Easy prompts (high $\hat{r}$) → little extra emphasis

Benefits: Better pass@k, preserves output diversity, better test-time scaling efficiency.

Remember: More rollouts don't just reduce variance — they also make the *objective itself* a better approximation to MLE. Unique property.

---

## 9. DPPO (Qi et al., 2026)

Core idea: PPO's trust region is defined on the wrong quantity — use policy divergence instead of probability ratios.

Problem: IS ratio for rare tokens is volatile and a poor proxy for actual policy change. A token's probability can shift by 10x while barely affecting the full distribution. Also: framework mismatches (training vs inference kernels) amplify ratio noise for low-prob tokens.

Fix: Replace ratio-based masking with divergence-based masking (TV or KL):

$$
J^{\text{DPPO}} = \mathbb{E}\left[M_{\text{div}}\left(\hat{D}(\pi_\theta, \pi_{\theta_{\text{old}}}), \tau\right) \cdot \rho(\theta) \cdot \hat{A}\right]
$$

- Full-vocab divergence is expensive → binary or top-K approximations work well
- Key finding: <0.5% of updates cause instability (negative samples pushing too far)
- Blocking just those is enough to stabilize training

Remember: DPPO asks "what should we actually constrain?" — not the ratio of a single sampled token, but the divergence of the full distribution.

---

## 10. ScaleRL (Khatri et al., 2025)

Core idea: Not a new algorithm — a 400K GPU-hour empirical study of which design choices survive at scale.

Methodology: Fit sigmoidal performance-vs-compute curves → separate early learning speed from asymptotic performance. Methods that look strong at low compute may plateau early.

Key findings:

| Decision | Best choice |
| --- | --- |
| Training loop | Async (continuous rollout + immediate update) |
| Loss function | CISPO / GSPO > DAPO asymptotically |
| Precision | FP32 logits in LM head (fixes ratio noise) |
| Loss aggregation | Prompt-level averaging best |
| Zero-variance prompts | Exclude (don't resample like DAPO) |
| Easy prompts (>90% correct) | Exclude from future epochs → higher asymptote |

Remember: ScaleRL's main lesson — an intervention can change early speed, asymptotic performance, or both. These are not interchangeable. Always ask "does this survive scale?"

---

## Cross-Cutting Themes

1. Critic is dead (for now): Every post-PPO method drops the value model. LLMs start too strong for it to matter.
2. Std normalization hurts: Overweights nearly-solved prompts. Dr. GRPO and MaxRL both show this.
3. Loss aggregation = part of the method: Sample-level averaging introduces length bias. Token-level or prompt-level is better.
4. Trust regions are the active frontier: PPO's $\epsilon=0.2$ is surprisingly good, but DAPO (asymmetric), CISPO (soft), DPPO (divergence-based) all improve on it.
5. Open problems: Credit assignment, sample efficiency, very hard problems (zero pass rate), extension beyond math/code, empirical reliability across scales.
