# DDMRL — Assignments (Fall 2024)

High-level problem statements and the methods we implemented/tested across the four DDMRL assignments.

---

## Assignment 1 — Behavior Learning & Representations

**Problem.** Explore how different representation/behavior-learning choices affect policy quality in simple goal-reaching tasks: deterministic vs probabilistic encoders, continuous vs discrete action spaces, and unimodal vs multimodal policy modeling. Summarize core generative model families and run behavior-learning baselines (BC, GCBC, BeT) in fixed and changing-goal settings. :contentReference[oaicite:0]{index=0}

**What we analyzed & built.**
- **When deterministic encoders fail** and how **probabilistic encoders** capture ambiguity/uncertainty in observations. :contentReference[oaicite:1]{index=1}
- Ways to represent **multimodal actions**: **categorical bins**, **GMMs**, **normalizing flows**. :contentReference[oaicite:2]{index=2}
- **Continuous vs discrete** action spaces; why **Behavior Transformers (BeT)** discretize to model multi-modal behaviors. :contentReference[oaicite:3]{index=3}
- **Dataset coverage** and strategies to improve it (diverse demos, augmentation, active sampling). :contentReference[oaicite:4]{index=4}
- One-paragraph synopses of **GMM, VAE, GAN, EBM, Diffusion** and where they shine. :contentReference[oaicite:5]{index=5}

**Methods we tried (experiments).**
- **Behavior Cloning (BC):** Works in **fixed-goal**; struggles in **changing-goal** due to distribution shift. :contentReference[oaicite:6]{index=6}
- **Goal-Conditioned BC (GCBC):** Succeeds in both fixed and **changing-goal** thanks to goal input conditioning. :contentReference[oaicite:7]{index=7}
- **Behavior Transformer (BeT):** Learns **multimodal** choices (e.g., move down or right) and reduces entropy as it gains confidence. :contentReference[oaicite:8]{index=8}
- **BC (multimodal) baseline:** Tends to **average** modes (e.g., diagonal path), illustrating why multimodal modeling matters. :contentReference[oaicite:9]{index=9}

---

## Assignment 2 — Reducing Expert Query Cost

**Problem.** In an imitation/interactive-learning setting, naïvely querying an expert at **every step** leads to ~300K queries. Design policies to **reduce expert calls** while maintaining learning quality. :contentReference[oaicite:10]{index=10}

**What we analyzed & built.**
- Diagnosed waste: always calling `expert_action` each step produces heavy **redundancy**. :contentReference[oaicite:11]{index=11}
- **Method 1 — Random subsampling:** Query expert with probability *p* (e.g., 0.3) to cut calls ≈ by **1/3**. :contentReference[oaicite:12]{index=12}
- **Method 2 — Novelty filtering:** Query only when current observation is **novel** vs buffer (min Euclidean distance > threshold), driving calls down to ~**12K** while achieving steady success. :contentReference[oaicite:13]{index=13}
- Empirical takeaway: both approaches **slash query count**, with novelty filtering giving the largest reduction at similar success. :contentReference[oaicite:14]{index=14}

---

## Assignment 3 — RL vs BCRL vs SAC

**Problem.** Compare **pure RL** against **Behavior-Cloning-Regularized RL (BCRL)** and **Soft Actor-Critic (SAC)** on control tasks; analyze convergence (actor/critic), reward trends, success rate, and stability. :contentReference[oaicite:15]{index=15}

**What we analyzed & built.**
- **RL only:** actor/critic losses settle over time; batch rewards trend upward with stochastic variance; evaluation rewards and success rise as the policy improves. :contentReference[oaicite:16]{index=16}
- **BCRL (BC + RL):** Faster actor/critic convergence and quicker reward climb; BC anchors policy near good regions, stabilizing learning and **reaching 100% success** earlier. :contentReference[oaicite:17]{index=17}
- **Q-architecture discussion:** how **Double Q-Learning** mitigates overestimation; why **Dueling DQN** is less relevant in continuous actor-critic settings. :contentReference[oaicite:18]{index=18}
- **SAC vs BCRL/RL:** SAC’s **entropy maximization** and **automatic temperature** yield faster, steadier improvement and earlier high success. :contentReference[oaicite:19]{index=19}

---

## Assignment 4 — Policy Gradient: REINFORCE vs PPO

**Problem.** Train **REINFORCE** and **PPO** on **Pendulum-v1**, **LunarLanderContinuous-v3**, and **BipedalWalker-v3**; study stability, variance, and final returns across random seeds. :contentReference[oaicite:20]{index=20}

**What we analyzed & built.**
- **REINFORCE**: high-variance Monte-Carlo updates, no experience reuse, unconstrained steps—leads to **unstable/oscillatory** training, especially in continuous/high-dim environments (e.g., BipedalWalker). :contentReference[oaicite:21]{index=21}
- **PPO**: **baseline subtraction**, **clipped surrogate** to constrain policy change, and **experience reuse** produce higher returns and reduced variance across all three tasks; remaining variance suggests baseline tuning can matter. :contentReference[oaicite:22]{index=22}
- Observed outcomes: PPO > REINFORCE on **final episodic return** for all three envs; variance lowest on Pendulum, moderate on LunarLander, highest on BipedalWalker (most complex). :contentReference[oaicite:23]{index=23}

---
