# Archived idea: same-day delivery dispatch timing (Nov 3, 2026)

RL decides only WHEN a truck leaves the distribution center (Dynamic Dispatch Waves Problem,
Klapp, Erera & Toriello 2018), with a route-compactness term in the reward. Main method SARSA(lambda)
with linear features, validated against exact DP on a small instance; PPO/DQN and threshold,
fixed-wave and hindsight baselines.

- proposal_v1_pickup.tex: dynamic pickup/assignment version
- proposal_v2_when_only.tex: first timing-only version
- proposal_v3_zones.tex: timing + which zone (SARSA(lambda))
- proposal_v4_final_timing_only.tex/.pdf: last version before switching to poker (timing only)

Switched on Nov 17, 2026 to a multi-agent poker self-play project (see ../proposal.tex and ../../project).
