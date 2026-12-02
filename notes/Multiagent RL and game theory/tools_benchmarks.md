# Multi-Agent RL and Game-Theoretic Learning: Tooling and Benchmarks (as of Nov 2026)

Perspective: 2-person team, ~3-week MIT 6.7920 project, laptop or single GPU (Colab).
Repo metadata (stars, last push, latest release) was pulled from the GitHub REST API on 2026-11-17 (`api.github.com/repos/<owner>/<repo>` and `/releases/latest`). Star counts are rounded.

## Which libraries exist, what they include, and how mature and maintained they are

### Takeaway
OpenSpiel (v2.0.x, July–Aug 2026, actively maintained by DeepMind) is the clear default for game-theoretic work: tabular CFR, MCCFR, NFSP, PSRO, MMD, and exact exploitability on Kuhn and Leduc. PettingZoo, SuperSuit, JaxMARL, Melting Pot, PokerKit, BenchMARL, Mava and PufferLib are also maintained. RLCard, EPyMARL, MARLlib and the original MAPPO repo (`marlbenchmark/on-policy`) have had no commits since 2024 and should be treated as legacy.

### Maintenance snapshot (GitHub API, 2026-11-17)
| Repo | Stars | Last push | Latest release | Status |
|---|---|---|---|---|
| google-deepmind/open_spiel | ~5.6k | 2026-11-14 | v2.0.2 (2026-08-12) | Active |
| Farama-Foundation/PettingZoo | ~3.6k | 2026-11-11 | 1.27.0 (2026-08-13) | Active |
| Farama-Foundation/SuperSuit | ~0.5k | 2026-09-12 | 3.11.0 (2026-05-31) | Active |
| FLAIROx/JaxMARL (now redirects to bold-lab-ai/JaxMARL) | ~0.9k | 2026-10-26 | v0.2.0 (2026-09-10); PyPI `jaxmarl` 0.2.0 | Active |
| google-deepmind/meltingpot | ~0.9k | 2026-10-13 | v2.4.1 (2026-09-30) | Active |
| uoftcprg/pokerkit | ~0.5k | 2026-10-12 | v0.7.7 (2026-10-12) | Active |
| facebookresearch/BenchMARL | ~0.7k | 2026-02-07 | 1.5.2 (2026-02-07) | Maintained, slowing |
| instadeepai/Mava (JAX) | ~0.9k | 2026-11-06 | no GH release | Active |
| PufferAI/PufferLib | ~6.6k | 2026-10-14 | 5.0-experiments (2026-09-13) | Active |
| Farama-Foundation/MAgent2 | ~1.0k | 2026-11-12 | n/a | Active |
| DLR-RM/stable-baselines3 | ~14k | 2026-10-26 | n/a | Active (single-agent) |
| datamllab/rlcard | ~3.6k | 2024-06-26 | 1.0.7 (2022-03-23) | Stale |
| uoe-agents/epymarl | ~0.7k | 2024-09-24 | v2.0.0 (2024-07-23) | Stale |
| Replicable-MARL/MARLlib | ~1.4k | 2024-11-28 | 1.0.3 (2023-04-25) | Stale |
| marlbenchmark/on-policy (official MAPPO) | ~2.1k | 2024-07-18 | none | Stale |
| TextArena/TextArena (was LeonGuertler/TextArena) | ~0.4k | 2026-10-05 | PyPI `textarena` 0.7.4 | Active |
| PrimeIntellect-ai/verifiers | ~4.8k | 2026-11-17 | v0.4.1 (2026-11-03) | Very active |
| huggingface/trl | ~19.8k | 2026-11-17 | v1.18.1 (2026-11-17) | Very active |
| spiral-rl/spiral | ~0.2k | 2026-03-27 | none | Research code |

Source for all rows: GitHub REST API (e.g. [open_spiel API](https://api.github.com/repos/google-deepmind/open_spiel)); PyPI JSON API ([open_spiel](https://pypi.org/pypi/open_spiel/json), [jaxmarl](https://pypi.org/pypi/jaxmarl/json), [textarena](https://pypi.org/pypi/textarena/json)).

### Cited Findings

**OpenSpiel**
- The core API and games are in C++ and exposed to Python. "Algorithms and tools are written both in C++ and Python." Colab notebooks are provided. Tutorials cover CFR and REINFORCE on Kuhn, Leduc and Goofspiel, plus replicator dynamics — [OpenSpiel GitHub](https://github.com/google-deepmind/open_spiel)
- PyPI `open_spiel` 2.0.2 requires Python >=3.11 — [PyPI](https://pypi.org/pypi/open_spiel/json)
- OpenSpiel 2.0 (2026-07-14) was a major release. It added state, observation and action structs, standard trajectories, LM fine-tuning and QLoRA examples (Gemma 3/4, HF models), an MCP server example, Windows and Linux-arm64 wheels, C++20, and Python 3.14 support. It dropped Python 3.9/3.10, removed the TF1 examples, marked the Julia/Go/Rust APIs unmaintained, and added `pokerkit` as an optional dependency for a Python PokerKit wrapper game. Much of the 1.6→2.0 work supports Kaggle Game Arena — [OpenSpiel v2.0 release notes](https://github.com/google-deepmind/open_spiel/releases/tag/v2.0); [blog post](https://mlanctot.info/introducing_open_spiel_2.0/)
- Algorithm status table, where "Thorough" means tested against known values or paper results:
  - Thorough: CFR, CFR-BR, external- and outcome-sampling MCCFR, Exploitability/Best response, sequence-form LP, Lemke-Howson (via nashpy), Deep CFR, NFSP, PSRO, XFP, Exploitability Descent, RPG/QPG, RCFR, α-Rank, replicator dynamics, A2C, DQN, AlphaZero.
  - Light: MMD (dilated entropy), ESCHER, PPO, LOLA/LOLA-DiCE, Nash-Q, WoLF-PHC, Correlated Q, Stackelberg LP, MIP-Nash, PSRO_rn, mean-field-game algorithms.
  - Known issues: NeuRD.
  - [OpenSpiel algorithms.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/algorithms.md)
- Python algorithm files on master include `cfr.py`, `discounted_cfr.py`, `cfr_br.py`, `external_sampling_mccfr.py`, `outcome_sampling_mccfr.py`, `exploitability.py`, `best_response.py`, `fictitious_play.py`, `double_oracle.py`, `psro_v2/`, `jpsro.py`, `mmd_dilated.py`, `regret_matching.py`, `projected_replicator_dynamics.py`, `sequence_form_lp.py`, `matrix_nash.py`, `lp_solver.py`, `wolf_phc.py`, `efr.py`, `gambit.py` and `alpha_zero/`. There are JAX implementations of NFSP, DQN, Deep CFR, RCFR, policy gradient and opponent shaping, and PyTorch implementations of NFSP, DQN, Deep CFR, ESCHER, NeuRD, PPO, policy gradient and RCFR — [GitHub API directory listing](https://api.github.com/repos/google-deepmind/open_spiel/contents/open_spiel/python/algorithms)
- There is a new `open_spiel/python/scale` JAX framework (PPO, MMD, `mctx`-based AlphaZero-style search, league/population training), with configs such as `mmd_kuhn_poker.py`, `mmd_gin_rummy.py` and `hearts_mmd_from_scratch.py`. Examples include `mmd_example.py`, `mmd_matrix_example.py` and `mmd_nash_example.py` — [algorithms.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/algorithms.md); [GitHub tree API](https://api.github.com/repos/google-deepmind/open_spiel/git/trees/master?recursive=1)
- **R-NaD:** a recursive search of the master tree found no file whose path contains "rnad". R-NaD is also not listed in algorithms.md — [GitHub tree API](https://api.github.com/repos/google-deepmind/open_spiel/git/trees/master?recursive=1); [algorithms.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/algorithms.md)
- The games table lists 102 games. All of these are fully supported (green): Kuhn poker, Leduc poker, Goofspiel, Liar's Dice, Tiny Hanabi, Tiny Bridge, Negotiation, Matching Pennies (3P), Prisoner's Dilemma. Dark Hex and Battleship are lightly tested — [OpenSpiel games.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/games.md)

**PettingZoo, SuperSuit and SB3**
- PettingZoo provides two APIs. The default AEC (Agent Environment Cycle, turn-based) API is used through `make("aec", ...)`, and a Parallel API covers simultaneous moves. Environment families: Atari (multi-player Atari 2600), Butterfly (cooperative graphical), Classic (card and board games), SISL (2 cooperative environments) — [PettingZoo GitHub](https://github.com/Farama-Foundation/PettingZoo)
- SuperSuit is a separate wrapper library (frame stacking, observation normalization, etc.) for PettingZoo and Gymnasium — [PettingZoo GitHub](https://github.com/Farama-Foundation/PettingZoo)
- The official SB3 tutorials are "PPO for Knights-Archers-Zombies" (vectorized, CNN, with SuperSuit preprocessing) and "Action Masked PPO for Connect Four" (AEC). Both use parameter sharing, so one PPO model controls every agent. The page says SB3 "is designed for single-agent RL and does not directly support multi-agent algorithms" and that the tutorials are for demonstration only — [PettingZoo SB3 tutorials](https://pettingzoo.farama.org/tutorials/sb3/)

**JaxMARL**
- Environments: MPE, Overcooked, OvercookedV2, Multi-Agent Brax, Hanabi, SMAX, STORM, JaxNav, Coin Game, Switch Riddle, JaxRobotarium. Algorithms: IPPO, MAPPO, IQL, VDN, QMIX, TransfQMIX, SHAQ, PQN-VDN (external purejaxql). The README recommends CUDA 13 for GPU — [JaxMARL GitHub](https://github.com/FLAIROx/JaxMARL)
- The repo now redirects to the `bold-lab-ai` organization, while install commands still reference FLAIROx — [JaxMARL GitHub](https://github.com/FLAIROx/JaxMARL); GitHub API

**RLCard**
- Games: Blackjack, Leduc Hold'em, Limit and No-limit Texas Hold'em, Dou Dizhu, Mahjong, UNO, Gin Rummy, Bridge. Algorithms: DMC, DQN, NFSP, CFR. Has PettingZoo support and a PyTorch implementation — [RLCard GitHub](https://github.com/datamllab/rlcard)

**BenchMARL**
- Algorithms: MAPPO, IPPO, MADDPG, IDDPG, MASAC, ISAC, QMIX, VDN, IQL.
- Environments: VMAS (27 tasks, vectorized), SMACv2 (15), PettingZoo MPE (8), SISL (2), MeltingPot (49), MAgent2 (1).
- TorchRL backend, Hydra configs, marl-eval output format, CPU training is configurable.
- Paper: Bettini, Prorok & Moens, JMLR 25(217), 2024.
- [BenchMARL GitHub](https://github.com/facebookresearch/BenchMARL)

**Melting Pot and PokerKit**
- Melting Pot v2.4.1 was released 2026-09-30. BenchMARL wraps 49 Melting Pot tasks — GitHub API; [BenchMARL GitHub](https://github.com/facebookresearch/BenchMARL)
- PokerKit v0.7.7 was released 2026-10-12. OpenSpiel 2.0 ships an optional PokerKit wrapper game — GitHub API; [OpenSpiel v2.0 release notes](https://github.com/google-deepmind/open_spiel/releases/tag/v2.0)

### Inferences
- **The stale libraries:**
  - For MAPPO/QMIX baselines, JaxMARL (GPU) or BenchMARL (PyTorch/TorchRL) are better choices than EPyMARL or MARLlib. MARLlib depends on an old Ray RLlib (background knowledge, not verified here) and has not had a release since April 2023.
  - RLCard still installs and works for Leduc and Limit Hold'em, but its last release was 2022. For poker game-theory work, OpenSpiel already includes Leduc and Kuhn with exploitability tools, so RLCard adds little.
- **Python vs C++ in OpenSpiel:** the Python tabular CFR plus `exploitability.py` path is the standard one in the tutorials. C++ versions exist for speed (background knowledge: OpenSpiel also has C++ CFR and best-response code bound to Python, e.g. `pyspiel.TabularBestResponse`; the exact bindings were not verified this session).
- **R-NaD:** R-NaD was present in OpenSpiel 1.x as `open_spiel/python/algorithms/rnad/` (background knowledge). It is absent from master now, so it was probably removed in 2.0, possibly with other JAX/TF code. A team wanting R-NaD should pin an older OpenSpiel (1.5/1.6, Python 3.9–3.11) or reimplement it. Treat this as uncertain.

### Gaps
- Melting Pot's current substrate and scenario count, and its install friction (dmlab2d), were not checked this session.
- PokerKit's feature details (it is a no-limit/variant poker state machine, per background knowledge) were not checked this session.
- Mava's and PufferLib's specific environment lists and algorithms were not fetched.
- Whether R-NaD was deliberately removed was not confirmed; the v2.0 release-notes excerpt read was truncated after the Games list.

## Typical training times for small experiments (CPU or single GPU)

### Takeaway
The only hard numbers found come from the JaxMARL paper. A single PPO run takes about 1 min on Overcooked, about 1.5 min on MPE, about 10 min on SMAX and about 450 min on Hanabi. Vectorizing runs gives 10^4x-scale throughput. No authoritative wall-clock numbers turned up for CFR on Leduc or NFSP on Kuhn. Background knowledge says these are seconds-to-minutes CPU jobs (see Inferences).

### Cited Findings
- **JaxMARL headline speedups:**
  - About 14x faster than existing approaches for a single run, and up to 12,500x when runs are vectorized (IPPO, MPE).
  - 31x faster than SMAC on SMAX.
  - 40,000x faster for vectorized SMAX runs on a single NVIDIA 2080.
  - QMIX: 1,024 runs in 198.4 s, versus 1 h 10 min for one PyMARL run.
  - Q-learning on MPE Simple Spread: 130 s, versus over an hour in PyMARL.
  - [JaxMARL paper arXiv:2311.10090 (v6)](https://arxiv.org/html/2311.10090v6)
- **JaxMARL Table 2, mean minutes per single run (PPO / Q-learning):** SMAX 10 / 60, Overcooked 1 / 10, MPE 1.5 / 2, Hanabi 450 (PPO only) — [JaxMARL paper](https://arxiv.org/html/2311.10090v6)
- **JaxMARL Table 3, steps/s with random actions (original vs JAX at 1 / 100 / 10k envs):**
  - MPE Simple Spread: 8.3e4 vs 5.5e3 / 5.2e5 / 4.0e7
  - Overcooked: 1.9e3 vs 3.6e3 / 3.0e5 / 1.7e7
  - SMAC 2s3z: 8.3e1 vs 5.4e2 / 4.5e4 / 2.7e6
  - A single JAX environment can be slower than the original (MPE). The gain comes from vectorization.
  - [JaxMARL paper](https://arxiv.org/html/2311.10090v6)
- OpenSpiel's Kuhn CFR example defaults to 100 iterations and prints exploitability every 10 — [example code via HF dataset mirror](https://huggingface.co/datasets/kye/all-deepmind-code-python/viewer/default/train?p=52)
- Kuhn poker in OpenSpiel has 12 information states — [course project PDF](https://oussoren.github.io/poker_project.pdf)

### Inferences
- **CFR, NFSP and PSRO (background knowledge, not verified this session):**
  - Tabular CFR on Kuhn reaches exploitability around 1e-3 in hundreds to a few thousand iterations, in seconds on a laptop.
  - Leduc has 936 information states. Python CFR runs on the order of 1k–10k iterations in minutes, and exact exploitability via best response takes well under a second per evaluation.
  - NFSP on Kuhn or Leduc needs on the order of 1e5–1e6+ episodes, roughly tens of minutes to a few hours on CPU in Python.
  - PSRO with an RL best-response oracle costs (number of PSRO iterations) × (one RL training run). An exact best-response oracle is far cheaper on Kuhn and Leduc.
  - Verify all of these figures empirically in week 1.
- **Overcooked on Colab:** JaxMARL IPPO/MAPPO on Overcooked is realistic on a free or cheap Colab GPU, at minutes per run. A 3-week project can therefore afford many seeds and sweeps. Hanabi (about 7.5 GPU-hours per run on the paper's hardware) is borderline.
- **Without JAX:** PyTorch MAPPO via BenchMARL on non-vectorized PettingZoo or Melting Pot will be much slower. Melting Pot in particular is likely too heavy for a 3-week laptop project.

### Gaps
- No primary source was found with measured wall-clock time for CFR on Leduc or NFSP on Kuhn on specified hardware.
- No GPU model was stated for JaxMARL Table 2 in the portion read; Appendix E was truncated.
- No BenchMARL timing benchmarks exist in its README.

## Which environments have known equilibria or optimal values, for validation

### Takeaway
For exact verification, use OpenSpiel's Kuhn and Leduc poker (exact exploitability or NashConv via best response, plus a sequence-form LP solver) and normal-form or matrix games (LP and Lemke-Howson Nash solvers). Cooperative benchmarks such as Overcooked, MPE and SMAX have no ground-truth optimum, so comparison there is against published baseline returns.

### Cited Findings
- OpenSpiel's "Exploitability / Best response" is rated Thorough, along with sequence-form LP (Nash in two-player zero-sum extensive-form games), Lemke-Howson via nashpy, and MIP-Nash (Light). These let you compute equilibria and exact exploitability for small games independently of the learner — [algorithms.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/algorithms.md)
- Rudolph, Lichtle, Mohammadpour, Bayen, Kolter, Zhang, Farina, Vinitsky & Sokota, "Reevaluating Policy Gradient Methods for Imperfect-Information Games" (ICLR 2026):
  - Over 7,000 runs, "FP-, DO-, and CFR-based approaches fail to outperform generic policy gradient methods."
  - The authors release "the first broadly accessible exact exploitability computations for five large imperfect-information games."
  - Useful as a ready-made benchmark and evaluation harness beyond Leduc, with exact exploitability. Farina is MIT faculty.
  - [arXiv:2502.08938](https://arxiv.org/abs/2502.08938); [PDF on MIT site](https://www.mit.edu/~gfarina/2026/iclr26_reevaluating/iclr26_reevaluating.pdf)
- A 2025 paper reports OpenSpiel-compatible exact exploitability computation in under 2 minutes on commodity hardware for larger games — [arXiv 2502.08938 HTML](https://arxiv.org/html/2502.08938v3) (search snippet; context not fully verified)

### Inferences
- **Kuhn poker (background knowledge, widely known, not fetched):** the game value is −1/18 for player 1 (first to act) under Nash equilibrium. There is a one-parameter family of equilibria for player 1, with the bet-with-J probability α ∈ [0, 1/3]. Both facts make good unit tests.
- **Leduc:** a CFR run to very low exploitability serves as a reference, and the sequence-form LP solves Leduc exactly.
- **Matrix games:** RPS has the uniform equilibrium with value 0. Matching pennies and Prisoner's Dilemma have known equilibria. Normal-form games loaded in OpenSpiel can be solved with `matrix_nash`/`lp_solver`. These suit studies of last-iterate vs average-iterate convergence (e.g. MMD, OMD, regret matching).
- **Other games:** Coin Game and the Iterated Prisoner's Dilemma (JaxMARL, OpenSpiel's LOLA code) have analytically understood outcomes (defection vs cooperation) but no single optimal value. Tiny Hanabi in OpenSpiel has small, known optimal joint policies (background knowledge).

### Gaps
- −1/18 and the Leduc information-set count (936) were not confirmed via a fetched source this session. Cite Kuhn (1950) or the OpenSpiel paper in the final report.
- The names of the five large games in the ICLR 2026 paper were not retrieved.

## Small LLM multi-agent RL frameworks and their compute requirements

### Takeaway
The ecosystem exists and is active: TextArena (100+ text games), UnstableBaselines (single-GPU TextArena self-play with LoRA), verifiers + prime-rl (multi-agent environment class with Kuhn Poker examples), TRL, and the SPIRAL research code. Published self-play results still use multi-H100 compute. A 3-week single-GPU project should use models of 0.5–1.7B parameters with LoRA and very small games (Kuhn poker, TicTacToe), and should expect noisy results.

### Cited Findings
- **TextArena:** 100+ text-game environments (single, two and multi-player) with a Gym-style API and an MIT license. Paper: arXiv:2504.11442 (Guertler et al., 2025). Integrations include UnstableBaselines, SPIRAL, and the NeurIPS 2025 MindGames competition (findings arXiv:2605.29512). Releases come every few weeks through 2025–2026 — [TextArena GitHub](https://github.com/TextArena/TextArena)
- **UnstableBaselines:** an asynchronous online multi-agent RL library for TextArena. It is LoRA-first, "designed to run learning algorithms on a single GPU," defaults to mirror self-play, and keeps a checkpoint pool plus fixed external-LLM opponents. No memory or time figures are published — [UB docs](https://ub.readthedocs.io/en/latest/introduction/overview.html)
- **SPIRAL** (arXiv 2506.24119, ICLR 2026): fully online multi-turn multi-agent RL using vLLM and TextArena. Games are TicTacToe, Kuhn Poker and Simple Negotiation. It introduces role-conditioned advantage estimation (RAE). Qwen3-4B-Base trained on Kuhn Poker alone gained +8.6% on math and +8.4% on general reasoning — [HF papers page](https://huggingface.co/papers/2506.24119). A third-party summary claims 8 H100s for 25 h per experiment; this is not verified against the paper — [Moonlight review](https://www.themoonlight.io/review/spiral-self-play-on-zero-sum-games-incentivizes-reasoning-via-multi-agent-multi-turn-reinforcement-learning)
- **prime-rl / verifiers:**
  - Single-GPU runs are supported mainly for debugging. Production uses one inference node plus one or more trainer nodes.
  - Reverse-text on Qwen3-0.6B trains on a single consumer GPU in minutes. Wordle on Qwen3-1.7B needs 2–4 H100s for a few hours.
  - A Prime Intellect blog describes multi-agent environments with self-play, including Proposer-Solver and Kuhn-Poker variants.
  - [prime-rl docs](https://docs.primeintellect.ai/prime-rl); [Prime Intellect multi-agent blog](https://primeintellect.ai/blog/multi-agent-systems)
- OpenSpiel 2.0 adds LM fine-tuning and QLoRA examples (Gemma 3/4, HF models) and an MCP server, which allows LLM agents to play OpenSpiel games — [OpenSpiel v2.0 release notes](https://github.com/google-deepmind/open_spiel/releases/tag/v2.0)
- TRL v1.18.1 was released 2026-11-17 — GitHub API

### Inferences
- **Feasible single-GPU LLM project:** use Qwen3-0.6B or 1.7B (or a similar small model) with LoRA and GRPO (TRL or UnstableBaselines) on Kuhn poker in TextArena or OpenSpiel. Evaluate exploitability by extracting the LLM's action probabilities at each of Kuhn's 12 information states and running OpenSpiel's exact best response. This anchors a noisy LLM experiment to an exact game-theoretic metric.
- On free Colab (T4, 16 GB), vLLM-based rollout plus training is tight even for 1.7B. A paid A100/L4 or a lab GPU is safer (background knowledge).

### Gaps
- No primary source gave a minimum GPU memory or time for TextArena self-play with small models.
- I did not verify whether TRL has a built-in multi-agent self-play trainer. I believe it does not and self-play must be scripted around `GRPOTrainer`, but this is unverified.

## Recommendations: which stack is best for which type of project

### Takeaway
Match the stack to the question:
- **Equilibrium computation and learning dynamics:** OpenSpiel (Python, CPU).
- **Cooperative or deep MARL at scale:** JaxMARL on a Colab GPU.
- **Classic PyTorch MARL baselines:** BenchMARL.
- **LLM self-play:** TextArena + UnstableBaselines or TRL, but only with a small model, tiny games and an exact-evaluation anchor.

### Cited Findings (supporting the recommendations)
- OpenSpiel bundles CFR, MCCFR, NFSP, PSRO, MMD, exploitability, LP solvers, Kuhn, Leduc and matrix games, with "Thorough" testing against known values — [algorithms.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/algorithms.md)
- JaxMARL runs PPO on Overcooked in about 1 min and on MPE in about 1.5 min per run, and vectorized runs give 10^4x speedups — [JaxMARL paper](https://arxiv.org/html/2311.10090v6)
- BenchMARL covers 9 standard algorithms over VMAS, PettingZoo, MeltingPot, SMACv2 and MAgent2, with marl-eval reporting — [BenchMARL GitHub](https://github.com/facebookresearch/BenchMARL)
- SB3 plus PettingZoo is only parameter-shared single-agent PPO, "for demonstration" — [PettingZoo SB3 tutorials](https://pettingzoo.farama.org/tutorials/sb3/)
- Policy-gradient methods such as PPO match or beat FP/DO/CFR-based deep methods in exact-exploitability evaluations. This makes "PPO/MMD vs NFSP/PSRO/Deep CFR on Leduc with exact exploitability" a timely and cheap project — [ICLR 2026 paper](https://arxiv.org/abs/2502.08938)

### Inferences (recommendation matrix)
| Project type | Recommended stack | Why | Compute |
|---|---|---|---|
| Regret minimization / last-iterate convergence (CFR, CFR+, DCFR, MMD, OMD) on Kuhn, Leduc and matrix games | OpenSpiel Python (`cfr.py`, `discounted_cfr.py`, `mmd_dilated.py`, `exploitability.py`) | Exact exploitability, known equilibria | Laptop CPU |
| Deep game-theoretic RL (NFSP, PSRO, Deep CFR, ESCHER vs PPO/MMD) on Leduc | OpenSpiel (PyTorch/JAX NFSP, `psro_v2`, `scale/` MMD) | Exact evaluation; replicates the ICLR'26 "reevaluating PG" setting | CPU, or 1 GPU optional |
| Cooperative MARL / coordination / zero-shot coordination (Overcooked, Hanabi, SMAX, MPE) | JaxMARL (IPPO/MAPPO/QMIX) | Minutes per run, many seeds possible | Colab GPU |
| Social dilemmas / opponent shaping (Coin Game, IPD, LOLA) | JaxMARL Coin Game/STORM, or OpenSpiel LOLA / JAX `opponent_shaping.py` | Fast; behaviour is well understood | CPU or GPU |
| PyTorch MARL baseline comparisons | BenchMARL (VMAS is vectorized; avoid Melting Pot and SMACv2 in a 3-week window) | Maintained, standard algorithms, plotting tools | 1 GPU |
| Poker beyond Leduc (NLHE variants) | PokerKit (via OpenSpiel wrapper), or RLCard (legacy) | Rules engine; no exact exploitability at that scale | CPU |
| LLM self-play / LLM game reasoning | TextArena + UnstableBaselines, or TRL GRPO; verifiers/prime-rl if multi-GPU is available | Active ecosystem; anchor to exact Kuhn exploitability via OpenSpiel | ≥1 modern GPU (A100/L4 preferable) |
| Avoid for a new project | MARLlib, EPyMARL, `marlbenchmark/on-policy`, SB3 as a "MARL" library | Stale since 2023–2024, or not real MARL | — |

- **Practical guidance:** pin library versions in week 1. Reproduce one known number before running novel experiments (CFR exploitability on Kuhn falling toward 0; JaxMARL Overcooked IPPO reaching published returns). Reserve week 3 for seeds and plots.

### Gaps
- No head-to-head comparison of JaxMARL vs BenchMARL vs Mava wall-clock on the same task was found.
- Colab GPU availability and type (T4 vs L4/A100) in late 2026 was not checked.
