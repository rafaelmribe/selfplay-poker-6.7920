# Self-Play and Equilibrium Learning in Imperfect-Information Zero-Sum Games (focus 2019–2026)

Verification legend: **[V]** = checked against a primary or near-primary source during this research session. **[M]** = from background knowledge. These are well-known papers, but the venue, year, or arXiv ID were not re-checked this session, so spot-check them before citing in a writeup. Anything uncertain is flagged inline.

## Toy poker games with known solutions, and how exploitability is computed

### Takeaway
Von Neumann poker has a fully closed-form equilibrium as a function of bet size B. With B = 2 (pot-sized bet): P1 bets if X < 1/9 or X > 7/9, P2 calls if Y > 5/9, and the value is +1/9 to P1. Kuhn poker has a one-parameter family of equilibria with value −1/18 for P1. Leduc (936 infosets) is small enough that tabular CFR in OpenSpiel solves it to about 1e-6 exploitability. In all three, exploitability is computed exactly with a best-response tree walk (OpenSpiel `exploitability` / `nash_conv`). That makes them good testbeds where every claim can be verified.

### Cited Findings
**Von Neumann poker (Ferguson & Ferguson, "On the Borel and von Neumann Poker Models")** [V, text extracted from the PDF]
- Setup: each player gets an independent hand X, Y ~ U[0,1] and antes 1. P1 bets B or checks. A check means immediate showdown for ±1. After a bet, P2 calls (showdown for ±(B+1)) or folds (P1 wins 1). — [Ferguson & Ferguson PDF](https://www.math.ucla.edu/~tom/papers/poker1.pdf)
- Theorem 2 (von Neumann's result): value V(B) = B / ((B+1)(B+4)). P1 checks iff a < X < b, with a = B/((B+1)(B+4)) and b = (B²+4B+2)/((B+1)(B+4)). P2 calls iff Y > c, with c = B(B+3)/((B+1)(B+4)). Also 0 < a < c < b < 1. — [Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf)
- With B = 2: a = 1/9, b = 7/9, c = 5/9, V = 1/9. The game favors P1. dV/dB = 0 at B = 2, so the optimal fixed bet size is exactly pot-sized. — [Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf)
- P1's optimal strategy is unique. P2 has many optimal strategies (von Neumann found them all), but the admissible one is unique: the threshold strategy above. Bluffing should use the *worst* hands, and bluffing with other hands is a mistake. — [Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf)
- The Borel model ("La Relance": no bet means fold) is also closed form. With B = 2: P1 bets iff X > 1/4, P2 calls iff Y > 1/2, value −1/4. — [Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf)
- Venue: the PDF itself does not show the venue. From memory it is *Game Theory and Applications* Vol. 9 (2003), pp. 17–32 [M, uncertain].
- Extensions: "Newman poker" lets P1 choose the bet size after seeing X (Newman 1959, cited in Ferguson & Ferguson). A 2026 arXiv paper (Spears) introduces "Limit Continuous Poker", which interpolates between fixed-bet and no-limit continuous poker. — [arXiv 2606.01390](https://arxiv.org/html/2606.01390). A search snippet also attributed closed-form values for a "flip probability" variant to Bernasconi, Lorenz & Spöhel. I did not verify this source.

**Kuhn poker** (Kuhn 1950, *Contributions to the Theory of Games* I [M])
- The equilibria form a one-parameter family indexed by α ∈ [0, 1/3]. The game value is −1/18 per hand for P1 and +1/18 for P2. — [arXiv 2605.09150 (AlphaExploitem)](https://arxiv.org/pdf/2605.09150); [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)
- Standard family [M; textbook result, e.g. Wikipedia "Kuhn poker"]. P1 with J bets with prob α, with K bets with prob 3α, and with Q always checks, then calls a bet with prob α + 1/3. P2 always bets or calls with K. With Q, P2 checks after a check and calls a bet with prob 1/3. With J, P2 never calls and bluffs after a check with prob 1/3.
- 12 information sets in total (6 per player) [M], so the sequence-form LP and exact best response are trivial.

**Leduc hold'em** (Southey et al., "Bayes' Bluff", UAI 2005 [M])
- 6-card deck (J, Q, K × 2), two betting rounds, one public card. OpenSpiel's Leduc has 936 infosets [M]. One 2026 paper ran OpenSpiel tabular CFR for 10^6 iterations to reach exploitability below 1e-6. — [arXiv 2604.25796 (StratFormer)](https://arxiv.org/pdf/2604.25796)
- The game value for P1 is about −0.0856 [M, uncertain; recompute with OpenSpiel `expected_game_score` on a CFR+ solution].

**Exploitability and NashConv**
- NashConv(σ) = Σ_i [max_{σ'_i} u_i(σ'_i, σ_{−i}) − u_i(σ)]. In two-player zero-sum games, NashConv = 2ε when ε is defined per player, as some papers do. — [arXiv 2605.09150](https://arxiv.org/pdf/2605.09150)
- OpenSpiel provides tabular exact best response and exploitability for Kuhn and Leduc (the "(Tabular) Exploitability" component). — [OpenSpiel paper, arXiv 1908.09453](https://www.arxiv-vanity.com/papers/1908.09453/)
- Exact exploitability for larger games (Dark Hex 3×3, Phantom TTT) was mostly unavailable publicly. Rudolph et al. built and released it in the `exp-a-spiel` repo. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v2)
- Pitfall: some tutorials measure "exploitability" as |avg value − (−1/18)|. That checks convergence against the known value. It is not a best-response exploitability. — [r-heller CFR tutorial](https://r-heller.github.io/strategy-in-r/sec-cfr.html)

### Inferences
- Von Neumann poker is a strong *verifiable* testbed. Discretize hands into N buckets (or use a continuous-action/continuous-type policy net) and compare the learned thresholds to (a, b, c) = (1/9, 7/9, 5/9) and the value to 1/9. Exploitability of a threshold policy can be computed analytically by integrating against the best-response threshold. In the discretized game, solve it exactly with an LP or CFR and watch the discretization error vanish as N → ∞.
- Because P2's optimal strategy is non-unique (only the admissible one is unique), a learner that "converges" can land on a non-threshold optimal P2 strategy. That is a nice subtlety for analyzing last-iterate vs. average-iterate behavior and regularization-induced selection. Entropy or magnet regularization should pick out particular equilibria (quantal response equilibrium limits).
- Convention check: OpenSpiel's `exploitability.exploitability()` returns NashConv / num_players (from memory of the code, [M]), while `nash_conv()` returns the sum. Papers differ, so state the convention.

### Gaps
- I did not confirm the exact venue and page numbers of Ferguson & Ferguson.
- I did not verify the exact Leduc game value or the OpenSpiel infoset count from an official doc.
- I did not verify the Bernasconi–Lorenz–Spöhel closed form for the flip variant.

## Algorithms: CFR family, Deep CFR, NFSP, PSRO, MMD, R-NaD/DeepNash, ReBeL, Student of Games, Libratus/Pluribus

### Takeaway
Tabular regret minimization (CFR+ / DCFR / PCFR+) is the exact workhorse, with **average-iterate** convergence at O(1/√T) theory and much faster in practice. Since 2019 the frontier has moved in three directions: (1) deep function approximation (Deep CFR, DREAM, ESCHER, NFSP, PSRO); (2) search plus learned values (DeepStack, Libratus, Pluribus, ReBeL, Student of Games); (3) **regularized last-iterate dynamics** that make plain policy-gradient self-play converge (R-NaD/DeepNash, MMD). The 2025–26 empirical takeaway is that well-tuned generic PG (PPO/MMD) matches or beats FP-, DO- and CFR-based deep RL on exactly evaluated benchmarks.

### Cited Findings
**Classic / tabular**
- CFR: Zinkevich, Johanson, Bowling, Piccione, NeurIPS 2007 [M]. MCCFR: Lanctot et al., NeurIPS 2009 [M]. CFR+: Tammelin 2014, [arXiv 1407.5042](https://arxiv.org/abs/1407.5042) [M]. CFR+ was used to essentially solve heads-up limit hold'em (Bowling et al., *Science* 2015) [M].
- DCFR (discounted CFR, with LCFR as a special case): Brown & Sandholm, AAAI 2019, [arXiv 1809.04040](https://arxiv.org/abs/1809.04040) [M].
- Predictive CFR+ / PCFR+: Farina, Kroer, Sandholm, AAAI 2021 [M].
- XFP / fictitious play in extensive form: Heinrich, Lanctot, Silver, ICML 2015 [M].

**Deep / model-free**
- NFSP: Heinrich & Silver 2016, [arXiv 1603.01121](https://arxiv.org/abs/1603.01121) [M]. It is an arXiv preprint. Mark the venue as "arXiv/NIPS DRL workshop" (uncertain).
- PSRO: Lanctot et al., NeurIPS 2017, "A Unified Game-Theoretic Approach to Multiagent RL". — [arXiv 1711.00832](https://arxiv.org/pdf/1711.00832) [V for the arXiv ID]
- PSRO survey: Bighashdel, Wang, McAleer, Savani, Oliehoek, IJCAI 2024 Survey Track. PSRO generalizes Double Oracle with a meta-strategy solver and any approximate best-response oracle. The survey lists open problems: scaling in the number of players, fully parallel PSRO, and equilibrium refinements. — [arXiv 2403.02227](https://arxiv.org/html/2403.02227v2); [IJCAI](https://ijcai.org/proceedings/2024/0880.pdf) [V]
- PSRO variants [M]: α-PSRO (Muller et al., ICLR 2020), Pipeline PSRO (McAleer et al., NeurIPS 2020), XDO (McAleer et al., NeurIPS 2021).
- Deep CFR: Brown, Lerer, Gross, Sandholm, ICML 2019, [arXiv 1811.00164](https://arxiv.org/abs/1811.00164) [M]. DREAM: Steinberger, Lerer, Brown 2020 arXiv (2006.10410) [M]. ESCHER: McAleer, Farina, Lanctot, Sandholm, ICLR 2023 [M].
- **MMD (magnetic mirror descent)**: Sokota, D'Orazio, Kolter, Loizou, Lanctot, Mitliagkas, Brown, Kroer, "A Unified Approach to RL, Quantal Response Equilibria, and Two-Player Zero-Sum Games", ICLR 2023 (arXiv 2206.05825; NeurIPS 2022 workshop version). It is the first linear-convergence proof for a first-order solver to QRE in EFGs. As a tabular self-play Nash solver it is competitive with CFR, and it is competitive with PPO in single-agent deep RL. Code: github.com/ssokota/mmd. — [arXiv](https://arxiv.org/abs/2206.05825); [ICLR](https://iclr.cc/virtual/2023/poster/11487) [V]
- **"Reevaluating Policy Gradient Methods for Imperfect-Information Games"**: Rudolph, Lichtlé, Mohammadpour, Bayen, Kolter, Zhang, Farina, Sokota, ICLR 2026 (arXiv 2502.08938, Feb 2025). Exact exploitability was computed on 3×3 Dark Hex, Phantom TTT and their "Abrupt" variants. Over 5600 runs in v1 (over 7000 per the ICLR page), FP-, DO- and CFR-based DRL fail to outperform generic PG (PPO, MMD). The paper also notes the known risk that cyclic best-response dynamics can make naive approaches maximally exploitable. Code: github.com/nathanlct/IIG-RL-Benchmark and github.com/gabrfarina/exp-a-spiel. — [arXiv](https://arxiv.org/html/2502.08938v2); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10006833) [V]. The author list beyond Rudolph, Farina and Sokota is from memory [M].

**Regularized dynamics at scale**
- Perolat et al., "From Poincaré Recurrence to Convergence in Imperfect Information Games: Finding Equilibrium via Regularization", ICML 2021 [M]. This is the theory behind R-NaD.
- **DeepNash / R-NaD**: Perolat et al., "Mastering the Game of Stratego with Model-Free Multiagent RL", *Science* 2022 (arXiv 2206.15378). It is model-free self-play with no search. R-NaD modifies the learning dynamics so they converge to an approximate NE instead of cycling. Results: 84% win rate on Gravon against humans (all-time top-3 ranking) and >97% against prior Stratego bots. — [arXiv](https://www.arxiv.org/abs/2206.15378); [DeepMind blog](https://deepmind.google/discover/blog/mastering-stratego-the-classic-game-of-imperfect-information/) [V for content]. *Science* vol. 378 (Dec 2022) is from memory [M]. OpenSpiel includes an R-NaD implementation [M].

**Search + learning**
- DeepStack: Moravčík et al., *Science* 2017 [M]. Libratus: Brown & Sandholm, *Science* 2018 (HUNL, beat top pros) [M]. Pluribus: Brown & Sandholm, *Science* 2019 (6-player NLHE, using MCCFR blueprint plus depth-limited search) [M].
- ReBeL: Brown, Bakhtin, Lerer, Gong, NeurIPS 2020 (arXiv 2007.13544). It does RL plus search over public belief states and is provably convergent to NE in 2p0s games [M].
- **Student of Games**: Schmid et al., *Science Advances* 9(46), eadg3256, 15 Nov 2023 (arXiv 2112.03178). It combines guided search (growing-tree CFR), self-play learning and game-theoretic reasoning, and is sound as compute grows. It is strong at chess and Go, beats the strongest openly available HUNL agent (Slumbot), and beats the SOTA Scotland Yard agent. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10651118/); [arXiv](https://arxiv.org/pdf/2112.03178) [V]

**Other**
- Sokota et al., "Abstracting Imperfect Information Away from Two-Player Zero-Sum Games", ICML 2023 [M].

**Tooling**
- OpenSpiel: Lanctot et al. 2019, arXiv 1908.09453. — [link](https://www.arxiv-vanity.com/papers/1908.09453/) [V for ID]
- Python module names in `open_spiel/python/algorithms/`, from memory [M]: `cfr.py` (CFRSolver, CFRPlusSolver), `discounted_cfr.py`, `outcome_sampling_mccfr.py`, `external_sampling_mccfr.py`, `deep_cfr.py` (and TF2/JAX variants), `nfsp.py`, `psro_v2/`, `exploitability.py` (`exploitability`, `nash_conv`), `best_response.py`, `sequence_form_lp.py`, `mmd_dilated.py`, and `rnad/` (JAX). Verify against the current repo.

### Inferences
- For a class project, the cleanest contrasts are (i) average-iterate CFR+/DCFR vs. (ii) last-iterate MMD / regularized PG / R-NaD-style vs. (iii) naive self-play PG. All three can be run on Kuhn, Leduc and discretized von Neumann with exact exploitability curves.

### Gaps
- I did not re-verify the venue and year of each [M] item (NFSP's venue especially).
- I did not confirm the exact OpenSpiel file names.

## Last-iterate vs. average-iterate convergence; why naive self-play cycles; 2022–2026 results

### Takeaway
No-regret dynamics (MWU, FTRL, gradient descent-ascent, CFR) guarantee that the time-*average* converges to NE in two-player zero-sum games. The actual iterates cycle (Poincaré recurrence) or even diverge. Two fixes give last-iterate convergence: **optimism/extragradient** and **regularization** (entropy or a magnet/proximal term, annealed or with a moving reference). Recent results extend this to tabular CFR+ (RTCFR+, NeurIPS 2025) and to *policy gradient in imperfect-information EFGs* (Kalogiannis & Farina, NeurIPS 2025).

### Cited Findings
- Classical cycling and divergence [M]: Mertikopoulos, Papadimitriou, Piliouras, "Cycles in adversarial regularized learning", SODA 2018. Bailey & Piliouras, "Multiplicative weights update in zero-sum games", EC 2018 (MWU iterates move away from the interior equilibrium). Optimistic GDA for last-iterate: Daskalakis, Ilyas, Syrgkanis, Zeng, ICLR 2018.
- Independent PG in zero-sum stochastic games: Daskalakis, Foster, Golowich, NeurIPS 2020. Two-timescale independent projected GDA gives an average-type (not last-iterate) guarantee. — summarized via [search results citing it]; original [M]
- Entropy-regularized symmetric multiplicative updates in zero-sum Markov games converge fast in the last iterate to QRE. Annealing gives a sublinear last-iterate rate to NE. — [Cen et al., arXiv 2210.01050](https://arxiv.org/pdf/2210.01050) [V for content; venue ICLR 2023 from memory, M]
- Fast policy extragradient with entropy regularization gives linear last-iterate rates (Cen, Wei, Chi, NeurIPS 2021 [M]). — [arXiv 2105.15186](https://arxiv.org/pdf/2105.15186)
- Regularized GDA with decaying regularization gives a finite-time last-iterate guarantee to NE in 2p0s Markov games. — [Zeng, Doan, Romberg, arXiv 2205.13746](https://arxiv.org/pdf/2205.13746) [V content; venue NeurIPS 2022 per memory, M]
- Entropy-regularized independent NPG converges linearly (with an exact policy-evaluation oracle). — [Sun, Liu, Kumar, Shahrampour, arXiv 2405.02769](https://arxiv.org/pdf/2405.02769v1.pdf) (2024) [V title/ID only]
- Last-iterate in EFGs: Lee, Kroer, Luo, "Last-iterate Convergence in Extensive-Form Games", NeurIPS 2021 [M]. They showed optimistic methods (e.g., OMWU on the dilated treeplex) converge in the last iterate, and predictive RM+ with CFR was empirically fast. — referenced in [search summary](https://arxiv.org/abs/2308.11256v2)
- MMD (ICLR 2023): linear last-iterate convergence to QRE in EFGs. This is the reg-to-QRE route. — [arXiv 2206.05825](https://arxiv.org/abs/2206.05825) [V]
- **Meng et al., "Efficient Last-Iterate Convergence in Solving Extensive-Form Games", NeurIPS 2025** (arXiv 2308.11256, first posted 2023). CFR+ (regret-matching based, parameter-free) achieves last-iterate convergence on *perturbed regularized* EFGs. Their RTCFR+ (Reward Transformation CFR+) is empirically faster than prior last-iterate methods. Earlier last-iterate results only covered OMD-based CFR variants, which are slower in practice. — [NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/918c67cd7910578f1637beb56717f455-Abstract-Conference.html); [arXiv](https://arxiv.org/abs/2308.11256v2) [V]
- **Kalogiannis & Farina, "Policy Gradient Methods Converge Globally in Imperfect-Information Extensive-Form Games", NeurIPS 2025.** Regularized *alternating* policy gradient converges in the last iterate to an ε-NE in perfect-recall 2p0s EFGs, using polynomially many iterations and samples. This holds with (i) direct parametrization, (ii) softmax, and (iii) softmax NPG. Key idea: utilities are concave in sequence form, which implies gradient dominance in behavioral strategies, and the regularized utility satisfies proximal-PL. The authors frame it as "preliminary yet principled". — [PDF](https://www.mit.edu/~gfarina/2025/neurips25_policy_gradient/neurips25_policy_gradient.pdf) [V, text extracted]
- Kalogiannis & Farina also note that CFR's *average*-iterate convergence makes it hard to extract a single policy network. This is a practical reason to want last-iterate methods with function approximation. — [same PDF](https://www.mit.edu/~gfarina/2025/neurips25_policy_gradient/neurips25_policy_gradient.pdf)
- R-NaD (Perolat et al. ICML 2021 and Science 2022) is a last-iterate method at scale. It iterates a regularized game with a periodically updated reference policy. — [DeepNash arXiv](https://www.arxiv.org/abs/2206.15378) [V for "converges rather than cycles"]

### Inferences
- The mechanism to show in a project: with no regularization, softmax self-play PG on Kuhn or matching pennies orbits, so last-iterate exploitability oscillates while average-iterate exploitability decays. Adding entropy/magnet regularization (MMD) gives a linear last-iterate decay to a QRE, whose exploitability floor scales with the temperature. Annealing or moving the magnet drives the floor to 0. Optimism (OMWU, PCFR+) is a second, orthogonal fix.
- Open theory-practice gap: guarantees are mostly for tabular or exact-gradient settings. Sample-based deep versions (PPO-style) work empirically (Rudolph et al.), but rates and robustness to function approximation are open.

### Gaps
- I found no definitive 2024–2026 result on last-iterate convergence of *sample-based deep* PG in EFGs with function approximation. This appears open.
- Venues for Cen et al. and Zeng et al. are from memory.

## Open problems and recent 2024–2026 papers (LLMs, scale, exploitation vs. equilibrium)

### Takeaway
Three lines are active in 2025–2026. (1) LLMs as poker/game players: they are typically far from equilibrium and fail mainly by not randomizing. RL/self-play on zero-sum games is being used as a reasoning-training signal (SPIRAL). (2) Re-examining which deep methods actually minimize exploitability: generic PG wins on exactly evaluated benchmarks. (3) Opponent exploitation beyond NE: AlphaExploitem, StratFormer, safe exploitation.

### Cited Findings
- **SPIRAL** (Liu, …, Jaques; arXiv 2506.24119, June 2025; ICLR 2026 poster). An LLM plays multi-turn zero-sum games (TicTacToe, Kuhn Poker, Simple Negotiation) against continually updated copies of itself. Role-conditioned advantage estimation stabilizes training. Kuhn-only training of Qwen3-4B-Base gave about +8.6% math / +8.4% general reasoning (versions report 8.6–8.7%), beating SFT on 25k expert trajectories. Fixed-opponent training fails while self-play keeps improving. — [arXiv](https://arxiv.org/html/2506.24119v3); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10011289) [V via abstract/summaries]
- **"Strength Is Not Soundness: Measuring the Exploitability of LLM Policies in Imperfect-Information Games"** (Regazzoni, Caillaud, Leitão; NeurIPS 2026 workshop poster). They query 8 commercial LLMs at every Kuhn infoset (400 draws per infoset), build the full behavioral strategy, and compute an exact best response. Exploitability is 0.111–0.389 chips/hand against a Nash-calibrated noise floor of 0.009. The main failure is not randomizing: 4 of 8 models are deterministic at T = 0.7. Soundness is uncorrelated with strength (τ_b = 0.00). — [NeurIPS 2026](https://neurips.cc/virtual/2026/178174) [V]
- **"How Far Are LLMs from Professional Poker Players? Revisiting Game-Theoretic Reasoning with Agentic Tool Use"** (arXiv 2602.00528, reportedly ICLR 2026). LLMs underperform NFSP/CFR+ baselines. Behavior cloning plus step-level RL helps reasoning style but is insufficient. It proposes tool use (ToolPoker: an LLM calls solvers). — [arXiv](https://arxiv.org/html/2602.00528v1) [V abstract-level; ICLR acceptance per search summary, not confirmed]
- **SpinGPT** (Maugin & Cazenave, arXiv 2509.22387, Sept 2025). An LLM for 3-player Spin & Go, trained with SFT on expert decisions and then RL on solver hands. Its motivation is that CFR-style NE play is less meaningful with three or more players. — [arXiv](https://arxiv.org/pdf/2509.22387v2) [V abstract-level]
- **PokerSkill** (arXiv 2605.30094, May 2026). Prompt-only HUNL play, claimed competitive with past solver champions, but evaluated with GTOWizard rather than an independent benchmark. Treat with caution. — [arXiv](https://arxiv.org/html/2605.30094v1)
- **AlphaExploitem** (arXiv 2605.09150, 2026). "Going beyond the Nash equilibrium in poker by learning to exploit suboptimal play". It uses the Kuhn −1/18 value and the NashConv convention. — [arXiv](https://arxiv.org/pdf/2605.09150) [V title]
- **StratFormer** (arXiv 2604.25796, 2026). Adaptive opponent modeling and exploitation in IIGs. It uses OpenSpiel CFR on Leduc as the equilibrium reference. — [arXiv](https://arxiv.org/pdf/2604.25796) [V title + Leduc detail]
- Safe exploitation for ε-equilibrium strategies. — [arXiv 2307.12338](https://arxiv.org/pdf/2307.12338) [V title only]
- Open problems listed in the PSRO survey: n-player scaling, parallelism, equilibrium refinements. — [IJCAI 2024](https://ijcai.org/proceedings/2024/0880.pdf)
- Open problem: few exact-exploitability tools exist for large games. — [Rudolph et al.](https://arxiv.org/html/2502.08938v2)
- Open problem: a provable sample-efficient deep last-iterate method; Kalogiannis & Farina call their result "preliminary". — [PDF](https://www.mit.edu/~gfarina/2025/neurips25_policy_gradient/neurips25_policy_gradient.pdf)

### Inferences
- LLM-plus-game work is mostly evaluated by win rate against fixed baselines. Exact exploitability (the "Strength Is Not Soundness" approach) is underused and is a cheap, rigorous addition to any LLM-game project.
- The tension between exploitation and equilibrium is still open. Key questions are safe exploitation guarantees, opponent modeling with bounded loss vs. NE, and n-player settings where NE gives no guarantee (SpinGPT's motivation).

### Gaps
- I did not verify ToolPoker's authors and results beyond a secondary summary, or the "ISO strategic reward model" paper.
- I did not survey 2024–2026 large-scale equilibrium systems (e.g., any successor to DeepNash) in this session.

## Feasible 2-person, ~3-week project ideas (laptop / small GPU, exact baselines)

### Takeaway
The best projects pair a learning dynamic (self-play PG, MMD, NFSP, PSRO, CFR variants) with a game that has an exact or closed-form answer (von Neumann poker, Kuhn, Leduc). They report exact exploitability over training and separate last-iterate from average-iterate curves.

### Cited Findings (tools/grounding)
- MMD reference code: github.com/ssokota/mmd. — [MMD repo via search](https://github.com/ssokota/mmd)
- Exact-exploitability benchmark code for PG vs. CFR/FP/DO on Dark Hex / Phantom TTT: github.com/nathanlct/IIG-RL-Benchmark and github.com/gabrfarina/exp-a-spiel. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v2)
- OpenSpiel tabular CFR plus exploitability handle Kuhn and Leduc (Leduc reaches 1e-6 exploitability with 10^6 CFR iterations). — [StratFormer](https://arxiv.org/pdf/2604.25796)
- Closed-form von Neumann thresholds: [Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf)

### Project ideas (my synthesis)
1. **Self-play PG vs. regularized PG on von Neumann poker (headline pick).** Parametrize P1 as π(bet | x) and P2 as π(call | y) with small MLPs or a binned softmax. Run (a) naive simultaneous REINFORCE/PPO self-play, (b) alternating PG, (c) MMD / entropy plus magnet with an annealed temperature, (d) optimistic GDA. Metrics: analytic exploitability (best-response thresholds are computable in closed form against any policy, or numerically on a fine grid), distance of learned thresholds to (1/9, 7/9, 5/9), and value vs. 1/9. Extensions: sweep bet size B and recover V(B) = B/((B+1)(B+4)) and the optimum at B = 2; let P1 choose B (toward Newman poker). Ask which P2 optimum the regularization selects among P2's non-unique optima. Ties directly to Kalogiannis & Farina (NeurIPS 2025) and MMD (ICLR 2023).
2. **Last-iterate vs. average-iterate study on Kuhn and Leduc.** Compare CFR, CFR+, DCFR, PCFR+, RTCFR+ (if implementable), MMD and softmax-PG self-play in OpenSpiel. Plot NashConv of the last and average iterates. Show cycling (for example, P1's α oscillating in Kuhn) and the QRE floor as a function of temperature. Low risk, every number is exact.
3. **Deep methods under exact evaluation (mini-replication of Rudolph et al., ICLR 2026).** NFSP vs. PSRO vs. Deep CFR/ESCHER vs. PPO vs. MMD on Leduc (exact) and possibly Phantom TTT via exp-a-spiel. Probe hyperparameter sensitivity and the "catastrophic failure / maximal exploitability" mode they mention.
4. **Exploitability audit of LLM poker policies.** Following "Strength Is Not Soundness", use a small open LLM (e.g., Qwen-0.5B to 4B) and extract its Kuhn strategy at every infoset. Then fine-tune with self-play RL (SPIRAL-style) or with an exploitability-aware reward (e.g., regularized or MMD-style objectives) and measure exact exploitability before and after. Test whether "reasoning gains" correlate with soundness. Needs a GPU; scope carefully.
5. **Safe exploitation vs. equilibrium on Kuhn/Leduc.** Opponent models against a population of fixed suboptimal policies. Trace the curve of exploitation gain vs. own exploitability, compare with restricted Nash response / safe exploitation, and use the exact BR as ground truth.
6. **PSRO meta-solver ablation on Leduc.** Nash vs. uniform vs. α-Rank vs. regularized (MMD/QRE) meta-solvers. Measure exploitability per BR computation, which is exact in tabular Leduc.

### Inferences
- Idea 1 is the most novel and verifiable. Continuous-type poker with closed-form NE is underused as an RL benchmark, and recent theory (2025) is about exactly this question: PG last-iterate convergence in IIGs.
- Idea 2 is the safest fallback and can be the first-week baseline for ideas 1 and 3.

### Gaps
- I did not check whether OpenSpiel ships a von Neumann/continuous poker environment (probably not). A custom environment is about 100 lines.
- I did not confirm RTCFR+ code availability.
