# Exact equilibria make multi-agent RL testable

Across all four subfields, the main pattern since 2019 is the same: multi-agent RL has turned out to be **learning-dynamics problems in disguise**, and the most credible recent results come from settings where the right answer is known exactly. In imperfect-information games, the 2025–26 headline is that well-tuned generic policy gradient (PPO, magnetic mirror descent) matches or beats CFR-, fictitious-play- and double-oracle-based deep methods when exploitability is computed exactly. Theory now explains why: regularized policy gradient converges in the last iterate, while naive self-play cycles. LLM work has adopted the same machinery. Alignment is being recast as finding a Nash equilibrium of a preference game, self-play on Kuhn poker improves LLM reasoning, and LLMs given exact best responses turn out to be badly exploitable because they don't randomize. Economic MARL has its own argument running: do Q-learning pricing agents "collude" through real reward-punishment strategies, or because of artifacts in how they explore? Cooperative MARL has shifted from new algorithms to questioning its benchmarks. For Maria and Rafael, this points to one clear opportunity. Pick a game with a closed-form or exactly computable equilibrium, run algorithms from the course (Q-learning, SARSA, policy gradient) next to their game-theoretic upgrades, and measure distance to equilibrium exactly. The **top recommendation** is a last-iterate vs. average-iterate study of self-play policy gradient on von Neumann poker (closed-form equilibrium) and Kuhn/Leduc. It runs on a laptop CPU, every number can be checked, and it sits directly on top of NeurIPS 2025 theory by MIT's Gabriele Farina. A Calvano-style algorithmic-collusion study with Q-learning is a close, lower-risk second.

**How to read citations.** The research notes tagged some references as recalled from background knowledge rather than checked against a source during the research session. These carry **[unverified]** in this report, whether the original tag was [M], †, or [unverified]. Venue, year and sometimes details may be wrong, so check them before citing in a writeup. Untagged citations were checked against a primary or near-primary source.

## Regularized policy gradient beat CFR-based deep methods on exact benchmarks

**Background.** Two-player zero-sum imperfect-information games (poker, Stratego, Dark Hex) are where game-theoretic MARL is most mature. The core quantity is **exploitability**, or NashConv: how much each player could gain by switching to a best response, NashConv(σ) = Σ_i [max u_i(σ'_i, σ_{−i}) − u_i(σ)]. In small games it can be computed exactly with a tree walk ([AlphaExploitem, arXiv 2605.09150](https://arxiv.org/pdf/2605.09150)).

**The pre-2023 frontier.** Three families defined it. The first is tabular regret minimization: CFR, CFR+ and Discounted CFR ([Brown & Sandholm, arXiv 1809.04040](https://arxiv.org/abs/1809.04040) [unverified venue]). The second is search combined with learned values: ReBeL ([arXiv 2007.13544](https://arxiv.org/abs/2007.13544) [unverified]) and Student of Games, which handles chess, Go, heads-up no-limit poker and Scotland Yard in one algorithm ([Schmid et al., Science Advances 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10651118/)). The third is deep approximations of CFR and fictitious play: Deep CFR ([arXiv 1811.00164](https://arxiv.org/abs/1811.00164) [unverified]), NFSP ([arXiv 1603.01121](https://arxiv.org/abs/1603.01121) [unverified venue]) and PSRO ([arXiv 1711.00832](https://arxiv.org/pdf/1711.00832)). PSRO has since been surveyed, and the survey lists n-player scaling and equilibrium refinement as open problems ([Bighashdel et al., IJCAI 2024](https://ijcai.org/proceedings/2024/0880.pdf)).

**A fourth line: regularized dynamics.** This line has turned out to matter most for students. The motivating fact is classical. No-regret dynamics, including CFR, gradient descent-ascent and multiplicative weights, guarantee only that the *time-average* strategy converges to Nash. The actual iterates cycle or diverge ([Mertikopoulos et al. SODA 2018; Bailey & Piliouras EC 2018](https://arxiv.org/abs/2308.11256v2) [unverified]).

There are two known fixes. The first is optimism or extragradient. The second is regularization: an entropy or "magnet" term that pulls the policy toward a reference. DeepMind's DeepNash used the regularization route (R-NaD) to train Stratego agents with model-free self-play and no search. It reached an **84% win rate against humans and placed in the all-time top 3 on Gravon** ([Perolat et al., arXiv 2206.15378](https://www.arxiv.org/abs/2206.15378); [DeepMind blog](https://deepmind.google/discover/blog/mastering-stratego-the-classic-game-of-imperfect-information/)). Magnetic mirror descent (MMD) gave the **first linear last-iterate convergence proof to quantal response equilibria** in extensive-form games. It is competitive with CFR as a tabular solver and with PPO in single-agent RL ([Sokota et al., ICLR 2023](https://arxiv.org/abs/2206.05825)).

**The 2025–26 empirical result.** Rudolph, Farina, Sokota and coauthors ran **over 7,000 runs with exact exploitability** on 3×3 Dark Hex, Phantom Tic-Tac-Toe and variants. They found that "FP-, DO-, and CFR-based approaches fail to outperform generic policy gradient methods" ([ICLR 2026, arXiv 2502.08938](https://arxiv.org/abs/2502.08938)).

**The 2025 theory.** Two papers supplied it. Kalogiannis & Farina proved that **regularized alternating policy gradient converges in the last iterate to an ε-Nash equilibrium** in perfect-recall two-player zero-sum games, with polynomially many iterations and samples. The proof covers direct, softmax and natural-gradient parametrizations. The authors call the result "preliminary yet principled," and they note that CFR's average-iterate convergence makes it awkward to extract a single policy network ([NeurIPS 2025 PDF](https://www.mit.edu/~gfarina/2025/neurips25_policy_gradient/neurips25_policy_gradient.pdf)). Meng et al. extended last-iterate convergence to regret-matching-based CFR+ on perturbed games with a method called RTCFR+ ([NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/918c67cd7910578f1637beb56717f455-Abstract-Conference.html)). The open gap the notes identify is a **provable sample-based deep last-iterate method**. Practice already works (PPO/MMD), but rates under function approximation are unknown.

**Why this matters for the course.** The algorithm students already know, softmax policy gradient, is exactly the object of current theory. It is also easy to break in a visible way. Unregularized self-play policy gradient on Kuhn poker or matching pennies should orbit, so last-iterate exploitability oscillates while average-iterate exploitability decays. Adding an entropy or magnet term should give fast convergence to a temperature-dependent floor. These are the notes' inferences from the theory above; a project would confirm them empirically.

**Testbeds with exact answers.** These are unusually good.

*Von Neumann poker.* Each player draws a hand X, Y ~ U[0,1]. P1 bets B or checks; P2 calls or folds. The full equilibrium is in closed form. The value to P1 is **V(B) = B/((B+1)(B+4))**. P1 checks iff a < X < b and P2 calls iff Y > c, with explicit a, b, c. With a pot-sized bet B = 2, this gives P1 betting when X < 1/9 or X > 7/9, P2 calling when Y > 5/9, and value 1/9. B = 2 is also the value-maximizing bet size ([Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf); venue *Game Theory and Applications* 2003 [unverified]). P1's optimum is unique. P2 has many optimal strategies, and only one of them is admissible (the threshold strategy). That makes the game a natural test of which equilibrium a learning rule selects.

*Kuhn poker.* It has a one-parameter equilibrium family and a value of **−1/18 for P1** ([arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)). The game has 12 information sets [unverified].

*Leduc.* OpenSpiel's tabular CFR drives it **below 1e-6 exploitability in 10^6 iterations** ([StratFormer, arXiv 2604.25796](https://arxiv.org/pdf/2604.25796)). It has 936 information sets and a P1 value near −0.0856 [both unverified; recompute].

**A practical pitfall.** Some tutorials report "exploitability" as distance from the game value. That is not a best-response computation ([r-heller tutorial](https://r-heller.github.io/strategy-in-r/sec-cfr.html)). OpenSpiel's `exploitability()` and `nash_conv()` also differ by a factor of the number of players [unverified convention]. State which convention you use.

## LLM self-play inherited every classic MARL pathology

**Self-play as a training signal.** LLM work has run into the same problems MARL already knew: opponent selection, cycling and credit assignment. SPIRAL trains an LLM by online multi-turn self-play on Tic-Tac-Toe, Kuhn poker and a simple negotiation game. It adds **role-conditioned advantage estimation**, a separate baseline per player role. Training Qwen3-4B-Base on **Kuhn poker alone raised math reasoning by about 8.6% and general reasoning by about 8.4%**, beating supervised fine-tuning on 25k expert trajectories. **Fixed or random opponents failed** because they get exploited ([SPIRAL, ICLR 2026](https://iclr.cc/virtual/2026/poster/10011289); [HF page](https://huggingface.co/papers/2506.24119)). A third-party summary puts SPIRAL's compute at 8 H100s for 25 hours per experiment, which was not confirmed against the paper ([Moonlight review](https://www.themoonlight.io/review/spiral-self-play-on-zero-sum-games-incentivizes-reasoning-via-multi-agent-multi-turn-reinforcement-learning)).

Related lines include adversarial-taboo self-play ([SPAG, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/e4be7e9867ef163563f4a5e90cec478f-Paper-Conference.pdf)) and proposer/solver methods. In Absolute Zero one model invents verifiable coding tasks and solves them ([NeurIPS 2025](https://arxiv.org/abs/2505.03335)). In R-Zero a Challenger rewarded by Solver uncertainty co-evolves with the Solver ([ICLR 2026](https://arxiv.org/html/2508.05004v4)). These are asymmetric self-play and automatic curricula under a new name. The cautionary results are also familiar. Language Self-Play without a self-reward term **degenerates into reward hacking** ([arXiv 2509.07414](https://arxiv.org/html/2509.07414v3)). Self-play in competitive Deal-or-No-Deal overfits ([Liao et al., arXiv 2406.18872](https://arxiv.org/abs/2406.18872v2)).

**Exact evaluation exposes what win rates hide.** A NeurIPS 2026 workshop paper queried 8 commercial LLMs at every Kuhn information set and computed exact best responses. Exploitability was **0.111–0.389 chips per hand against a Nash-calibrated noise floor of 0.009**. The main failure was not randomizing: 4 of 8 models were deterministic at temperature 0.7. Exploitability was **uncorrelated with playing strength** ([Strength Is Not Soundness](https://neurips.cc/virtual/2026/178174)).

This partly closes the gap one note flagged as open, "no exploitability analysis of LLM policies." What still seems open is exploitability of *RL-trained* self-play LLMs. SPIRAL reports win rates and transfer, not NashConv, as far as the notes' searches showed, but the notes mark this gap as unconfirmed. LLMs also trail NFSP and CFR+ baselines in poker, and one paper proposes having them call solvers as tools ([arXiv 2602.00528](https://arxiv.org/html/2602.00528v1); ICLR acceptance unconfirmed). On broader benchmarks, LLMs fail at deterministic complete-information games but compete in probabilistic ones ([GTBench, NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/hash/3191170938b6102e5c203b036b7c16dd-Abstract-Conference.html)). In repeated games they coordinate poorly, for example in Battle of the Sexes ([Akata et al., Nature Human Behaviour 2025](https://doi.org/10.1038/s41562-025-02172-y)).

**Debate: two programs with opposite results.** As a *reasoning* tool, prompted multi-agent debate does not reliably beat self-consistency ([Smit et al., ICML 2024](https://proceedings.mlr.press/v235/smit24a.html)). Majority voting explains most of its gains, and an agent's belief in the correct answer is provably a **martingale** under debate ([Choi et al., NeurIPS 2025](https://arxiv.org/pdf/2508.17536)). As *scalable oversight*, the signal is positive. With an information-limited judge, debate yields **88% accuracy for non-expert humans and 76% for LLM judges, against 60% and 48% baselines**, and making debaters more persuasive *raises* judge accuracy ([Khan et al., ICML 2024](https://proceedings.mlr.press/v235/khan24a.html)). Self-play training of debaters adds **4 points of judge accuracy** ([Arnesen et al., arXiv 2409.16636](https://arxiv.org/pdf/2409.16636)). Weak-judge results across task types are more mixed ([Kenton et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/899511e37a8e01e1bd6f6f1d377cc250-Abstract.html)).

**Game-theoretic alignment.** This is the most direct import of learning-in-games theory. Nash Learning from Human Feedback replaces the Bradley–Terry reward model with a pairwise preference model and solves for the KL-regularized Nash equilibrium by mirror descent ([Munos et al., arXiv 2312.00886](https://arxiv.org/abs/2312.00886) [ICML 2024 venue unverified]). SPO exploits the game's symmetry so a single agent plays itself ([Swamy et al., ICML 2024](https://www.emergentmind.com/papers/2401.04056)). SPPO applies multiplicative-weights updates. With a 0.4B preference model and 60k prompts it brought Mistral-7B to a **28.53% length-controlled win rate against GPT-4-Turbo** on AlpacaEval 2.0 ([Wu et al., ICLR 2025](https://arxiv.org/html/2405.00675v5)).

These are MWU and mirror-descent algorithms, so they inherit last-iterate vs. average-iterate questions under intransitive preferences. Those questions can be studied on toy preference matrices with no LLM at all.

**Multi-agent GRPO for LLM teams.** MARFT ([arXiv 2504.16129](https://arxiv.org/html/2504.16129v4)), MAGRPO ([arXiv 2508.04652](https://arxiv.org/html/2508.04652v4)), M-GRPO ([arXiv 2511.13288](https://arxiv.org/pdf/2511.13288)) and Dr. MAS ([arXiv 2602.08847](https://arxiv.org/pdf/2602.08847v1)) all keep rediscovering lazy agents and baseline instability. Dr. MAS fixes it with *global* advantage normalization, while SPIRAL uses *per-role* baselines. No controlled comparison of the two exists in the notes. MAPoRL (Park et al. 2025) is cited without a verified URL [unverified].

## Q-learning pricing agents collude, but whether it is "real" is contested

**The founding result.** In Calvano et al. (AER 2020), independent tabular Q-learners in a repeated logit-demand Bertrand game **consistently learn supracompetitive prices sustained by finite punishment phases** after deviations. The authors stress that collusion "is not simply a synonym of high prices but crucially involves a reward-punishment scheme" ([Yale copy](https://tobin.yale.edu/sites/default/files/2022-11/AIPricingCollusion.pdf); [authors' blog](https://blogs.law.ox.ac.uk/node/43918)). Measured as a share of the gap between Nash and monopoly profit, the profit gain was **85%, 64% and 56% for 2, 3 and 4 firms** ([Denicolò FTC slides](https://www.ftc.gov/system/files/documents/public_events/1494697/2_vincenzo_denicolo.pdf)). One discrepancy needs checking before anyone quotes a number: an AER appendix table reports an average gain under 20% ([AER appendix](https://aeaweb.org/doi/10.1257/aer.20190623.appx)), probably for a robustness variant.

The replication parameters are [unverified]: logit demand with μ = 0.25, cost c = 1, discount δ = 0.95, 15 prices, one-period memory (225 states), α = 0.15, ε-decay β = 4×10⁻⁶, Nash price ≈ 1.47 and monopoly price ≈ 1.92. Convergence takes about a million periods, which is minutes of numpy.

**The result depends on design choices.** Under *sequential* pricing, Q-learners converge to supracompetitive Edgeworth-style cycles ([Klein, RAND 2021](https://econpapers.repec.org/RePEc:bla:randje:v:52:y:2021:i:3:p:538-558)). Asker, Fershtman & Pakes find that *asynchronous* updates (only the action taken is updated) can give near-monopoly prices, while *synchronous* counterfactual updates give near-competitive prices. Most of the literature uses asynchronous updating ([JEMS 2024](https://econpapers.repec.org/RePEc:bla:jemstr:v:33:y:2024:i:2:p:276-304); [code](https://www.openicpsr.org/openicpsr/project/159401/view)). Even stateless bandit learners that ignore competitors drift supracompetitive when their experiments become correlated ([Hansen, Misra & Pai, Marketing Science 2021](https://par.nsf.gov/servlets/purl/10257314)). Myopic learners can "spontaneously couple" without threats ([Banchio & Mantegazza, arXiv 2202.05946](https://arxiv.org/abs/2202.05946)).

**The critics' case.** Den Boer, Meylahn & Schinkel argue that collusion emerges only **on timescales irrelevant to a firm's objective**. They propose minimum standards for claims of algorithmic collusion ([Management Science](https://pubsonline.informs.org/doi/10.1287/mnsc.2024.08557)). Both sides argue in terms that map onto 6.7920 topics: exploration schedules, off-policy counterfactual updates and nonstationarity.

**LLM pricing agents.** Fish, Gonczarowski & Shorrer showed that GPT-4 pricing agents collude autonomously and are sensitive to innocuous prompt wording ([arXiv 2404.00806](https://arxiv.org/pdf/2404.00806); venue unconfirmed). A 2026 wave followed, including a finding that chain-of-thought monitoring cannot detect collusion ([arXiv 2609.18346](https://arxiv.org/pdf/2609.18346)) and an ICML 2026 study of tacit collusion under antitrust rules ([ICML](https://icml.cc/virtual/2026/67865)).

**Regulation.** Regulators act on information-sharing cases, not "autonomous" learning. DOJ's proposed RealPage settlement (Nov 2025) restricts how nonpublic data can be used ([Baker McKenzie](https://insightplus.bakermckenzie.com/bm/antitrust-competition_1/united-states-department-of-justice-reaches-proposed-settlement-with-realpage-pertaining-to-algorithmic-pricing-tools)). This leaves a legal gap that detection tests could inform.

**Auctions.** Q-learning bidders **shade bids collusively in repeated first-price auctions but not in second-price auctions**. Revealing the minimum winning bid after each round restores competition ([Banchio & Skrzypacz, EC 2022](https://arxiv.org/pdf/2202.05947)). The notes believe the study used fixed values [unverified]. Whether the result survives values re-drawn every round, which is the Bayesian setting with the clean benchmark b(v) = (n−1)v/n for U[0,1] values, is flagged as open. Mean-based no-regret learners converge to Nash in first-price auctions only under certain conditions ([Deng et al., arXiv 2110.03906](https://arxiv.org/abs/2110.03906v3)). Neural self-play (NPGA) recovers analytical Bayes-Nash bid functions for up to 6 bidders ([Bichler et al., Nature MI 2021](https://pub.dss.in.tum.de/bichler-research/2021_Nature_Bichler_Equilibrium_Learning.pdf)). On the design side, RegretNet learns near-optimal auctions as a constrained learning problem ([Dütting et al., arXiv 1706.03459](https://arxiv.org/pdf/1706.03459v2)). The AI Economist co-trains worker agents and a tax-setting planner ([Science Advances 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9067926)).

**Mean-field games** handle large populations by having each agent interact with the population average ([Yang et al., ICML 2018](https://proceedings.mlr.press/v80/yang18d.html); [Laurière et al. survey](https://arxiv.org/html/2205.12944v4)). MFGLib supplies fictitious-play and mirror-descent solvers with exploitability measures on a laptop ([arXiv 2304.08630](https://arxiv.org/pdf/2304.08630)). One candidate gap, explicitly unconfirmed: nobody seems to have tested systematically whether mean-field Q-learners collude as the number of firms N grows. The 85% → 56% decline from n = 2 to 4 suggests the effect should vanish.

## Cooperative MARL moved from new algorithms to auditing benchmarks

**Algorithms.** Cooperative MARL went from value factorization (VDN, QMIX) and centralized critics (MADDPG, COMA) [all unverified] to a sobering conclusion. Tuned PPO, either independent (IPPO) or with a centralized value function (MAPPO), matches the specialized methods (Yu et al., NeurIPS 2022 D&B [unverified]).

**Benchmarks.** The field then turned on its benchmarks. SMACv2 showed that **an open-loop policy conditioned only on the timestep wins many original SMAC scenarios** ([Ellis et al., NeurIPS 2023](https://arxiv.org/abs/2212.07489v2)). A 2025 position paper argues that current successes rest on simple conventions rather than memory-based reasoning about partners ([Tessera et al., arXiv 2507.18333](https://arxiv.org/abs/2507.18333)).

**Zero-shot coordination.** Self-play agents learn arbitrary conventions that break with new partners. Other-Play [unverified] and Off-Belief Learning, which reaches **a Hanabi self-play score of 20.92 without conventions** ([Hu et al., ICML 2021](https://arxiv.org/abs/2103.04000)), address this. The 2025 finding is that **environment diversity beats partner diversity** for cross-play, including when paired with real humans in Overcooked ([Jha et al., ICML 2025 oral](https://proceedings.mlr.press/v267/jha25b.html)). ROTATE generates adversarial teammates using a per-state regret objective ([arXiv 2505.23686](https://arxiv.org/abs/2505.23686); venue year needs checking).

**Mixed-motive games.** Opponent shaping went from LOLA's higher-order gradients [unverified] to cheap Advantage Alignment, which shows that LOLA and LOQA implicitly align advantages ([ICLR 2025 oral](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5185aa776fd64ae3b4c6dae1af1066b1-Abstract-Conference.html)). It then reached LLM agents that steer opponents in the iterated prisoner's dilemma and Stag Hunt ([ShapeLLM, ICLR 2026](https://iclr.cc/virtual/2026/poster/10006565)). LLM societies remain fragile. In GovSim's common-pool games, **the best survival rate was below 54%**, and one greedy newcomer can collapse cooperation ([Piatti et al., NeurIPS 2024](https://arxiv.org/abs/2404.16698)). The Cooperative AI Foundation's 2025 report sorts multi-agent risk into miscoordination, conflict and collusion ([Hammond et al., arXiv 2502.14143](https://arxiv.org/abs/2502.14143)).

**Practical implications.** JaxMARL runs **a PPO training run in about 1 minute on Overcooked and 1.5 minutes on MPE**, with 10^4-scale speedups from vectorizing ([arXiv 2311.10090](https://arxiv.org/html/2311.10090v6)). A three-week cooperative project is computationally easy. The catch for this team is that cooperative benchmarks have **no ground-truth optimum**, so results compare only against published returns. That conflicts with the "exact/verifiable baseline" preference.

**Tooling.** OpenSpiel 2.0.2 (Aug 2026, actively maintained) is the default for game-theoretic work. CFR, MCCFR, NFSP, PSRO, Deep CFR, exact best response and the sequence-form LP are rated "Thorough" (tested against known values). MMD and PPO are only "Light" ([algorithms.md](https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/algorithms.md)). It needs Python ≥3.11 ([PyPI](https://pypi.org/pypi/open_spiel/json)). R-NaD **no longer appears on OpenSpiel master** ([tree API](https://api.github.com/repos/google-deepmind/open_spiel/git/trees/master?recursive=1)), so plan to reimplement it or pin an older version. RLCard, EPyMARL, MARLlib and the original MAPPO repo have had no commits since 2024. For LLM work, TextArena, UnstableBaselines (single-GPU, LoRA) and TRL are active ([TextArena](https://github.com/TextArena/TextArena); [UB docs](https://ub.readthedocs.io/en/latest/introduction/overview.html)). Whether TRL has a built-in multi-agent self-play trainer is [unverified]; assume you will script the self-play loop yourselves.

## Five projects, ranked by verifiability times feasibility

The ranking weighs four things: an exact baseline, laptop or single-GPU compute, a direct link to course material (Q-learning, policy gradient, TD), and a defensible novelty claim. Every novelty claim below rests on the notes' literature searches, not an exhaustive review. Spend an hour in week 1 searching arXiv for each one.

| Rank | Project | Exact baseline | Compute | Course tie-in | Main risk |
|---|---|---|---|---|---|
| 1 | Last-iterate self-play PG on von Neumann + Kuhn/Leduc poker | Closed-form thresholds (1/9, 7/9, 5/9), V = 1/9; exact NashConv | Laptop CPU | Softmax PG, REINFORCE | Variance of sampled PG; scoping extensions |
| 2 | Calvano collusion: what drives it, with impulse-response test | Nash and monopoly prices (solve FOCs); profit gain Δ | Laptop CPU | Tabular Q-learning, exploration | Replication parameters [unverified]; long runs |
| 3 | Learning bidders under Bayesian values: FPA vs SPA vs BNE | b(v) = (n−1)v/n; truthful SPA; revenue (n−1)/(n+1) | Laptop CPU | Q-learning, PG, bandits | Small novelty margin if already done |
| 4 | Exploitability of RL-trained small LLMs in Kuhn poker | Exact NashConv over 12 infosets; value −1/18 | 1 GPU (A100/L4 preferred) | PG/GRPO, self-play | Compute, noisy training, prior work overlap |
| 5 | Preference-game dynamics (SPPO / Nash-MD / SPO) on intransitive matrices | LP-solved von Neumann winner; exact duality gap | Laptop CPU | MWU, mirror descent, PG | Less RL-flavored; risk of looking like an exercise |

### 1. Top pick: do policy-gradient self-play iterates converge on poker with a closed-form answer?

**Setup.** Write a custom von Neumann poker environment, about 100 lines; OpenSpiel probably doesn't ship one. Parametrize P1 as π(bet | x) and P2 as π(call | y), either with a binned softmax over N hand buckets or with a small MLP. Add OpenSpiel's Kuhn and Leduc for tree-structured validation.

**Methods compared.** Five methods, run on the same games.
- Naive simultaneous REINFORCE/PPO self-play.
- Alternating policy gradient, the Kalogiannis–Farina scheme.
- Entropy/magnet-regularized PG (MMD), with a fixed temperature, an annealed temperature, and a moving magnet.
- Optimistic gradient.
- Tabular CFR+/DCFR as the exact reference.

**Metrics.** Report exact exploitability, plotted separately for the last iterate and the average iterate. In von Neumann poker, the best response to any policy is itself a threshold rule, so exploitability can be computed analytically or on a fine grid. Also report distance of learned thresholds to (a, b, c) = (1/9, 7/9, 5/9) and of the value to 1/9 ([Ferguson & Ferguson](https://www.math.ucla.edu/~tom/papers/poker1.pdf)). In Kuhn and Leduc, report NashConv from OpenSpiel.

**Where the novelty is.** Three questions. (i) Continuous-type poker with a closed-form equilibrium is an underused PG benchmark; the notes found no prior use. (ii) P2 has many optimal strategies, so which one does regularization select? The hypothesis is that it picks the admissible threshold strategy, or a QRE limit. (iii) Does sampled PG match the NeurIPS 2025 theory, which assumes exact gradients? The notes flag that last-iterate behavior of *sample-based* PG with function approximation is open ([Kalogiannis & Farina](https://www.mit.edu/~gfarina/2025/neurips25_policy_gradient/neurips25_policy_gradient.pdf)). A stretch goal is to sweep the bet size B and recover the curve V(B) = B/((B+1)(B+4)), peaking at B = 2. A further stretch is to let P1 choose B (Newman poker).

**Tools.** NumPy/PyTorch, OpenSpiel (`cfr.py`, `discounted_cfr.py`, `mmd_dilated.py`, `exploitability.py`), and the MMD reference code at github.com/ssokota/mmd.

**Week-by-week plan.**
- Week 1: reproduce CFR exploitability going to zero on Kuhn and the −1/18 value. Build the von Neumann environment and its analytic best response. Verify that a hand-coded equilibrium policy has zero exploitability. Split: one person on OpenSpiel, one on the custom environment.
- Week 2: run all five methods on all three games with 5–10 seeds. Generate the cycling plot and a plot of the QRE floor against temperature.
- Week 3: equilibrium-selection analysis, B-sweep, ablations, write-up.

**Risks.** Sampled REINFORCE variance can hide the cycling effect. Mitigate this by also running exact-gradient (expected-payoff) versions, which are cheap here. Using the same seed for both players' noise can also create artifacts. Scope creep into Leduc deep RL is the other danger; treat Leduc as optional.

**Why it ranks first.** Every claim is checkable against closed forms. It uses exactly the algorithm the class taught. And it connects to theory from MIT faculty.

### 2. Is Q-learning collusion reward-punishment or exploration artifact?

**Setup.** A Calvano-style repeated Bertrand duopoly with logit demand and tabular Q-learning. The state is last period's price pair: 225 states with 15 prices. Implement in NumPy/Numba. Each run should take minutes.

**Exact baselines.** Solve the first-order conditions numerically for the Bertrand-Nash and monopoly prices. Report the profit gain Δ = (π − π_Nash)/(π_Monopoly − π_Nash) ([Calvano et al.](https://tobin.yale.edu/sites/default/files/2022-11/AIPricingCollusion.pdf)). Target the reported 85% duopoly gain ([FTC slides](https://www.ftc.gov/system/files/documents/public_events/1494697/2_vincenzo_denicolo.pdf)), and resolve the appendix discrepancy first.

**Methods compared.** Ablate one factor at a time.
- Exploration decay β.
- Memory k ∈ {0, 1}.
- Asynchronous vs. synchronous counterfactual updates ([AFP](https://econpapers.repec.org/RePEc:bla:jemstr:v:33:y:2024:i:2:p:276-304)).
- Simultaneous vs. sequential timing ([Klein](https://econpapers.repec.org/RePEc:bla:randje:v:52:y:2021:i:3:p:538-558)).
- Number of firms n from 2 to 5.
- SARSA and expected SARSA in place of Q-learning. This is a natural course tie-in the notes don't mention as studied.

Add a forced-deviation impulse-response test to separate genuine punishment from correlated miscoordination. This addresses den Boer et al.'s requirement that learned strategies be tested against deviations ([Management Science](https://pubsonline.informs.org/doi/10.1287/mnsc.2024.08557)).

**Where the novelty is.** One option is a mean-field extension: each firm conditions on own price plus the average price, as N grows. The notes believe this is untested but have not confirmed it. Another is an on-policy (SARSA) vs. off-policy (Q-learning) comparison framed through the AFP sync/async lens.

**Week-by-week plan.**
- Week 1: replicate the baseline and match the Nash and monopoly prices (≈1.47 and ≈1.92 [unverified]).
- Week 2: ablation grid plus impulse responses.
- Week 3: mean-field or SARSA extension, then write-up.

**Risks.** The replication parameters are [unverified]. Million-period runs multiplied by large grids need Numba and parallelism. The contribution is empirical rather than theoretical.

### 3. Do learning bidders find Bayes-Nash equilibrium when values are re-drawn?

**Setup.** Repeated first-price and second-price auctions with i.i.d. U[0,1] values re-drawn every round, and n = 2–5 bidders. Bidders are Q-learners or EXP3 over discretized (value, bid) pairs, plus a policy-gradient bidder.

**Exact baselines.** First-price BNE bid b(v) = (n−1)v/n, truthful bidding in second-price auctions, revenue (n−1)/(n+1) by revenue equivalence, and Myerson reserve 0.5.

**Methods compared.** Vary the feedback: bandit feedback vs. revealing the minimum winning bid. Under the latter, counterfactual updates over all bids become possible, which links the Banchio–Skrzypacz remedy to the AFP synchronous-update result ([Banchio & Skrzypacz](https://arxiv.org/pdf/2202.05947); [AFP](https://www.aeaweb.org/doi/10.1257/pandp.20221059)). Optionally compare against NPGA via bnelearn ([Bichler et al.](https://pub.dss.in.tum.de/bichler-research/2021_Nature_Bichler_Equilibrium_Learning.pdf)).

**Where the novelty is.** Whether first-price collusion survives Bayesian values is flagged as open in the notes, and the notes believe the original used fixed values [unverified]. **Week-by-week plan:** week 1, environments and the BNE check; week 2, learner × feedback × n grid; week 3, analysis. **Risk:** if a 2023–26 paper already settles the Bayesian case, the project becomes a replication. Check first. This could also merge with Project 2 into a single "economic MARL" project if the team prefers breadth.

### 4. Are self-play-trained small LLMs less exploitable than prompted ones?

**Setup.** Qwen3-0.6B/1.7B or Qwen2.5-0.5B/1.5B with LoRA and GRPO on text Kuhn poker, through TextArena/UnstableBaselines or a hand-scripted TRL loop.

**Methods compared.** Four opponent schemes, motivated by SPIRAL's finding that fixed opponents get exploited ([SPIRAL](https://huggingface.co/papers/2506.24119)):
- A fixed random opponent.
- A fixed CFR-optimal bot.
- Latest-self.
- A pool of past checkpoints (PSRO-lite).

Optionally also compare per-role vs. global advantage normalization, to arbitrate between SPIRAL and [Dr. MAS](https://arxiv.org/pdf/2602.08847v1).

**Metric.** Exact NashConv. Extract the model's action probabilities at each of the 12 information sets and compute the best response in OpenSpiel, using the protocol of [Strength Is Not Soundness](https://neurips.cc/virtual/2026/178174). Compare with that paper's 0.111–0.389 range for commercial models.

**Where the novelty is.** The notes found no exploitability analysis of *RL-trained* LLM self-play, but this is unconfirmed, and the commercial-model paper narrows the gap. **Week-by-week plan:** week 1, the extraction pipeline plus exploitability of the base model; week 2, GRPO runs; week 3, analysis. **Risks:** SPIRAL-scale results used multi-H100 compute (unconfirmed); a free Colab T4 is tight even for 1.7B; RL on sub-2B models is noisy; and the work is mostly engineering effort. The exact-evaluation anchor still makes even a negative result publishable-quality.

### 5. Do Nash-alignment updates cycle on intransitive preferences?

**Setup.** Random and structured intransitive preference matrices, such as rock-paper-scissors over response "styles." Their von Neumann winner is solved exactly by LP.

**Methods compared.** SPPO-style MWU, Nash-MD (mirror descent with a KL anchor), SPO self-play, and optimistic/extragradient variants ([NLHF](https://arxiv.org/abs/2312.00886) [venue unverified]; [SPPO](https://arxiv.org/html/2405.00675v5); [SPO](https://www.emergentmind.com/papers/2401.04056)).

**Metric.** Exact last-iterate vs. average-iterate duality gap, with and without sampled preference noise.

**Stretch.** A 0.5B model with a programmatic intransitive preference over outputs, so the target equilibrium is known.

**Week-by-week plan.** Week 1, toy dynamics; week 2, noise and sampling and the optimistic variants; week 3, the optional small LM and write-up. **Risk:** without the LLM phase it reads as a learning-in-games exercise rather than RL. It is best as a complement to Project 1.

**Not shortlisted.** The cooperative ideas are cheap with JaxMARL but lack exact baselines:
- A "convention-solvable?" benchmark audit with open-loop and memoryless policies.
- Environment vs. partner diversity in Overcooked.
- Other-Play symmetry training for Lewis signaling games.

The signaling-game idea is the strongest of the three if the team wants a cooperative project. Cross-play failure under symbol permutation is close to analytically predictable, and it runs in minutes.

## Conclusion

The literature changed from 2019 to 2026 in a way that favors small, careful projects. The big systems (Pluribus, DeepNash, Cicero) showed what scale can do. The most interesting recent results go the other way: generic policy gradient beating specialized deep game solvers once evaluation is exact, LLMs turning out highly exploitable despite strong win rates, and Q-learning "collusion" depending on update rules and exploration schedules. Each of these came from someone measuring distance to a known equilibrium rather than reporting reward against a baseline. For a three-week course project, exact evaluation is therefore the source of novelty, not a limitation.

**Recommendation.** Maria and Rafael should build Project 1. Use von Neumann poker's closed-form equilibrium as the headline testbed and Kuhn/Leduc as validation, and frame the work around one question: *when does the policy gradient we learned in class actually converge in self-play, and which equilibrium does it pick?* If they want a lower-risk path with the same exact-baseline discipline and a pure Q-learning focus, Project 2 is the fallback. If Project 1 is going well by the end of week 1, Project 5's preference-game dynamics make a natural one-section extension, linking poker self-play to LLM alignment.
