# Multi-Agent Learning and Game Theory with LLMs (2022–2026)

Legend: **[V]** = venue/details confirmed in a web search this session. **[M]** = from prior knowledge, not re-checked this session (arXiv IDs believed correct, but check them before citing). Search budget was ~15 queries, so coverage is broad, not exhaustive.

---

## 1. Self-play for LLMs (SPIN, Absolute Zero, SPIRAL, SPAG/adversarial taboo, asymmetric self-play)

### Takeaway
Self-play for LLMs has split into two lines. (a) **Zero-sum game self-play** (SPAG, SPIRAL) uses game outcomes as verifiable rewards and transfers to math and general reasoning. (b) **Asymmetric proposer/solver self-play** (Absolute Zero, R-Zero, Language Self-Play) has one model invent tasks for itself. Recurring findings across both lines: *fixed opponents get exploited* and *self-reward or pseudo-labels can collapse*. Both are open RL problems that can be studied at small scale.

### Cited Findings
- **SPIN** (Chen et al., "Self-Play Fine-Tuning Converts Weak LMs to Strong LMs", ICML 2024) **[M]**: the model at iteration t is trained to tell human SFT responses apart from its own iteration t−1 generations. The loss is DPO-like. The global optimum is reached when the model's distribution equals the data distribution. This is "self-play" only in a GAN-like sense. — [arXiv 2401.01335](https://arxiv.org/abs/2401.01335)
- **SPAG / Adversarial Taboo** (Cheng et al., Tencent AI Lab, NeurIPS 2024) **[V]**: an attacker knows a target word and tries to make the defender say it unknowingly. The defender tries to infer the word. The LLM plays both roles. Training is offline RL on winning episodes, iterated. Reasoning benchmarks improve uniformly, and the gain keeps growing over iterations. Models were LLaMA-2-7B and Baichuan-2-13B. Code: github.com/Linear95/SPAG. — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/e4be7e9867ef163563f4a5e90cec478f-Paper-Conference.pdf); [arXiv 2404.10642](https://www.arxiv.org/abs/2404.10642v3)
- **SPIRAL** (arXiv 2506.24119, **ICLR 2026** poster) **[V]**: online, multi-turn, multi-agent RL self-play on TicTacToe, Kuhn Poker and Simple Negotiation (built on TextArena-style envs). It introduces **Role-conditioned Advantage Estimation (RAE)**, a per-role baseline that reduces variance. Results:
  - Qwen3-4B-Base trained on Kuhn Poker alone gains +8.6% on math and +8.4% on general reasoning. This beats SFT on 25k expert trajectories.
  - Gains reach up to 10% across 8 benchmarks and 4 models. Multi-game training works best.
  - **Fixed or random opponents work poorly**: fixed opponents get exploited and generalization suffers.
  — [HF papers](https://huggingface.co/papers/2506.24119); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10011289)
- **Absolute Zero / AZR** (Zhao et al., NeurIPS 2025) **[V]**: one model both proposes code-reasoning tasks (deduction, abduction, induction) and solves them, with no human data. A code executor validates tasks and answers. It reports SOTA coding and math among zero-data methods. — [arXiv 2505.03335](https://arxiv.org/abs/2505.03335); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/116121)
- **R-Zero** (ICLR 2026) **[V]**: a Challenger and a Solver are initialized from the same base model and co-evolve.
  - Challenger reward is based on Solver uncertainty, measured by self-consistency.
  - The Solver trains with GRPO on majority-vote pseudo-labels.
  - Reported gains on Qwen3-4B-Base: +6.49 math, +7.54 general reasoning.
  — [arXiv 2508.05004](https://arxiv.org/html/2508.05004v4); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d49b9aacebda61051166335af6fd3061-Abstract-Conference.html)
- **Language Self-Play (LSP)** (Meta Superintelligence Labs + UC Berkeley, arXiv Sept 2025, preprint) **[V]**:
  - Challenger/Solver modes of one model (Llama-3.2-3B-Instruct) are trained for instruction following.
  - LSP-Zero, which has no self-reward, degrades into reward hacking. A self-reward term acts as a regularizer.
  - AlpacaEval: LSP 40.6% vs GRPO 40.9%, so it matches but does not beat data-based RL.
  - Critics questioned its novelty relative to prior work.
  — [arXiv 2509.07414](https://arxiv.org/html/2509.07414v3); [Moonlight review](https://www.themoonlight.io/review/language-self-play-for-data-free-training)
- **Self-play in non-zero-sum language games** (Liao, Tomlin, Klein, arXiv 2406.18872, 2024) **[V]**: Deal or No Deal with objectives ranging from cooperative to competitive. Iterative filtered behavior cloning yields 14–17× higher task reward. Gains are weaker in the strictly competitive setting, where self-play overfits. — [arXiv 2406.18872](https://arxiv.org/abs/2406.18872v2)
- **Negotiation with self-play + AI feedback** (Fu et al., arXiv 2305.10142, 2023) **[V, venue not checked]**: a balloon-price bargaining game with a critic LLM giving in-context feedback. Detecting "no deal" is harder than detecting "deal". — [arXiv 2305.10142](https://arxiv.org/pdf/2305.10142)

### Inferences
- Generalization in SPIRAL appears to depend on *opponent non-stationarity*, not on the game's content. This is the classic MARL argument for self-play and league training.
- Proposer/solver methods are essentially **asymmetric self-play / automatic curricula** (cf. Sukhbaatar et al. 2018 [M]). The proposer reward ("learnability", mid-range solve rate) closely resembles PAIRED/regret-based unsupervised environment design. Testing that connection explicitly would be a clean project.
- Collapse modes are under-characterized at small scale: degenerate tasks, pseudo-label drift, and reward hacking without self-reward.

### Gaps
- Exact SPAG benchmark numbers were not retrieved.
- I did not verify whether SPIN self-play actually improves past 2–3 iterations under independent replication.
- Other 2025–26 self-play variants (vision self-play, "multi-agent evolve", etc.) were not checked.

---

## 2. Debate and multi-agent deliberation

### Takeaway
Two research programs share the word "debate":
- **Debate as scalable oversight** (Irving et al. 2018): adversarial debaters argue in front of a weaker judge. Evidence from 2024 is cautiously positive. Debate beats consultancy, and *training* debaters to win raises judge accuracy.
- **Multi-agent debate (MAD) for reasoning** (Du et al. 2023): models revise answers together. Evidence from 2024–25 is largely negative once compute-matched. Most of the gain comes from majority voting, and the debate dynamics form a martingale.

### Cited Findings
- **Irving, Christiano, Amodei, "AI safety via debate"** (arXiv 2018) **[M]**: a zero-sum debate game judged by a human. With optimal play, debate can answer PSPACE questions using a polynomial-time judge. — [arXiv 1805.00899](https://arxiv.org/abs/1805.00899)
- **Du et al., "Improving Factuality and Reasoning in LMs through Multiagent Debate"** (arXiv 2023; ICML 2024) **[M]**: several model instances answer and then iteratively read and revise each other's answers. Reported gains on arithmetic, GSM8K, chess-move validity and biographies. — [arXiv 2305.14325](https://arxiv.org/abs/2305.14325)
- **Liang et al., "Encouraging Divergent Thinking … Multi-Agent Debate"** (EMNLP 2024) **[M]**: this paper introduced the "degeneration of thought" motivation for MAD. — [arXiv 2305.19118](https://arxiv.org/abs/2305.19118)
- **Khan et al., "Debating with More Persuasive LLMs Leads to More Truthful Answers"** (ICML 2024, PMLR 235) **[V]**: on QuALITY with an information-asymmetric judge, debate yields 88% accuracy for non-expert humans and 76% for LLM judges. Naive baselines are 60% and 48%. Optimizing debaters for persuasiveness *raises* judge accuracy in debate, but *lowers* it in consultancy. I have seen it widely reported as an ICML 2024 best paper, but that is **not confirmed** in this search. — [PMLR](https://proceedings.mlr.press/v235/khan24a.html); [arXiv 2402.06782](https://arxiv.org/html/2402.06782v4)
- **Kenton et al. (Google DeepMind), "On scalable oversight with weak LLMs judging strong LLMs"** (NeurIPS 2024) **[V]**:
  - Covers math, coding, logic and multimodal tasks.
  - Debate beats consultancy when the consultant's side is assigned at random.
  - Compared with direct QA, results are mixed and depend on task type (as I recall the paper's framing).
  - Stronger debaters help judges only modestly.
  — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/899511e37a8e01e1bd6f6f1d377cc250-Abstract.html); [arXiv 2407.04622](https://arxiv.org/html/2407.04622v2)
- **Arnesen, Rein, Michael, "Training LMs to Win Debates with Self-Play Improves Judge Accuracy"** (arXiv 2409.16636, 2024; venue not confirmed) **[V]**: DPO-variant self-play training of debaters gives a +4% absolute gain in judge accuracy (p<1e-6) on long-context reading comprehension. Trained *consultancy* shows no such link. — [arXiv 2409.16636](https://arxiv.org/pdf/2409.16636)
- **Michael et al., "Debate Helps Supervise Unreliable Experts"** (arXiv 2311.08702, 2023) **[M]**: an early human-debater study that motivated the work above. — [arXiv 2311.08702](https://arxiv.org/abs/2311.08702)
- **Brown-Cohen, Irving, Piliouras, "Scalable AI Safety via Doubly-Efficient Debate"** (ICML 2024) **[M]**: a complexity-theoretic protocol where an honest debater can win with polynomial effort even against a dishonest debater with more compute. — [arXiv 2311.14125](https://arxiv.org/abs/2311.14125)
- **Prover–Verifier Games** (Kirchner et al., OpenAI, arXiv 2407.13692, 2024) **[M]**: helpful and sneaky provers play against a small verifier on GSM-style math to improve legibility. This is a game-theoretic training setup that runs at small scale. — [arXiv 2407.13692](https://arxiv.org/abs/2407.13692)
- **Smit et al., "Should we be going MAD?"** (ICML 2024) **[V]**: MAD protocols *do not reliably beat* other prompting strategies such as self-consistency. They are hyperparameter-sensitive. Tuning the agents' *agreement level* can push MAD above the baselines. Code: instadeepai/DebateLLM. — [PMLR](https://proceedings.mlr.press/v235/smit24a.html)
- **Choi, Zhu, Li, "Debate or Vote"** (NeurIPS 2025) **[V]**: across 7 NLP benchmarks, majority voting explains most of MAD's gains. The authors prove that an agent's belief in the correct answer is a **martingale** under debate, so debate alone does not raise expected correctness. Biasing updates toward the majority (MAD-Conformist/Follower) helps. The variant details come from a secondary review. — [arXiv 2508.17536](https://arxiv.org/pdf/2508.17536); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/116557)

### Inferences
- "Does debate help?" Prompted MAD for accuracy is mostly an ensemble. **Trained** adversarial debate for oversight is where the positive signal is. RL-training of debaters with a small judge is still thinly explored.
- The martingale result suggests a clean project: design or learn update rules (e.g., RL-trained "when to change my mind") that break the martingale. Then measure against compute-matched majority voting.

### Gaps
- I did not verify a large-scale replication of Du et al. under compute matching beyond Smit and Choi.
- The Khan et al. best-paper status was not confirmed.

---

## 3. LLM agents in strategic games (Cicero, negotiation, GTBench, Nash play, repeated games)

### Takeaway
LLMs are decent at self-interested play (iterated PD) and at probabilistic or imperfect-information games. They are weak at deterministic complete-information games, at coordination, and at reaching equilibrium. The strongest systems (Cicero) pair an LLM with an explicit planning/RL module rather than using the LLM alone.

### Cited Findings
- **Cicero** (Meta FAIR, Science 2022) **[M]**: human-level *full-press* (natural-language) Diplomacy. A 2.7B-class dialogue LM is conditioned on intents from a strategic planning module, which uses piKL-regularized self-play RL anchored to human play. It placed in the top 10% of players over 40 online games. — [Science, doi:10.1126/science.ade9097](https://www.science.org/doi/10.1126/science.ade9097)
- **Deal or No Deal origin**: Lewis et al. 2017 (EMNLP) **[M]**, pre-2022 baseline. RL self-play led to language drift. — [arXiv 1706.05125](https://arxiv.org/abs/1706.05125)
- **GTBench** (Duan et al., NeurIPS 2024; arXiv title says "Limitations", proceedings title says "Capabilities") **[V]**:
  - 10 games classified by complete/incomplete information, static/dynamic, and probabilistic/deterministic.
  - LLMs fail in complete-information deterministic games but are competitive in probabilistic ones.
  - Code pretraining helps.
  - CoT/ToT give inconsistent gains (secondary source).
  — [NeurIPS 2024](https://papers.neurips.cc/paper_files/paper/2024/hash/3191170938b6102e5c203b036b7c16dd-Abstract-Conference.html); [arXiv 2402.12348](https://arxiv.org/html/2402.12348v2)
- **GAMA(γ)-Bench** (Huang et al., ICLR 2025) **[V]**: 8 multi-player classical games with dynamic scoring. Equilibrium play is used as the yardstick. Scores vary by arXiv version, e.g., Gemini-1.5-Pro 63.8, LLaMA-3.1-70B 60.9, GPT-4 60.5 in one version. — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a46adbe2f0ca0e16ef8857e188991ad7-Abstract-Conference.html); [arXiv 2403.11807](https://arxiv.org/abs/2403.11807v4)
- **Akata et al., "Playing repeated games with LLMs"** (Nature Human Behaviour, 2025; arXiv 2023) **[V]**: finitely repeated 2×2 games.
  - GPT-4 does well in PD-family games where self-interest pays, but is unforgiving.
  - It coordinates poorly, e.g., in Battle of the Sexes against an alternating partner.
  - "Social chain-of-thought" (predict the opponent first) improves coordination.
  — [Helmholtz Munich summary](https://www.helmholtz-munich.de/en/hca/news-detail/ai-meets-game-theory-how-language-models-perform-in-human-like-social-scenarios); [DOI 10.1038/s41562-025-02172-y](https://doi.org/10.1038/s41562-025-02172-y)
- **Fan et al., "Can LLMs Serve as Rational Players in Game Theory?"** (AAAI 2024) **[M]**: LLMs fail to build or refine beliefs and to stay consistent with their stated preferences. — [arXiv 2312.05488](https://arxiv.org/abs/2312.05488)
- **Gemp et al. (DeepMind), "States as Strings as Strategies: Steering LMs with Game-Theoretic Solvers"** (arXiv 2402.01704, 2024) **[M]**: dialogue is formalized as an extensive-form game, so CFR/PSRO-style solvers can pick dialogue "strategies". — [arXiv 2402.01704](https://arxiv.org/abs/2402.01704)
- **Hua et al., "Game-theoretic LLM: Agent Workflow for Negotiation Games"** (arXiv 2411.05990, 2024) **[M]**: dominant-strategy search and backward-induction workflows raise the rate of Nash-consistent play. These were cited by Hakimov et al. 2025 **[V]**. — [Hakimov 2025 PDF](https://clp.ling.uni-potsdam.de/publications/Hakimov-2025-2.pdf)
- **TextArena** (Guertler et al., arXiv 2504.11442, 2025) **[M]**: 50+ text games with Gym-like APIs and an online Elo leaderboard. SPIRAL used games of this type. — [arXiv 2504.11442](https://arxiv.org/abs/2504.11442)

### Inferences
- "Do LLMs play Nash?" Mostly not by default. Prompted LLMs deviate systematically (over-cooperation, failed backward induction, poor mixing in Kuhn-poker-like games). Small solvable games (Kuhn/Leduc poker, matrix games via OpenSpiel) allow **exact exploitability measurement**. This is the gold standard for verifiable evaluation and is rarely reported for LLM policies.

### Gaps
- I found no paper that reports exact exploitability (NashConv) of RL-trained LLM policies in Kuhn/Leduc poker. SPIRAL reports win rates and transfer, not exploitability, as far as these searches showed. This looks like an **open niche** (unconfirmed).
- I found no 2025 paper that applies RL with an explicit Nash criterion to LLM negotiation.

---

## 4. Game-theoretic alignment (NLHF, SPPO, minimax RLHF, multi-agent RL fine-tuning)

### Takeaway
Preference-based alignment has been recast as finding a **Nash equilibrium of a two-player constant-sum preference game** (the von Neumann winner). This removes the Bradley–Terry/transitivity assumption. Methods include NLHF (mirror descent), SPO (Swamy, "minimaximalist"), SPPO, and DNO. In 2025–26 a separate line extends GRPO/PPO to **cooperative multi-LLM systems** (MARFT, MAGRPO, M-GRPO, Dr. MAS). These methods inherit classic MARL problems: credit assignment, lazy agents, and normalization or baseline instability.

### Cited Findings
- **Nash Learning from Human Feedback** (Munos et al., DeepMind, arXiv Dec 2023; ICML 2024) **[M for venue; cited by SPPO V]**:
  - Learns a pairwise preference model P(y≻y′|x).
  - Seeks the KL-regularized Nash equilibrium.
  - Algorithm: Nash-MD (on-policy mirror descent).
  - Pairwise preference prediction is more accurate than BT reward models.
  — [arXiv 2312.00886](https://arxiv.org/abs/2312.00886)
- **SPO, "A Minimaximalist Approach to RLHF"** (Swamy et al., ICML 2024) **[V]**: exploits the game's symmetry so that a single agent can play itself with convergence guarantees. Handles intransitive or noisy preferences. — [arXiv 2401.04056](https://www.emergentmind.com/papers/2401.04056)
- **SPPO** (Wu, Sun, Yuan, Ji, Yang, Gu; ICLR 2025) **[V]**: multiplicative-weights-style iterative updates toward the constant-sum game's Nash equilibrium, with a convergence guarantee. With only 60k UltraFeedback prompts and the 0.4B **PairRM** preference model, Mistral-7B-Instruct reaches 28.53% LC win rate vs GPT-4-Turbo on AlpacaEval 2.0. — [arXiv 2405.00675](https://arxiv.org/html/2405.00675v5); [ICLR 2025](https://iclr.cc/virtual/2025/poster/29189)
- **Direct Nash Optimization (DNO)** (Rosset et al., Microsoft, arXiv 2404.03715, 2024) **[M]**: a batched on-policy contrastive algorithm targeting the general-preference Nash. — [arXiv 2404.03715](https://arxiv.org/abs/2404.03715)
- **Calandriello et al., "Human Alignment of LLMs through Online Preference Optimisation"** (ICML 2024) **[M]**: links online IPO to Nash-MD. — [arXiv 2403.08635](https://arxiv.org/abs/2403.08635)
- **MARFT** (Liao, Wen, Wang, Zhang; SJTU/OPPO; arXiv 2504.16129, 2025; preprint) **[V]**: reinforcement fine-tuning for "LaMAS" (LLM multi-agent systems).
  - Naive single-agent RFT in a multi-agent setting causes instability, inactive agents and inefficient communication.
  - Experiments use 2–4-agent workflows on DeepScaleR and DeepCoder, with and without parameter sharing, compared against IPPO.
  - Code: github.com/jwliao-ai/MARFT.
  — [arXiv 2504.16129](https://arxiv.org/html/2504.16129v4)
- **MAGRPO, "LLM Collaboration with Multi-Agent RL"** (Liu et al., arXiv 2508.04652, 2025) **[V]**: formalizes multi-LLM collaboration as a Dec-POMDP and trains with multi-agent GRPO on writing and coding collaboration. Code: OpenMLRL/CoMLRL. — [arXiv 2508.04652](https://arxiv.org/html/2508.04652v4)
- **M-GRPO** (arXiv 2511.13288, Nov 2025) **[V]**: hierarchical GRPO with a planner and tool-using sub-agents. It beats single-agent GRPO and frozen-subagent baselines on GAIA, XBench-DeepSearch and WebWalkerQA. — [arXiv 2511.13288](https://arxiv.org/pdf/2511.13288)
- **Dr. MAS** (arXiv 2602.08847, early 2026) **[V]**: finds a training instability when vanilla GRPO is applied to multi-agent systems and fixes it with **global** advantage normalization. Evaluated on math and multi-turn search. — [arXiv 2602.08847](https://arxiv.org/pdf/2602.08847v1)
- **MAPoRL** (Park et al., 2025, "multi-agent post-co-training for collaborative LLMs with RL") **[M, uncertain venue (possibly ACL 2025)]**: co-trains discuss-and-verify agents with MARL rewards. **No URL was verified, so check before citing.**

### Inferences
- Several symmetric-game alignment methods (SPO, SPPO, Nash-MD) are learning-in-games algorithms (MWU, mirror descent, fictitious play). Their *last-iterate vs average-iterate* convergence and cycling under intransitive preferences can be checked on toy preference matrices before any LLM is involved. This is directly connected to 6.7920 material.
- Multi-agent GRPO work keeps rediscovering MARL pathologies: lazy agents, non-stationarity, and baseline choice (per-role vs global; cf. SPIRAL's RAE vs Dr. MAS's global normalization). A **controlled comparison of advantage baselines** in two-agent LLM training is an obvious open question.

### Gaps
- NLHF's ICML 2024 venue was not re-verified (high confidence it is ICML 2024).
- Peer-review status of MARFT, MAGRPO, M-GRPO and Dr. MAS is unknown.
- 2026 follow-ups on preference-game convergence (e.g., optimistic or extragradient variants for LLMs) were not searched.

---

## 5. Open problems and feasible small-compute project ideas (2 people, ~3 weeks, 0.5–3B models)

### Takeaway
The best projects use **small, exactly solvable games or verifiable tasks** so that RL quality can be measured *exactly*: exploitability, win rate vs a Nash bot, accuracy vs majority vote. Each should isolate one MARL question (opponent sampling, advantage baseline, convergence of a learning-in-games update) that the 2024–26 LLM papers left loose.

### Cited Findings (open problems grounded in sources)
- Fixed-opponent exploitation vs self-play generalization: SPIRAL shows the phenomenon but only *partly* explains it. — [SPIRAL](https://huggingface.co/papers/2506.24119)
- Per-role (RAE) vs global advantage normalization disagree across papers. — [SPIRAL](https://huggingface.co/papers/2506.24119); [Dr. MAS](https://arxiv.org/pdf/2602.08847v1)
- Debate dynamics are a martingale, so how to break it is open. — [Debate or Vote](https://arxiv.org/pdf/2508.17536)
- Self-play collapse without grounding: LSP-Zero hacks its reward. Competitive Deal-or-No-Deal self-play overfits. — [LSP](https://arxiv.org/html/2509.07414v3); [Liao et al.](https://arxiv.org/abs/2406.18872v2)
- Inactive or lazy agents in multi-LLM RL. — [MARFT](https://arxiv.org/html/2504.16129v4)
- LLMs coordinate poorly in repeated games. — [Akata et al.](https://www.helmholtz-munich.de/en/hca/news-detail/ai-meets-game-theory-how-language-models-perform-in-human-like-social-scenarios)
- Trained debate improves a weak judge, but has only been tested in one domain. — [Arnesen et al.](https://arxiv.org/pdf/2409.16636)

### Inferences — concrete project ideas (ranked by feasibility × verifiability)
1. **Exploitability of self-play LLM policies in Kuhn poker (and Leduc if time allows).**
   - Model: Qwen2.5-0.5B/1.5B-Instruct with LoRA, trained by GRPO.
   - Compare four opponent schemes: (a) fixed random, (b) fixed CFR-optimal bot, (c) latest-self, (d) a fictitious-play-style pool of past checkpoints (PSRO-lite).
   - **Metric**: exact NashConv/exploitability. Extract the LLM's action probabilities per infoset; Kuhn has only 12 infosets, so a best response is computed exactly with OpenSpiel.
   - Optional: transfer to GSM8K or MATH-500 subsets, as in SPIRAL.
   - Novel angle (unconfirmed gap): there appears to be no exploitability analysis of LLM self-play.
2. **Advantage baselines for two-player LLM RL.** Hold the game fixed (Kuhn poker or TicTacToe in TextArena) and compare no baseline vs per-role RAE vs global normalization vs leave-one-out. Measure variance, win rate vs a fixed bot and stability. This directly arbitrates SPIRAL vs Dr. MAS.
3. **Learning dynamics of preference games (NLHF/SPPO/SPO) on toy and small-LM problems.**
   - Phase 1, no LLM: run MWU (SPPO), Nash-MD and SPO on random intransitive preference matrices. Measure last-iterate vs average-iterate duality gap; add an optimistic/extragradient variant.
   - Phase 2: a small LM (0.5B) with a *synthetic, programmatically defined intransitive preference* over outputs, e.g., a rock-paper-scissors over styles. The von Neumann winner is then known exactly.
   - Cheap, theory-heavy, and fits a graduate RL class well.
4. **Breaking the debate martingale.**
   - Setup: 3 small agents (1.5B) on GSM8K/ARC with verifiable answers.
   - Baselines: compute-matched majority vote, self-consistency, vanilla MAD.
   - Then RL-train a "revise/keep" policy with an outcome reward, so the agent learns when to update toward peers. Test whether accuracy beats majority vote.
   - All evaluation is automatic.
5. **Asymmetric self-play curriculum (Absolute Zero / R-Zero-lite) on a verifiable synthetic domain.** Domains: arithmetic expressions, Countdown, or small Python I/O. Compare proposer rewards (learnability = p(1−p), R-Zero's uncertainty, PAIRED-style regret against a frozen antagonist). Measure solver accuracy on a held-out human set and track proposer collapse.
6. **Adversarial Taboo at small scale (SPAG replication).** Train a 0.5–1.5B model with offline RL or GRPO. Win/loss is checked by string match, so the reward is verifiable. Ablate against a fixed opponent and measure transfer to small reasoning sets. Risk: weaker transfer at 0.5B.
7. **Iterated games with RL-trained LLMs.**
   - GRPO-train a 1.5B model in iterated PD and Battle of the Sexes against a population of classic strategies (TFT, Grim, alternator).
   - Measure regret against the best fixed strategy, cooperation rates, and whether "social CoT" emerges.
   - Payoffs are exact.
8. **Small trained debate for oversight.** Two 1.5B debaters argue over answers to QuALITY-style questions or synthetic hidden-information questions, judged by a 0.5B judge that cannot see the passage. Compare trained debate vs consultancy against judge accuracy, replicating Arnesen et al. at small scale. Riskier: judge quality at 0.5B may be too low.

**Practical stack [M]**:
- Models: HF TRL (GRPOTrainer), vLLM for rollouts, LoRA; Qwen2.5-0.5B/1.5B-Instruct or Qwen3-0.6B/1.7B.
- Games and solvers: OpenSpiel (exact solvers, exploitability) and TextArena (text game envs).
- Expected compute: ideas 1–3 need on the order of a single 24–80GB GPU for days (my estimate, not sourced).

### Gaps
- Compute estimates are my own inference.
- I did not verify that TRL supports multi-agent rollouts natively. A custom two-policy rollout loop is likely needed.
- I did not verify whether a 2026 paper already measures LLM exploitability in Kuhn poker. Search "LLM exploitability Kuhn poker" before committing to idea 1.
