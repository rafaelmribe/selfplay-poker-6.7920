# Cooperative and Mixed-Motive Multi-Agent RL (2017–2026)

Notation: a dagger (†) marks a citation given from prior knowledge and **not re-verified by web search in this session**. The year and venue are believed correct, but the report writer should check them before final use. Every item without a † was checked against a primary or proceedings page this session.

---

## Cooperative MARL methods: independent learning vs. CTDE, and benchmarks

### Takeaway
Centralized training with decentralized execution (CTDE) has been the dominant paradigm since about 2017. It comes in two families: value factorization (VDN, then QMIX, then QTRAN/QPLEX) and centralized-critic actor-critic (MADDPG, COMA, MAPPO). Since about 2020–2022, careful work has shown that well-tuned PPO (independent IPPO, or MAPPO with a centralized value function) matches or beats the specialised methods. Benchmark validity is now a central concern: SMAC can be "solved" by open-loop policies, which motivated SMACv2. JAX reimplementations (JaxMARL/SMAX) make laptop or single-GPU experiments realistic.

### Cited Findings
- **Value factorization.** VDN: Sunehag et al., AAMAS 2018† (sums per-agent Q-values). QMIX: Rashid et al., ICML 2018† (monotonic mixing network conditioned on global state). QTRAN: Son et al., ICML 2019†. QPLEX: Wang et al., ICLR 2021†. Weighted QMIX: Rashid et al., NeurIPS 2020†. The monotonicity constraint limits which joint Q-functions QMIX can represent. This is the standard motivation for the later variants.†
- **Centralized critics.** MADDPG: Lowe et al., NeurIPS 2017†. It introduced the Multi-Agent Particle Environment (MPE), with cooperative, competitive and communication scenarios. COMA: Foerster et al., AAAI 2018†, which uses a counterfactual baseline for credit assignment.
- **PPO baselines.** "Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?" (de Witt et al., arXiv 2020†) showed that IPPO is competitive on SMAC. MAPPO, "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (Yu et al., NeurIPS 2022 Datasets & Benchmarks†), showed that PPO with a centralized value function and specific implementation choices (value normalization, the global-state input, limited epochs, the clipping value) reaches strong results on MPE, SMAC, Google Research Football and Hanabi.
- **Benchmarking.** Papoudakis et al., "Benchmarking Multi-Agent Deep RL Algorithms in Cooperative Tasks" (NeurIPS 2021 Datasets & Benchmarks†), introduced EPyMARL with Level-Based Foraging (LBF) and Multi-Robot Warehouse (RWARE). These are small grid tasks that are good for laptop-scale work.
- **SMAC:** Samvelyan et al., AAMAS 2019 (extended abstract)†.
- **SMACv2** (Ellis et al., NeurIPS 2023 Datasets & Benchmarks) showed that "an open-loop policy conditioned only on the timestep can achieve non-trivial win rates for many SMAC scenarios". In other words, SMAC lacks enough stochasticity and partial observability. SMACv2 fixes this with procedurally generated scenarios (randomized unit types and start positions) and an extended partial-observability setting, which forces closed-loop policies. Its experiments use MAPPO and QMIX. Code: github.com/oxwhirl/smacv2. — [NeurIPS 2023 proceedings](https://proceedings.nips.cc/paper_files/paper/2023/file/764c18ad230f9e7bf6a77ffc2312c55e-Paper-Datasets_and_Benchmarks.pdf); [arXiv 2212.07489](https://arxiv.org/abs/2212.07489v2)
- **JaxMARL** (Rutherford et al., NeurIPS 2024 Datasets & Benchmarks) provides JAX implementations of eight common MARL environments under one API, including MPE, Overcooked, Hanabi, STORM (matrix-game social dilemmas in a grid world), Coin Game and SMAX.
  - SMAX is an approximate reimplementation of SMAC/SMACv2 written entirely in JAX, with no StarCraft II engine.
  - The reported speedups are "up to 12,500x" for the training pipeline (NeurIPS abstract) and about 40,000x for SMAX compared with SMAC on one GPU. The two figures come from different setups and versions, so check the paper before quoting either.
  - Code: github.com/FLAIROx/JaxMARL. — [NeurIPS 2024 abstract](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5aee125f052c90e326dcf6f380df94f6-Abstract.html); [arXiv 2311.10090](https://arxiv.org/html/2311.10090v5)
- **Position paper.** "Remembering the Markov Property in Cooperative MARL" (Tessera et al., arXiv July 2025) argues that current cooperative MARL successes rest on simple conventions, not on memory-based reasoning about partners. It blames the benchmarks rather than the models and calls for environments that require observation-grounded behaviour and memory-based reasoning about partners. — [arXiv 2507.18333](https://arxiv.org/abs/2507.18333)

### Inferences
- For a class project, PPO-family baselines (IPPO and MAPPO) are the expected reference points. A new method that does not beat a tuned MAPPO is hard to defend.
- JaxMARL is probably the most important practical enabler. Experiments that used to need a cluster (SMAC-like, Overcooked, Hanabi) become feasible on one GPU in hours.
- SMACv2 and Tessera et al. (2025) point to a fertile project direction: test whether a benchmark actually requires reacting to partners or observations, using open-loop or memoryless baselines and partner-swap tests.

### Gaps
- I did not re-verify MAPPO's exact venue and ablations, or the QMIX/VDN/COMA/MADDPG citations, in this session (they are marked †).
- I found no 2025–2026 consensus "new SOTA" cooperative algorithm. Recent work seems to focus on benchmarks and evaluation rather than new value-factorization methods, but I could not confirm this exhaustively.

---

## Zero-shot coordination and ad-hoc teamwork (Hanabi, Other-Play, Overcooked, FCP, human-AI)

### Takeaway
Self-play agents learn arbitrary conventions that break with new partners. The line of work runs as follows:
1. Benchmarks: the Hanabi challenge and Overcooked-AI.
2. Symmetry-aware training: Other-Play.
3. Convention-free grounding: Off-Belief Learning.
4. Partner-population diversity: Fictitious Co-Play, TrajeDi, HSP.
5. Most recently (2024–2026), environment diversity and open-ended teammate generation: Cross-Environment Cooperation, the Overcooked Generalisation Challenge and ROTATE.

The key finding of 2025 is that diversity in environments can beat diversity in partners.

### Cited Findings
- **Hanabi challenge** (Bard et al., Artificial Intelligence journal, 2020†). It frames cooperative imperfect-information play and theory of mind, with separate self-play and ad-hoc settings.
- **Other-Play** (Hu, Lerer, Peysakhovich, Foerster, ICML 2020†) trains against symmetry-permuted partners so that agents avoid arbitrary symmetry-breaking conventions. Cross-play is the evaluation metric.
- **Off-Belief Learning** (Hu et al., ICML 2021; PMLR 139:4369–4379) has the agent assume its past actions came from a fixed policy π₀ while it optimizes future play. With uniform-random π₀ it converges to a unique, "grounded", convention-free policy, and iterating the method gives a hierarchy of reasoning depth. Reported Hanabi results: a self-play score of 20.92 without conventions, better cross-play than prior methods, and good ad-hoc play with human-imitation agents. — [arXiv 2103.04000](https://arxiv.org/abs/2103.04000); [ICML 2021](https://icml.cc/virtual/2021/poster/9801)
- **Overcooked-AI** (Carroll et al., "On the Utility of Learning about Humans for Human-AI Coordination", NeurIPS 2019†). Self-play agents do poorly with humans, and agents trained against behaviour-cloned human models do better.
- **Partner-diversity methods:**
  - Fictitious Co-Play (Strouse et al., NeurIPS 2021†) trains a best response to a population of self-play agents and their past checkpoints, without human data.
  - TrajeDi (Lupu et al., ICML 2021†).
  - Hidden-utility Self-Play, HSP (Yu et al., ICLR 2023†).
- **Survey.** "A Survey of Ad Hoc Teamwork Research" (Mirsky et al., EUMAS 2022 / arXiv 2022†; venue uncertain).
- **Overcooked Generalisation Challenge** (Ruhdorfer, Bortoletto, Penzkofer, Bulling; arXiv 2406.17949, June 2024, revised in 2025) tests zero-shot cooperation with unseen partners and unseen kitchen layouts.
  - It is built on the minimax unsupervised environment design (UED) suite and is GPU-accelerated.
  - Current dual-curriculum-design methods struggle to generalise on it. PAIRED with a SoftMoE-LSTM showed some promise.
  - More generally capable policies coordinate better zero-shot.
  - Final venue unverified. — [arXiv 2406.17949](https://arxiv.org/abs/2406.17949v2)
- **Cross-Environment Cooperation** (Jha, Carvalho, Liang, Du, Kleiman-Weiner, Jaques; ICML 2025 oral, PMLR 267) uses self-play with a single partner across billions of procedurally generated coordination problems, produced by JAX generators.
  - Main finding: environment diversity beats partner diversity in cross-play.
  - On Overcooked, the method outperforms baselines when paired with real humans. — [PMLR](https://proceedings.mlr.press/v267/jha25b.html); [arXiv 2504.12714](https://arxiv.org/abs/2504.12714v2)
- **ROTATE** (Wang, Rahman, Cui, Sung, Stone; arXiv 2505.23686, May 2025; listed as a NeurIPS poster, with the virtual page under neurips.cc/virtual/2026, so the venue year needs checking).
  - It alternates between improving the ad-hoc agent and generating new teammates that expose its weaknesses.
  - A per-state regret objective avoids "self-sabotaging" teammates.
  - It outperforms baselines on unseen teammates in Overcooked and Level-Based Foraging. — [arXiv](https://arxiv.org/abs/2505.23686); [NeurIPS listing](https://neurips.cc/virtual/2026/poster/150582)

### Inferences
- Cross-play matrices and held-out-partner evaluation are now standard. Any project in this area should report a cross-play matrix, not just self-play return.
- The 2025 shift toward environment diversity and UED suggests cheap, testable project questions. For example, in JaxMARL Overcooked or a toy coordination game, how does cross-play scale with the number of training layouts compared with the number of training partners?

### Gaps
- I did not verify the most recent human-AI coordination studies (2025–2026), or LLM-based Overcooked or Hanabi agents.
- I did not re-verify the Hanabi challenge, Other-Play, Overcooked-AI, FCP or HSP citations (marked †).

---

## Social dilemmas and mixed-motive games (SSDs, Melting Pot, LOLA and opponent shaping, inequity aversion, reward shaping)

### Takeaway
Mixed-motive MARL has two main threads:
- **Environment and evaluation:** sequential social dilemmas, then Melting Pot 1.0 and 2.0 and the 2023 Melting Pot Contest.
- **Algorithms that make self-interested learners cooperate.** One family modifies rewards (inequity aversion, social influence, gifting). The other is opponent shaping, which runs LOLA, then POLA, M-FOS, Shaper, LOQA, Advantage Alignment (ICLR 2025) and ShapeLLM (ICLR 2026).

The recent trend is toward cheaper, scalable shaping (advantage-based, model-free) and toward applying these ideas to LLM agents.

### Cited Findings
- **Sequential social dilemmas** (Leibo et al., AAMAS 2017†: Gathering and Wolfpack) showed that cooperation or defection emerges depending on resource abundance and network capacity.
- **Inequity aversion** (Hughes et al., NeurIPS 2018†) adds Fehr–Schmidt-style intrinsic reward and improves cooperation in Cleanup and Harvest.
- **Social influence as intrinsic motivation** (Jaques et al., ICML 2019†).
- **Learning to incentivize** (LIO; Yang et al., NeurIPS 2020†).
- **Melting Pot** (Leibo et al., ICML 2021†) evaluates generalization to novel co-players in "focal" versus "background" populations. Melting Pot 2.0 (Agapiou et al., arXiv 2211.13746, v6 October 2023) revises and expands the scenarios and includes baselines. — [arXiv 2211.13746](https://arxiv.org/pdf/2211.13746.pdf)
- **Melting Pot Contest** (Trivedi, Khan, Clifton, Hammond et al., NeurIPS 2024): over 600 participants in more than 100 teams, run on AICrowd. Submissions were ranked by per-capita return in "resident" mode (focal agents are the majority) and "visitor" mode (focal agents are the minority). Several submissions beat established baselines. — [NeurIPS 2024](https://neurips.cc/virtual/2024/poster/97476); [Cooperative AI contest page](https://www.cooperativeai.com/contest/melting-pot-2023)
- **Opponent shaping, foundations:**
  - LOLA (Foerster et al., AAMAS 2018†) differentiates through the opponent's anticipated learning step. It produces tit-for-tat in the iterated prisoner's dilemma (IPD) and introduced the Coin Game.
  - POLA (Zhao et al., NeurIPS 2022†) is a proximal, parameterization-invariant LOLA.
  - M-FOS, Model-Free Opponent Shaping (Lu, Willi, de Witt, Foerster; ICML 2022†), treats shaping as meta-RL over the opponent's learning trajectory.
- **Shaper** (Khan, Willi, Kwan, Tacchetti, Lu, Grefenstette, Rocktäschel, Foerster; AAMAS 2024) collapses M-FOS into a single RNN. "History" covers intra-episode information (enough for TFT-like strategies) and "context" covers inter-episode information about the opponent's learning. It scales shaping to high-dimensional games. — [arXiv 2312.12568](https://arxiv.org/abs/2312.12568)
- **Fung et al., "Analysing the Sample Complexity of Opponent Shaping"** (AAMAS 2024) was found in search results but not read. — [AAMAS 2024 proceedings](https://ifaamas.csc.liv.ac.uk/Proceedings/aamas2024/pdfs/p623.pdf) (I am not sure this PDF is the Fung paper rather than another; verify.)
- **LOQA** (Aghajohari, Duque, Cooijmans, Courville; ICLR 2024) assumes the opponent samples actions in proportion to its Q-function. It avoids differentiating through opponent updates and is reported to be cheaper than POLA and to scale to larger Coin Game grids (that claim comes from a secondary summary). — [ICLR 2024 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/402542c2341e5d2eadc1dd0891275901-Abstract-Conference.html); [arXiv 2405.01035](https://arxiv.org/pdf/2405.01035.pdf)
- **Advantage Alignment Algorithms** (Duque, Aghajohari et al.; ICLR 2025 oral; arXiv June 2024; ICML 2024 workshop version) shape opponents by aligning the agents' advantages, raising the probability of mutually beneficial actions.
  - The authors show that LOLA and LOQA implicitly perform advantage alignment.
  - The method is computationally cheaper and extends to continuous actions.
  - It reports state-of-the-art cooperation and robustness to exploitation across social dilemmas.
  - Proximal Advantage Alignment performs strongly on Melting Pot Commons Harvest Open. — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5185aa776fd64ae3b4c6dae1af1066b1-Abstract-Conference.html); [arXiv 2406.14662](https://arxiv.org/pdf/2406.14662.pdf)
- **ShapeLLM, "Opponent Shaping in LLM Agents"** (Garcia Segura, Hailes, Musolesi; arXiv 2510.08255, October 2025; ICLR 2026 poster) is model-free opponent shaping for transformer agents. History and the opponent's learning context are encoded in natural-language prompts. LLM shapers steer opponents to exploitable equilibria in IPD, Matching Pennies and Chicken, and improve welfare in Stag Hunt and cooperative IPD. — [arXiv](https://arxiv.org/abs/2510.08255v1); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10006565)
- **GovSim, "Cooperate or Collapse"** (Piatti et al., NeurIPS 2024) puts LLM agents in common-pool resource games (fishery, pasture, pollution).
  - Only the strongest models sustain the resource, and the best survival rate was below 54%.
  - Communication cuts overuse by 21%.
  - "Universalization" reasoning improves sustainability.
  - A greedy newcomer can collapse cooperation.
  - Code: github.com/giorgiopiatti/GovSim. — [arXiv 2404.16698](https://arxiv.org/abs/2404.16698); [NeurIPS 2024](https://neurips.cc/virtual/2024/99392)

### Inferences
- Opponent shaping has moved from expensive higher-order gradients (LOLA) to cheap advantage-based updates (Advantage Alignment). Combined with JAX environments (JaxMARL Coin Game/STORM, or the Pax library from FLAIR†), small-scale replication and extension is realistic for a class project.
- The open question is whether shaping methods are robust against varied co-players (Melting Pot-style generalization) and whether they amount to "exploitation" or "cooperation". ShapeLLM shows both outcomes are possible.

### Gaps
- I did not verify the winning methods of the Melting Pot 2023 contest.
- I did not check for 2025–2026 follow-ups to Advantage Alignment, or for any Melting Pot 3.0. An arXiv 2602.11829 entry appeared in search results but was not inspected.
- I did not verify the existence or details of the Pax library or the 2025 MoralSim/SanctSim follow-ups to GovSim (mentioned only in a blog).

---

## Emergent communication (DIAL/RIAL, Lewis signaling games, surveys)

### Takeaway
Emergent communication began in about 2016–2017 with differentiable and RL-trained channels between agents (DIAL/RIAL) and referential or Lewis signaling games. The field then moved to measurement problems (compositionality, whether messages are actually used) and to applications. Recent surveys (2024) catalogue the field and its gaps. Lewis games are cheap to run and remain good class-project testbeds.

### Cited Findings
- **Foerster et al., "Learning to Communicate with Deep Multi-Agent RL"** (NeurIPS 2016†; just before 2017, but foundational). It introduced RIAL (messages as RL actions) and DIAL (gradients passed through the channel during centralized training).
- **Early referential games:**
  - Lazaridou, Peysakhovich, Baroni, "Multi-Agent Cooperation and the Emergence of (Natural) Language" (ICLR 2017†).
  - Havrylov & Titov (NeurIPS 2017†).
  - Kottur et al., "Natural Language Does Not Emerge 'Naturally' in Multi-Agent Dialog" (EMNLP 2017†).
- **Measurement.** Lowe et al., "On the Pitfalls of Measuring Emergent Communication" (AAMAS 2019†). Chaabouni et al., "Compositionality and Generalization in Emergent Languages" (ACL 2020†).
- **Lazaridou & Baroni, "Emergent Multi-Agent Communication in the Deep Learning Era"** (arXiv 2020†) is the standard survey.
- **Boldt & Mortensen, "A Review of the Applications of Deep Learning-Based Emergent Communication"** (TMLR 2024; arXiv 2407.03302) reviews applications across ML, NLP, linguistics and cognitive science and gives near-term research recommendations. It defines emergent communication as agent-based, usually RL-based, with a communication channel and deep learning. — [arXiv 2407.03302](https://arxiv.org/abs/2407.03302v1); [TMLR listing](https://mlanthology.org/tmlr/2024/boldt2024tmlr-review). The exact TMLR publication month was inconsistent in the search results.
- **"Emergent Language: A Survey and Taxonomy"** (arXiv 2409.02645, 2024) reviews 181 publications, with a taxonomy, an analysis of evaluation methods and a list of research gaps. Authors and venue not verified. — [arXiv 2409.02645](https://arxiv.org/abs/2409.02645)
- **Communication and cooperation in LLM agents.** In GovSim, communication reduced resource overuse by 21%. — [arXiv 2404.16698](https://arxiv.org/abs/2404.16698)

### Inferences
- Lewis or referential games with Gumbel-softmax or REINFORCE channels (for example via the EGG library from FAIR†) train in minutes on a laptop. That makes them ideal for controlled studies of compositionality, population effects or channel noise.
- An emerging open area: does communication help zero-shot coordination, or do emergent protocols act like arbitrary conventions that break in cross-play? This connects the communication and ZSC literatures. Other-Play's symmetry argument applies directly to message permutations.

### Gaps
- I did not verify 2025–2026 emergent-communication papers (for example LLM-grounded emergent languages or communication in Melting Pot). The search surfaced none with verifiable venues.
- I did not re-verify the classic emergent-communication citations (marked †).

---

## Open problems (2024–2026) and feasible small-compute project ideas

### Takeaway
The open problems that recur across recent sources are:
1. Benchmarks that genuinely require reasoning about partners (SMACv2, Tessera et al. 2025).
2. Generalization to novel partners and environments (OGC, Cross-Environment Cooperation, ROTATE, Melting Pot).
3. Scalable, robust opponent shaping that does not become exploitation (Advantage Alignment, ShapeLLM).
4. Multi-agent risks from LLM agents, namely miscoordination, conflict and collusion (Hammond et al. 2025, GovSim).

JAX environments make 3-week, single-GPU projects on these questions feasible.

### Cited Findings
- **Multi-Agent Risks from Advanced AI** (Hammond et al., about 40 authors; Cooperative AI Foundation Technical Report #1, arXiv 2502.14143, February 2025) gives a taxonomy of three failure modes (miscoordination, conflict, collusion) and seven risk factors, such as information asymmetries and network effects. It states that evaluation is "only the first step" and that mitigation needs new technical advances. — [arXiv 2502.14143](https://arxiv.org/abs/2502.14143); [CAIF announcement](https://www.cooperativeai.com/post/new-report-multi-agent-risks-from-advanced-ai)
- **Open Problems in Cooperative AI** (Dafoe et al., arXiv 2020†) is the foundational agenda, framing the field as improving joint welfare. — [GovAI](https://www.governance.ai/analysis/open-problems-in-cooperative-ai)
- **Benchmark validity.** Many cooperative benchmarks reward conventions rather than memory-based reasoning about partners. — [Tessera et al. 2025](https://arxiv.org/abs/2507.18333); [SMACv2](https://arxiv.org/abs/2212.07489v2)
- **Generalization.** Environment diversity beats partner diversity for ZSC. — [Jha et al. ICML 2025](https://proceedings.mlr.press/v267/jha25b.html). Current UED methods struggle with combined layout and partner generalization. — [OGC](https://arxiv.org/abs/2406.17949v2)
- **LLM societies.** Cooperation is fragile: survival is below 54% in GovSim, and a greedy newcomer can collapse it. — [GovSim](https://arxiv.org/abs/2404.16698)
- **Tooling.** JaxMARL gives large speedups and includes Overcooked, Hanabi, MPE, SMAX, Coin Game and STORM. — [JaxMARL](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5aee125f052c90e326dcf6f380df94f6-Abstract.html)

### Inferences: concrete project ideas (2 people, about 3 weeks, laptop or single GPU)
Each idea lists the testbed, the core experiment and the risk. All are my own proposals derived from the sources above, not taken from any single paper.

1. **"Does this benchmark need memory or partners?" audit** (follows SMACv2 and Tessera et al. 2025).
   - Testbed: JaxMARL MPE, SMAX and Overcooked layouts.
   - Experiment: train MAPPO with (a) full recurrent observations, (b) memoryless policies and (c) open-loop timestep-only policies. Then test with partner swaps (pairing agents from different seeds).
   - Deliverable: a table showing which tasks are "convention-solvable".
   - Low risk, and it is mainly an evaluation contribution.
2. **Environment diversity vs. partner diversity for ZSC, at small scale** (follows Jha et al. 2025 and FCP).
   - Testbed: JaxMARL Overcooked, or a procedurally generated toy coordination grid.
   - Experiment: vary the number of training layouts (1 to N) against the population size (1 to M). Measure cross-play with held-out self-play partners on held-out layouts.
   - Medium risk, because Overcooked training is cheap in JAX.
3. **Other-Play for emergent communication.**
   - Testbed: a Lewis signaling game, or a referential game with symbols (EGG or hand-written PyTorch).
   - Experiment: show that independently trained sender-receiver pairs fail in cross-play, because the protocols differ by symbol permutation. Then apply Other-Play-style random symbol permutations during training and measure cross-play and compositionality (topographic similarity).
   - Low compute; a clear tie between theory (symmetries) and experiment.
4. **Replicate and stress-test Advantage Alignment.**
   - Testbed: IPD and Coin Game (JaxMARL or a simple PyTorch implementation).
   - Experiment: compare Advantage Alignment, LOQA-style shaping, naive PPO and a LOLA baseline. Evaluate against a range of co-players (always-defect, TFT, naive learners, other shapers) to separate "cooperation" from "exploitation". Report the welfare–exploitability trade-off.
   - Medium risk: reproducing shaping results can be finicky.
5. **Reward shaping for cooperation: inequity aversion vs. social influence vs. gifting** in a small common-pool resource game.
   - Testbed: a JAX Harvest/Cleanup-like grid, or a JaxMARL STORM matrix game.
   - Experiment: measure collective return, equality (Gini) and sustainability, plus robustness to one selfish "visitor" (the Melting Pot visitor-mode idea).
6. **Credit assignment ablation: VDN vs. QMIX vs. MAPPO vs. IPPO** on LBF or RWARE.
   - Experiment: control coordination difficulty (for example LBF levels that require k agents to load a food item) and show when value factorization helps versus centralized critics.
   - Low risk and quick to run; a good baseline-heavy project.
7. **(Optional, LLM-flavoured) GovSim-lite.**
   - Testbed: small open-weight LLMs on a laptop, or API models, in a repeated common-pool game.
   - Experiment: test whether a short "universalization" prompt or a sanctioning mechanism stabilises cooperation against a greedy newcomer.
   - Note: this is not RL unless combined with fine-tuning, so check that it fits the course's scope.

### Gaps
- I could not verify a canonical 2026 survey of cooperative MARL. No 2026 papers were verified except ShapeLLM (ICLR 2026) and ROTATE's NeurIPS listing.
- Compute estimates for the project ideas are judgement calls, not measured. JaxMARL's reported speedups suggest that ideas 1, 2 and 6 run in hours on one GPU, but this was not tested.
