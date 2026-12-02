# Heads-up Truco (Mineiro / Paulista), one hand

| File | What it is |
|---|---|
| `engine.py` | Rules engine (both variants; every regional rule choice is in the docstring). 9 fixed actions, for RL. |
| `count_infosets.py` | Exact infoset count via a lossless strength-class abstraction + memoised public-tree walk. |
| `solver.py` | Reference vector-form public-tree CFR+ with exact best response (Python, reduced decks). |
| `truco_cfr.cpp` | Compiled port of `solver.py` (OpenMP) for the full game. `cfr.sbatch` runs it on ORCD. |
| `openspiel_truco.py` | The raw (unabstracted) engine as an OpenSpiel game, for independent checks. |
| `test_truco.py`, `test_solver.py` | Rule scenarios; counter vs brute force; solver vs counter and vs OpenSpiel. |

## Sizes (exact)
| One hand, heads-up | infosets | infoset-actions | public decision nodes |
|---|---|---|---|
| Mineiro, face-down off | 325,405,529 | 449,372,861 | 29,227,807 |
| Mineiro, face-down on | 1,027,273,315 | 2,305,276,944 | 36,455,784 |
| Paulista (10 viras), face-down off | 2,013,326,900 | 2,791,136,260 | 195,795,800 |

## Verification
- Counter = brute-force enumeration through the engine on 3 reduced decks (both face-down settings).
- Solver tree counts = counter; C++ index reproduces the full-game counts.
- OpenSpiel's best response on the raw game gives exactly our exploitability and value.
- C++ = Python on the uniform strategy (exact) and along CFR+ trajectories (up to rounding:
  regret matching+ has a discontinuity at all-zero regrets, so tied actions make runs drift slightly).

## Build (mac; the Command Line Tools' own libc++ headers are incomplete on this machine)
```bash
SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk
clang++ -O3 -std=c++17 -isysroot $SDK -nostdinc++ -isystem $SDK/usr/include/c++/v1 -o truco_cfr truco_cfr.cpp
```
On ORCD: `g++ -O3 -march=native -fopenmp -std=c++17 -o truco_cfr truco_cfr.cpp` (done by `cfr.sbatch`).
