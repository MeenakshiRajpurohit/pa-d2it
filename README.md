# Result tables

Machine-readable versions of the tables in [`../../RESULTS.md`](../../RESULTS.md).

| file | contents |
|---|---|
| `phase2_ladder.csv` | the seven-arm ladder — Table 1 |
| `phase2_win_rates.csv` | per-image win rates, importance vs entropy, 500 crops × 3 seeds |
| `phase2_signals_compared.csv` | all five signals with importance as reference |
| `phase3_generation.csv` | allocation and sharpness measured on generated images |

Error columns are ε-MSE; **lower is better**. The seed-to-seed noise floor for
Phase 2 is **0.00015** — any difference below roughly 3× that is not
distinguishable from run-to-run variation.

Empty cells are genuinely not applicable: the homogeneous arms have no
coarse/fine split to compute recall over, and importance has no win rate against
itself.
