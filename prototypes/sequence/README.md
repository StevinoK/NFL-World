# Autoregressive play-sequence prototype

This is a test of whether a single learned model of the whole play sequence can give joint ranges of outcomes
as good as the top-down prototype's variant B (`../topdown`). It uses no market inputs.

## What it is

One GRU (1.4M parameters) reads each game's events in order, with both offenses interleaved. An event is any
snap that matters for the box score: run, scramble, kneel, dropback (pass or sack), spike, accepted no-play
penalty, punt or field goal.

**Inputs at each event:**
- **Offense pregame context:**
  - 11 team-stat means relative to the league;
  - 6 EPA strength terms;
  - 7 role rates and a present flag for each of the 11 slots (QB1, RB1–3, WR1–4, TE1–3).
- **Defense team context:** 17 numbers, no player slots.
- **State at the snap:**
  - home flag, down, distance and yardline;
  - game clock and half clock;
  - half and OT flags;
  - score margin.
- **The previous event:**
  - type, who, result, yards and clock used;
  - whether the offense is the same.
- **The GRU's hidden state,** which summarizes everything earlier in the game.

The pregame context comes from the top-down estimates, computed from games before each week.

**Outputs, each drawn given the ones before it:**
1. type;
2. who (slot, other or none);
3. whether QB1 threw;
4. result;
5. yards, censored at the goal line, so a TD means "gained at least the yardline";
6. clock used, in 4-second bins.

Training was on 2013–2023 and validation on 2024 (best epoch kept). Validation log loss per event: 6.73.

**Simulation** (`simulate.py`) draws whole games, 1,000 per matchup, all of a week at once. Fixed rules handle:
- downs and distance, scores and possession changes;
- kickoffs (last season's empirical starting spots and return-TD rate);
- extra points at a flat 94%, with no two-point tries;
- missed-field-goal and punt spots, safeties;
- halftime and overtime.

Masks keep draws legal: absent slots cannot get the ball, the result must fit the type, and gains cannot pass the
goal line. A rearranged copy of the network (`Fast`) turns first-layer weights into lookup tables, which makes
sampling about 10× faster. One week of 1,000 simulations takes about 60 s on 4 CPU threads.

```
python build.py    --data <nflverse parquet dir> --output <seq dir>
python model.py    --data <seq dir> --output <model dir> --epochs 15
python simulate.py --data <seq dir> --model <model dir> --season 2025 --weeks 1-18 --output <run dir>
```

Runs use the `joint_outcomes` layout. They are scored with `../topdown/score.py --perfect 2` and compared with
`../topdown/compare.py`.

## Results: 2025 + 2026 weeks 1–12 (451 games), against B on the same games

| | Points CRPS | Mean \|log dispersion\| | Mean \|real gap\| (dependence net of metric artifacts) |
|---|---|---|---|
| B (top-down, slot allocation) | 5.426 | **0.044** | 0.044 |
| Sequence model | **5.402** | 0.094 | **0.038** |
| Hybrid (sequence team totals, B's player split) | 5.402 | 0.069 | 0.058 |

Paired CRPS over all outcomes: the sequence model is **+1.5% ± 0.7% worse** than B, and the hybrid is −0.06% ± 0.29%
(a tie). Source tables are in `results/`.

**What it gets right:**
- **Means.** Plays per game: 144 vs about 148 in real games. OT 5%. Its mean receiving yards for WR1/WR2 and RB1
  rushing are closer to real than B's (WR1: 60.1 vs real 61.2; B 56.2).
- **Points and win.** Points CRPS is slightly better than B (−0.025 ± 0.058, not significant), and win is level.
  Points run about one point low (21.9 vs 23.0): no two-point tries, flat XP rate.
- **Most of the player dependence.** Its real gaps are smaller than B's on:
  - QB1 pass yards × WR2/TE1 receiving yards;
  - QB1 pass yards × RB1 rush yards;
  - RB1 rushing × points and win.

  These are the pairs where B has to add dependence by hand. Here they come out of the play sequence.
- **Home/away points correlation** is +0.02 to +0.04, close to the observed +0.02.

**What it gets wrong:**
- **Marginals are too narrow almost everywhere.**
  - Dispersion is 1.10–1.20 on QB1 attempts, completions and yards, WR1/WR2/TE1 receptions and RB1 rush yards.
  - 80% intervals cover only 70–76%.
  - That is where all of its CRPS loss comes from.
- **Game-script pairs are overstated.**
  - Pass attempts × win: −0.30 simulated vs −0.15 observed, real gap −0.09.
  - Sacks × pass yards: real gap −0.11.

**Context noise does not fix the width** (`results/context_noise_2024.csv`, on 2024, which is not a test season).
Each simulation perturbed both teams' pregame inputs by up to 1 SD of each feature:
- dispersion moved only from about 1.15 to about 1.11 on passing;
- points CRPS got worse.

The network barely responds to its pregame inputs. The missing width is game-level variation the model never
learned to generate: in each game it draws plays whose spread around the pregame means is too small.

**The hybrid doesn't help.** Re-splitting the sequence model's team totals with B's allocation ties B overall.
It is worse on QB × receiver pairs, because B's split is independent of the sequence's actual plays. The
sequence model's team layer and B's analog team layer are about equally good. Neither one's player layer
improves the other.

## Verdict

The approach has legs, but this version is not ready to replace B:
- It learns means and most of the in-game dependence (QB × receivers, rushing × score) with nothing added by
  hand.
- It loses on marginal width, by about 1.5% CRPS.

The fix most likely to work is a **per-team-game latent effect learned in training**: a random effect, as in the
repo's GLMM, entered as an extra input the model can't see in advance. At simulation, draw it from its fitted
distribution, once per game. That gives the model a channel for "this was a big passing day" that persists
across plays. Teacher-forced training on about 2,900 games evidently doesn't build that persistence into the
GRU state on its own.

Second-order fixes:
- two-point tries and a season-specific XP rate (the −1 point bias);
- timeouts and the two-minute warning in the state (game-script pairs);
- training through 2024 before testing 2026 (this model stopped at 2023, while B's 2026 runs use 2025).
