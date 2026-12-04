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

## Round 2: a learned per-team-game latent effect

`model.py --latent 8` adds a variational random effect: 8 numbers per team-game, fed to every event as the
offense's and the defense's latent.
- **Training:** a bidirectional GRU encoder infers each team's latent from the whole game (KL to N(0, I), weight
  annealed to 1 over 5 epochs; the best epoch is chosen by the full ELBO).
- **Simulation:** both teams' latents are drawn from the prior, once per game (`simulate.py` does this whenever
  the model has one).

**Training:** validation loss per event falls from 6.730 to 6.660, at about 2.5 nats of latent information per
team-game. Nearly all of the gain is in one head: whether QB1 threw (0.26 → 0.07). The latent learned "did the
starter play the whole game". Type, target and clock losses barely move, and yards not at all.

**Results (same 451 games):**

| | Points CRPS | Spread CRPS | Total CRPS | Mean \|log dispersion\| | Mean \|real gap\| | All outcomes CRPS vs B |
|---|---|---|---|---|---|---|
| B | 5.426 | 7.464 | 7.794 | **0.044** | 0.044 | — |
| Sequence | 5.402 | 7.397 | **7.793** | 0.094 | **0.038** | +1.52% ± 0.65% |
| Sequence + latent | **5.401** | **7.353** | 7.834 | 0.088 | 0.039 | +1.84% ± 0.69% |

A no-skill spread forecast scores 7.883: every game N(+1.7, 14.2), fit on 2015–24.

- **Spread:** the latent model's spread CRPS beats B by 0.111 ± 0.082 (95%, paired by game). That is the one
  clear win for the sequence approach. Its mean margins are closer to the results (RMSE 13.06 vs B's 13.24), even
  though its margin distributions are narrower (SD 12.4 vs 13.6).
- **Width is unchanged:**
  - within-matchup SD of team pass attempts: 7.1 with the latent, 7.2 without;
  - dispersion on receptions and passing volume: still 1.10–1.19;
  - overall the latent is +0.31% ± 0.19% worse than the plain sequence model.
- **In-sample check:** simulating 2019, a training season, is just as narrow (`results/insample2019_*`, mean
  |log dispersion| 0.129, 80% coverage 70–75%). So the narrowness is not an out-of-sample effect. Even on games it
  was trained on, the model produces games that vary less than real ones.

**Why:** fitting play by play rewards getting each play right given the true history. The game-level
persistence that makes real games vary (a pass-heavy day, a hot receiver) is worth little log loss per play, so
the GRU learns only a weak reaction to history. Free-running games then look like near-independent plays around
the pregame means. The latent had a channel for that persistence, but under the ELBO's KL cost it spent its
capacity on the one large effect (QB identity) and ignored the small, spread-out ones.

## Verdict

- **What it is good at:**
  - centering: spread CRPS beats B, with closer mean margins and player means;
  - in-game dependence: QB × receivers and rushing × score come out right with nothing added by hand.
- **Where it loses:** width. Neither pregame context noise nor a learned latent fixes it. This is structural to
  per-play likelihood training at this data size (about 2,900 training games), not a tuning problem.

**Options, in order of value for the cost:**
1. **Use it as a team-layer centering signal, not a full simulator.** Its mean margin and total per game can
   replace or average with B's pregame means. B's analog residuals then supply the width. This keeps the
   sequence model's spread advantage and B's calibration.
2. **Explicit game effects with calibrated variance.** Draw per-game offsets for pass/run choice, target logits
   and yards logits, sized by method of moments so game-level variance matches the data, as the repo's GLMM and
   `../topdown/calibrate.py` do. This works, but it rebuilds the play engine's design and gives up what was new
   here: learning the dependence instead of specifying it.
3. **Sequence-level training.** Fine-tune on whole simulated games against game-level targets (for example a
   CRPS or moment-matching loss on box-score totals). This is the principled fix for the width. It is a research
   project, not a quick test.

Smaller fixes, if it is pursued: two-point tries and a season-specific XP rate (points run about 1 low),
timeouts and the two-minute warning in the state, and training through 2024 before testing 2026.
