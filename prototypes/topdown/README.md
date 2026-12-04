# Top-down joint simulation prototype

A quick test of whether a **team-totals-first, then allocate-to-players** simulator can match the 20-model
play engine (`nflsim/`) on joint calibration of team and player outcomes, without market inputs. It is
deliberately crude: about 750 lines, no play engine, no ridge, no player plus-minus, and it runs in minutes.

Verdict: **it has legs.** On the same 107 games as the October review, it ties the runtime on team points
and slightly beats it on the joint measures. Over 995 games (2023 to 2026 week 12), most marginals are
calibrated. Its remaining misses trace to two specific, fixable choices. Scoring the model against its own
draws also shows that part of what `joint_outcomes` reports as dependence error, for both simulators, is
the metric itself.

## How it works

Everything is pregame: only games before the game's week are used, and fitted constants come from earlier
seasons.

1. **Team means** (`estimates.py`). For each of 11 team stats (pass attempts, completions, pass yards, pass
   TDs, INTs, sacks, targets, rush attempts, rush yards, rush TDs, points):
   - a shrunk, recency-weighted offense × opponent-defense × home ratio model;
   - fed into a linear regression with both teams' shrunk EPA/play, success rate and EPA/dropback, fit on
     earlier seasons.

   Points RMSE is 9.1–9.6 by season (the market's error is about 9.15; the raw SD is 9.8–10.0).
2. **Team totals from analogs** (`sim.py`). Each simulation picks one of the 250 past games whose predicted
   margin and total are closest. It takes that game's realized/predicted ratio for every stat, for both
   teams at once, and multiplies this game's means by those ratios. This is the crudest possible copula: the
   dependence between stats and between the two teams is copied whole from a real game, and it includes the
   model's own mean error.
3. **QB1** takes the analog game's starter share of dropbacks, so injuries, benchings and garbage time come
   along.
4. **Players.**
   - Targets and carries go to the slotted players (QB1, RB1–3, WR1–4, TE1–3, plus an "other" bucket) by
     Dirichlet-multinomial draws around each player's pregame share. Shares are recency-weighted over the
     player's past active games on any team, so role is kept apart from efficiency.
   - Completions are drawn among the targets without replacement, weighted by catch rate. TDs are drawn among
     completions and carries, weighted by TD rate.
   - Team yards are split over receptions and carries by gamma draws scaled by each player's yards per catch
     and per carry.
   - Player stats always add up to the team's.

Slots use the repo's eligibility rule: active on the weekly roster, not listed Out, QB1 from the schedule.
Ranking differs slightly: RBs by carry share, WRs and TEs by *total* target share (the bundle uses
medium-depth share).

## Running it

```bash
# nflverse release files in one folder: pbp_<y>.parquet, roster_<y>.parquet, inj_<y>.parquet, games.csv
python prototypes/topdown/sim.py --data <dir> --season 2026 --weeks 1-7 --sims 1000 --output <run dir>
python prototypes/topdown/score.py --data <dir> --run td=<run dir> --output <score dir>
```

`sim.py` writes the run-folder layout that `nflsim.sim.joint_outcomes` reads (`raw_games/*_players.csv`,
`raw_games/*.csv`, `backtest_2025_results.csv`), so a strictly paired comparison against a bundle run is:

```bash
python -m nflsim.sim.joint_outcomes --season 2026 --run topdown=<run dir> --run runtime=<bundle run dir>
```

`score.py` calls the same functions without modification. It reads play-by-play from parquet and pools
several seasons. `--perfect 2` adds the perfect-model correction described below (`real_gap`), and `--season`
covers run folders without `constants.json` (play-engine runs).

Other options and tools:

| | What it does |
|---|---|
| `sim.py --allocation slot` | Per-slot share concentrations and yards noise fit on training seasons (`calibrate.py`); the default `pooled` is round 1 |
| `sim.py --team-layer copula\|factor` | Gaussian copula (full, or `--factors` low-rank) on the nearby games' marginals, in place of copying one game (`team_layer.py`) |
| `sim.py --scale alpha_targets=2` | Multiplies a fitted constant, for sensitivity tests |
| `reallocate.py` | Another run's team totals and scores (for example a play-engine run) with this player allocation |
| `mix.py` | Weighted mixtures of two runs' simulations, slots matched by player id |

`TESTING_LOCALLY.md` lists what to run with the play engine.

## Results

All scores come from `nflsim.sim.joint_outcomes`. Dispersion is 12·var(PIT): 1 is calibrated, below 1 the
sims are too wide. Full tables are in `results/`.

### Same games as the review: 2026 weeks 1–7 (107 games)

| | Top-down prototype (1,000 sims) | Runtime `c4f9e2` (review, 200 sims) |
|---|---|---|
| Team points CRPS | 5.39 | 5.29 |
| Mean absolute log dispersion | 0.057 | 0.062 |
| Mean absolute correlation gap | 0.055 | 0.065 |
| RB1 rushing attempts dispersion | 0.88 | 0.83 |
| QB1 pass TDs × WR1 TDs, sim vs observed | 0.42 vs 0.31 | 0.44 vs 0.26 |

The runtime numbers are copied from `docs/2026-10-model-review.md`, not paired. The two use different slot
rankings, sim counts and 2026 data snapshots. A perfect model scores about 0.05 / 0.06 on these two summary
measures at this sample size (see the next section), so at 107 games both simulators sit at the noise floor.

### Pooled 2023–2026 week 12 (995 games, 1,000 sims each)

| Season | Games | Points CRPS | Mean \|log dispersion\| | Mean \|corr gap\| |
|---|---|---|---|---|
| 2023 | 272 | 5.40 | 0.073 | 0.069 |
| 2024 | 272 | 5.15 | 0.069 | 0.046 |
| 2025 | 272 | 5.41 | 0.070 | 0.069 |
| 2026 (w1–12) | 179 | 5.41 | 0.052 | 0.057 |
| **Pooled** | **995** | **5.34** | **0.058** | **0.052** |

Marginals, pooled (SE about 0.02):

- **Calibrated (0.96–1.06):** team points, win, team rush attempts and yards; QB1 attempts, completions,
  yards, TDs, INTs and sacks; RB1 rush yards, rush TDs and receiving yards; WR1 TDs.
- **Too wide:** receiver volume. WR1 / WR2 / TE1 receptions 0.90 / 0.87 / 0.88, TE1 yards 0.84, RB1
  receptions 0.91, RB1 attempts 0.92.
- **Too narrow:** QB1 rushing yards 1.13.
- **Biases are small:** QB1 passing yards −2.3 on 225, WR1 yards −6.7 on 63, team points −0.2.

### Part of the dependence "error" is the metric

`joint_outcomes` compares the sims' *within-game rank correlation* with the *cross-game correlation of
randomized-PIT normal scores*. For discrete, tie-heavy stats these differ even for a correct model. To
measure that, each model was scored against its own draws: one simulation per game stands in for the real
outcome (`results/perfect_model_check_2023-2026.csv`). Over 995 games a perfect model still shows:

- QB1 pass TDs × WR1 TDs: +0.10
- team rush attempts × win: +0.11
- QB1 pass attempts × win: −0.06
- QB1 INTs × win: −0.06

At 107 games it scores a mean absolute gap of about 0.06 and a mean absolute log dispersion of about 0.05.

Comparing the real observed correlation with the perfect-model observed correlation (same estimator on both
sides) gives the real gap (`results/dependence_adjusted_2023-2026.csv`):

- **QB1 pass TDs × WR1 TDs is not over-correlated** (real gap −0.01). The review's open item #4 is a metric
  artifact, and it probably is for the runtime too.
- **Real and consistent:** an offense's stats co-move more in reality than in the sim. QB yards × WR1/WR2/TE1
  yards are low by 0.05–0.07; WR1 × WR2 and WR1 × TE1 are too negative by 0.065; QB yards × points and
  RB1 TDs × points are low by about 0.06.
- **Opponent pairs and team points × opponent points:** within 0.03.

### What causes the remaining misses

- **Too much allocation noise, not a missing link.** In real 2023–25 games, WR1 and TE1 target and yards
  shares are uncorrelated with the team's passing residual (|r| ≤ 0.03). So drawing shares independently of
  the team totals is right; the noise is simply too large. Re-running 2025 with tighter concentrations
  (targets α×4, carries α×2, half the per-catch yards noise):
  - receiver dispersions move to 0.99–1.00;
  - QB yds × WR1 yds goes from 0.38 to 0.45 (observed 0.41);
  - WR1 × WR2 goes from −0.07 to −0.01 (observed 0.04);
  - mean |log dispersion| goes from 0.070 to 0.040, mean |corr gap| from 0.069 to 0.056;
  - CRPS is unchanged or slightly better.

  That variant was tuned on the season it is scored on, so it is a diagnosis, not a result
  (`results/sensitivity_2025_*`). The cause is likely that one Dirichlet α for all players is fit by
  likelihood dominated by noisy depth players (WR4, TE3, RB3). Top players' shares are more stable.
- **Not talent uncertainty, for single games.** An earlier draft of this section blamed the missing
  per-simulation talent draw. That was wrong for single-game simulations: each analog residual is measured
  against pregame means, so it already includes the model's mean error and its correlation across stats. An
  extra talent draw would count that variance twice. Talent draws matter for multi-game (season) simulations,
  and for parametric team layers whose residuals leave mean error out.

## Caveats

- Team-vs-team dependence is copied from history by the analog draw, so opponent and points pairs being
  calibrated proves little. The real test is the player marginals and the player-vs-player and
  player-vs-team pairs, which come from the share layer.
- Like the bundle's backtests, it uses game-day active status and the actual starting QB.
- There is no in-game engine: no drive or play outputs, no live or what-if game states. Analogs also cannot
  extrapolate to contexts history lacks (rule changes such as the 2025 kickoff enter only as they show up in
  recent games).
- Means are crude: no opponent adjustment, no player-value or weather inputs.

## Round 2: generative variants, 995 games

Four variants over the same 995 games, 1,000 sims each, scored with `score.py --perfect 2`. The mean real gap
is the mean |perfect-model observed − observed| over the 21 pairs, so artifacts of the metric are netted out.
Tables are in `results/variants/`.

| Variant | Team layer | Allocation | Points CRPS | Mean \|log dispersion\| | Mean \|real gap\| |
|---|---|---|---|---|---|
| A (round 1) | analog | pooled | 5.338 | 0.058 | 0.043 |
| **B** | analog | **per slot** | 5.346 | **0.043** | **0.030** |
| C | Gaussian copula, full | per slot | 5.351 | 0.045 | 0.038 |
| D | 3-factor model | per slot | 5.344 | 0.046 | 0.073 |

**B: per-slot allocation (#1, reduced) holds up out of sample.** Fit on training seasons only:
- **Concentrations** (method of moments, `calibrate.py`): top receivers get about twice the pooled value.
  For example 2026 uses WR1 67, TE1 55, RB1 60 against a pooled 32, while RB1/RB2 carries stay near 11.
- **Receiver dispersions:**

  | | WR1 rec | WR1 yds | TE1 rec | TE1 yds | RB1 rec | WR2 rec |
  |---|---|---|---|---|---|---|
  | A | 0.90 | 0.92 | 0.88 | 0.84 | 0.91 | 0.87 |
  | B | 0.97 | 0.98 | 0.96 | 0.89 | 0.98 | 0.92 |

- **Dependence:** QB yards × WR1 yards real gap goes from −0.072 to −0.031. QB × TE1 goes from −0.056 to
  −0.027, and WR1 × TE1 from −0.068 to −0.039.
- **Per-catch yards noise** was already right: given actual catches, shape 1.3 calibrates WR and TE yards.
  The excess spread came from targets.
- **Two misses remain:**
  - RB1 rush yards are a little wider (0.99 to 0.93). One carry-yards shape is shared with QBs, whose runs
    (scrambles mixed with kneel-downs that lose yards) cannot be fit by a gamma split, so QB1 rushing yards stay
    too narrow (1.13) at any shape.
  - RB1 attempts stay at 0.91.
- **On the review's 107 games, A and B tie** (0.057 vs 0.056 dispersion). At that sample size, a
  perfect model scores about the same.

**C and D: a parametric team layer does not beat copying real games (#2, #5).**
- C keeps the same per-stat marginals but swaps "copy one game" for a Gaussian copula fit on all training
  games. It fixes rush attempts × win (+0.064 to −0.036) but breaks:
  - RB1 TDs × points (−0.10);
  - QB attempts × team rushes (−0.09);
  - INTs × win (+0.05).

  The tail and context dependence that whole games carry is lost.
- D's 3 factors explain 48% of the correlation and invent structure that isn't there:
  - the two teams' points correlate at −0.17 in the sims (observed ≈ 0);
  - team rushes × opponent points are off by −0.24;
  - RB1 TDs × points are off by −0.18.

  A low-rank latent-factor team model is the wrong base.

**What this means for the generative options:**
- A full hierarchical Bayesian model (#1) is worth building for the player layer: roles, concentrations and
  efficiency.
- Its team layer should stay nonparametric (analogs) or condition its dependence on game context. A global
  Gaussian or low-rank structure loses to copying real games at this data size.

Not tested here:
- the drive model (#3) and sequence model (#4): CPU only, and they mainly matter for live or in-game states;
- deep generative models of the box score (#6): too little data;
- mixing with the play engine (#7): needs the engine's runs.

## Next steps

See `TESTING_LOCALLY.md` for the tests that need the play engine. Here:

1. A carry-yards model per position, with QB runs as scrambles, designed runs and kneel-downs.
2. Concentration as a function of the pregame share itself rather than the slot label.
3. Context-conditioned analogs (pass rate, pace, weather) and K tuned on training seasons.
