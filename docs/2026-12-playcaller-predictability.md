# Play-caller predictability, December 2026

Two questions: who calls what in named situations, and whether a pass or run works better when the defense can't
be sure which is coming. The data is nflverse play-by-play for the 2016 regular season through 2026 week 14
(367,809 calls), with personnel and formation from nflverse participation data (2016-2025), play-action, RPO and
sneak flags from FTN charting (2022 onward), and play-callers from Sam Hoppen's public list
(`github.com/samhoppen/NFL_public`, `data/all_playcallers.csv`). Scripts are in
`docs/analysis/2026-12-predictability/`: run `prep.py`, `model.py`, `situations.py`, `efficiency.py` and
`export.py` in that order, with `PBP_DIR`, `EXT_DIR` and `OUT_DIR` set. An interactive version of every table
below is in the private dashboard linked from the session.

## Method in brief

- A call is a dropback (including sacks and scrambles) or a designed run. Plays wiped out by a penalty count.
  Kneels, spikes and two-point tries don't.
- Three pass-probability models, gradient-boosted trees, each scored leave-one-season-out:
  - **Game state**: down, distance, field position, clock, score, win probability, timeouts, home team, spread
    and total.
  - **Before the huddle** adds the offense's pass rate over expected in earlier games this season, the
    play-caller's previous season, and the last two calls and result on this drive.
  - **At the snap** adds shotgun, no-huddle, personnel counts and formation.
- **Adjusted EPA and success** are the result minus a game-state model's prediction for that call, then
  de-meaned within each offense-season and defense-season for each call type. That removes the situation
  (3rd-and-1 runs don't look good just for being 3rd-and-1) and team quality. Standard errors are clustered by
  game.
- **Neutral** means win probability 20-80% and more than two minutes left in the half.

## How readable the call is

| Model (2016-2025) | Accuracy, all plays | AUC | Accuracy, neutral 1st/2nd down | AUC |
| --- | --- | --- | --- | --- |
| Game state | 71.4% | 0.795 | 60.7% | 0.660 |
| Before the huddle | 72.4% | 0.804 | 62.5% | 0.682 |
| At the snap | 76.6% | 0.844 | 68.8% | 0.754 |

Tendencies and drive sequence add little beyond the game state. Personnel and formation add about four times as
much. On neutral early downs the pre-snap look is the defense's best clue.

## Situations (league rates, neutral game state)

| Situation | 2016 | 2019 | 2022 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- |
| 2nd & 10 after a 1st-down incompletion, run rate | 51% | 45% | 46% | 42% | 43% |
| 2nd & 10 after a no-gain 1st-down run, run rate | 22% | 19% | 16% | 11% | 13% |
| 3rd & 1, run rate | 74% | 72% | 81% | 80% | 78% |
| 3rd & 2, run rate | 27% | 23% | 38% | 46% | 44% |
| 4th & 1 going for it, run rate | 74% | 78% | 80% | 76% | 86% |
| 2nd & 1-2, pass rate | 27% | 25% | 31% | 26% | 25% |

Play-callers on a 2026 staff, 2024-2026, ranked by a rate shrunk toward the league rate (a prior worth 25 plays):

- **2nd & 10 after an incompletion** (league about 42% run). Shane Steichen runs 13% of the time (90 plays), and
  Zac Robinson and Sean McVay about 25%. Kevin O'Connell runs 68% (69 plays), and Brian Daboll, Klint Kubiak and
  Mike McDaniel 55-59%.
- **3rd & 1** (league about 78% run). Brian Schottenheimer (56%), McVay (62%), Bobby Slowik and Zac Taylor pass
  most. Kellen Moore, McDaniel, Todd Monken and Josh McDaniels run about 90%.
- **2nd & 1-2** (league about 26% pass). Ben Johnson throws 67% of the time (52 plays). Matt LaFleur,
  McDaniels, Frank Reich and Declan Doyle throw about 10%.

Samples per caller in one situation are small, often 20-90 plays, so treat single-season gaps under about 15
points as noise.

## Efficiency against certainty

Adjusted EPA per play by pass probability at the snap, all plays:

| Pass probability at snap | Passes | Runs |
| --- | --- | --- |
| under 30% (look says run) | +0.039 (12,518 plays) | −0.010 (50,311) |
| 70% or more (look says pass) | −0.004 (144,864) | +0.017 (17,998) |
| **Gain from a misleading look** | **+0.043** (95% interval +0.020 to +0.066) | **+0.027** (+0.012 to +0.042) |

- **Passes from run looks gain through size, not frequency.** Adjusted success rate is flat across the range
  while EPA rises.
- **Defenses act on what they read.** Against runs the box averages 7.6 defenders when the look says almost
  surely run (under 10% pass) and 5.8 when it says almost surely pass (90% or more).
- **Which part of the read costs the offense** (regression, per 10 points of pass probability, 2016-2025):

  | Plays | Tendencies & drive | Pre-snap look |
  | --- | --- | --- |
  | Passes | −0.008 ± 0.004 | −0.008 ± 0.002 |
  | Runs | +0.011 ± 0.003 | +0.007 ± 0.002 |

  For both calls, being expected costs the offense. On 3rd and 4th down the look matters about three times as
  much: −0.025 for passes and +0.033 for runs.
- **Play-action carries most of the pass effect.** In 2022-2025, 70% of passes thrown from a look under 30% pass
  are play-action. Within play-action passes alone, or among passes without play-action or screens, the look
  effect drops to about −0.006 per 10 points and is no longer significant.
- **The run effect holds without RPOs and sneaks:** +0.008 ± 0.003 per 10 points, 2022-2025.
- **Team-seasons:** the share of a team's calls guessed at the snap barely tracks its EPA over expected
  (r = −0.04 the same season, −0.07 the next, 366 team-seasons). Surprise pays play by play, but it doesn't
  separate whole offenses.

## Caveats

- **Selection can't be fully removed.** A coordinator calls a pass from a heavy set partly because he sees a
  matchup he likes.
- **2026 has no personnel data yet.** Its at-snap probabilities use only shotgun and no-huddle. Analyses that
  depend on personnel use 2016-2025.
- **The play-caller list is third-party.** Mid-season changes follow it game by game.
