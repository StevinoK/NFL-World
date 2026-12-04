# What to test with the play engine

Everything in `README.md` was tested without the play engine: its trained bundles and backtest runs are not in
the repository. These tests need them. They are ordered by value for the cost, and each one says what decides
it.

Commands are PowerShell, as in the repo README. All prototype tools write the `joint_outcomes` run layout, and
`score.py` / `compare.py` work on engine runs as they are.

## 0. Setup (once)

`sim.py` and `score.py` read nflverse release files from one folder. Download them anywhere outside `git`; under
`nflsim/outputs/` is ignored.

```powershell
$py = '.\NFL.venv\Scripts\python.exe'
$d  = 'nflsim\outputs\nflverse'; New-Item -ItemType Directory -Force $d | Out-Null
$b  = 'https://github.com/nflverse/nflverse-data/releases/download'
foreach ($y in 2016..2026) {
  Invoke-WebRequest "$b/pbp/play_by_play_$y.parquet"            -OutFile "$d\pbp_$y.parquet"
  Invoke-WebRequest "$b/weekly_rosters/roster_weekly_$y.parquet" -OutFile "$d\roster_$y.parquet"
  Invoke-WebRequest "$b/injuries/injuries_$y.parquet"            -OutFile "$d\inj_$y.parquet"
}
Invoke-WebRequest 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv' -OutFile "$d\games.csv"
$p = 'prototypes\topdown'
```

The prototype runs in a few minutes per season on a laptop. Scoring with `--perfect 2` takes a few minutes per
run. Running more than two scorers at once can run out of memory.

## 1. Head-to-head on the same games (do this first)

Everything so far compared against the review's numbers: unpaired, 200 engine sims, 107 games. At 107 games a
perfect model scores about the same as both simulators, so that comparison cannot pick a winner.

The live runtime is trained through 2025, so `benchmark_2025` will only backtest 2026 on it.

```powershell
# Engine, 2026 weeks 1-12 (about 179 games); 1,000 sims, since joint tails need more than 200
& $py -m nflsim.sim.benchmark_2025 --backend modal --season 2026 --week-start 1 --week-end 12 `
  --simulations 1000 --run-id runtime-2026-w1-12-1000
# Prototype B, same games
& $py "$p\sim.py" --data $d --season 2026 --weeks 1-12 --allocation slot --output nflsim\outputs\topdown\B-2026-w1-12
# Score both with the perfect-model correction, then pair them
& $py "$p\score.py" --data $d --season 2026 --perfect 2 --output nflsim\outputs\topdown\h2h-2026 `
  --run runtime=nflsim\benchmarks\2026\runtime-2026-w1-12-1000 --run topdown=nflsim\outputs\topdown\B-2026-w1-12
& $py "$p\compare.py" --a nflsim\outputs\topdown\h2h-2026\runtime_scores.csv --b nflsim\outputs\topdown\h2h-2026\topdown_scores.csv
```

For about 270 more games, repeat on 2025 with a bundle trained through 2024 (one of the bundles in
`archive/nflsim_bundles/`, via `--artifact-dir`), and `sim.py --season 2025`.

**Look at:**
- `summary.csv`: mean |log dispersion| and mean |real gap| (the gap net of the perfect model);
- `compare.py`: per-stat CRPS differences with 95% intervals.

**Decides:** whether the engine's 20 models buy anything for pregame joint ranges. If the prototype ties or
wins on players and dependence, put new effort into the top-down path and keep the engine for what only it can
do (live and in-game states, drive outputs).

Slot rankings differ slightly (the engine ranks WR/TE by medium-depth share, the prototype by total share), so
WR2/WR3 identities can differ in a few team-games. Test 2 removes that difference.

## 2. Hybrid: the engine's team totals with the prototype's player split

```powershell
& $py "$p\reallocate.py" --data $d --season 2026 --allocation slot `
  --source nflsim\benchmarks\2026\runtime-2026-w1-12-1000 --output nflsim\outputs\topdown\hybrid-2026-w1-12
& $py "$p\score.py" --data $d --season 2026 --perfect 2 --output nflsim\outputs\topdown\hybrid-2026 `
  --run runtime=nflsim\benchmarks\2026\runtime-2026-w1-12-1000 --run hybrid=nflsim\outputs\topdown\hybrid-2026-w1-12 `
  --run topdown=nflsim\outputs\topdown\B-2026-w1-12
```

The hybrid keeps the engine's score, team totals, game script and QB1 passing line, and changes only who gets
the targets, carries, catches, yards and TDs.

**Decides which layer of each to keep:**

| Result | Meaning |
|---|---|
| hybrid > runtime on WR/TE/RB stats and their pairs | Engine's player selection is the weak part: replace it, or give its target/rusher effects per-slot variances (test 5) |
| hybrid > topdown on team pairs (pass attempts × win, rushes × win, points pairs) | The engine's game script adds something the analog draw lacks: keep the engine for team totals |
| hybrid ≈ topdown everywhere | The engine adds nothing for pregame ranges |

The mechanics were checked here: re-splitting a prototype run's own totals scores within noise of the run
(CRPS −0.03% ± 0.13% on 107 games). The source must list every QB's passing, as engine runs do.

## 3. Mixture of the two (#7)

Fit the weight on one season and apply it to the next.

```powershell
& $py "$p\mix.py" --a <engine 2025 run> --b nflsim\outputs\topdown\B-2025 --weights 0.25,0.5,0.75 --output nflsim\outputs\topdown\mix-2025
# score each mix_<w> folder plus the two pure runs; pick w by mean CRPS without a worse real gap, then rerun mix.py on 2026 with that w
```

**Decides:** whether to ship a mixture. Two calibrated but different simulators often mix into something
sharper than either. This costs nothing once test 1's runs exist.

## 4. Re-rank the review's to-do list net of metric artifacts

The review's open items were ranked from raw `joint_outcomes` gaps. Some of those gaps are produced by the
metric. A correct model over 995 games still shows:
- QB1 pass TDs × WR1 TDs: +0.10;
- team rushes × win: +0.11.

Re-score the runs the review used, no new simulation needed:

```powershell
& $py "$p\score.py" --data $d --season 2026 --perfect 2 --output nflsim\outputs\topdown\review-rescore `
  --run new=nflsim\benchmarks\2026\rebuild-a04940-2026-w1-7-200 --run live=nflsim\benchmarks\2026\live-630d58-2026-w1-7-200
```

**Decides:** which engine fixes are real. Expect "QB1 TDs × WR1 TD too high" (item 4) to disappear. Here its
real gap is −0.01.

Consider porting `--perfect` into `nflsim.sim.joint_outcomes` itself (about 20 lines from `score.py`), so
future reviews rank real gaps.

## 5. Engine changes the prototype points to

Run each through test 1's harness against the unchanged runtime.

- **Per-slot share noise.** The prototype's biggest gain came from letting each slot have its own share
  noise. Top receivers' shares are about twice as stable as depth players'. One pooled value, fit by
  likelihood, is dominated by noisy WR4/TE3/RB3 rows.

  The engine's version of this is the target and rusher models' private game-effect scales. The review notes
  rare rusher slots reach logit SD 3.4 and RB1 carries are still too wide (0.83). Pool or cap those per slot,
  or fit them by method of moments as `calibrate.py` does.

  Watch: WR1/WR2/TE1 receptions, RB1 attempts, and the QB × receiver and WR1 × WR2 real gaps.
- **QB rushing yards.** Both simulators should be checked here. The prototype's QB1 rushing yards are too
  narrow (1.13), because a single yards distribution cannot mix scrambles with kneel-downs. Check the engine's
  dispersion for QB1 rushing yards in test 1's tables.

## 6. Only if season-long ranges matter: talent uncertainty

For single games, the residuals the prototype draws already contain the pregame mean error, so drawing talent
again would double-count it. It is not tested here for that reason. Season simulations (`nflsim/sim/season.py`)
are different: the same mean error repeats every week, so it must be drawn once per simulated season.

**Test:** season win totals and players' season totals on 2023–25, with and without a per-season talent draw.
Score PIT dispersion of the totals; without the draw they should come out too narrow.

## Not worth running yet

- **Drive model (#3):** only if live or in-game states become a goal. For pregame ranges, tests 1–2 show first
  whether any engine-style model adds anything over analogs.
- **Sequence model (#4):** tested here (`../sequence/README.md`), twice: plain, and with a learned per-game latent.
  - Its means and in-game dependence are good, but its marginals are too narrow: +1.5% CRPS vs B.
  - Its spread CRPS beats B, but its ranges stay too narrow even in-sample. Best use: a centering signal for B's team layer.
- **Low-rank or Gaussian team layers (#2, #5):** lost to copying real games here (`README.md`, round 2).
  Don't build a hierarchical model's team layer that way.
