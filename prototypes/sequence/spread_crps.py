"""CRPS of the home margin (spread) and the total from run folders' score files."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

def crps(draws, y):
    x = np.sort(draws); n = len(x)
    # E|X - y| - 0.5 E|X - X'| with the sorted-sample identity for the second term
    return np.abs(x - y).mean() - (2 * np.arange(1, n + 1) - n - 1).dot(x) / n ** 2

def score(folders):
    rows = []
    for folder in folders:
        folder = Path(folder)
        actual = pd.read_csv(folder / "backtest_2025_results.csv").set_index("game_id")
        for path in sorted((folder / "raw_games").glob("*.csv")):
            if path.name.endswith("_players.csv"):
                continue
            sims = pd.read_csv(path)
            for game_id, g in sims.groupby("game_id"):
                a = actual.loc[game_id]
                margin, total = (g.home - g.away).to_numpy(), (g.home + g.away).to_numpy()
                y_m, y_t = a.actual_home_score - a.actual_away_score, a.actual_home_score + a.actual_away_score
                rows.append({"game_id": game_id, "spread_crps": crps(margin, y_m), "total_crps": crps(total, y_t),
                             "spread_pit": (margin < y_m).mean() + 0.5 * (margin == y_m).mean(),
                             "total_pit": (total < y_t).mean() + 0.5 * (total == y_t).mean(),
                             "margin_sd": margin.std(), "total_sd": total.std(), "margin_err": margin.mean() - y_m})
    return pd.DataFrame(rows).set_index("game_id")

R = sys.argv[1]
runs = {label: score([f"{R}/{label}-2025", f"{R}/{label}-2026-w1-7", f"{R}/{label}-2026-w8-12"]) for label in sys.argv[2:]}
for label, t in runs.items():
    print(f"{label}: games {len(t)}  spread CRPS {t.spread_crps.mean():.3f}  total CRPS {t.total_crps.mean():.3f}  "
          f"spread disp {12 * t.spread_pit.var():.3f}  total disp {12 * t.total_pit.var():.3f}  "
          f"sim margin SD {t.margin_sd.mean():.2f}  sim total SD {t.total_sd.mean():.2f}  margin RMSE of mean {np.sqrt((t.margin_err ** 2).mean()):.2f}")
labels = list(runs)
if len(labels) > 1:
    a, b = runs[labels[0]], runs[labels[1]]
    common = a.index.intersection(b.index)
    for col in ("spread_crps", "total_crps"):
        d = (b.loc[common, col] - a.loc[common, col]).to_numpy()
        print(f"{labels[1]} - {labels[0]} {col}: {d.mean():+.3f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f} (95%, {len(d)} games)")
