"""Write the study's tables as JSON files ({rows, meta}) for the dashboard, each carrying the code that made it.

Reads the CSVs that situations.py and efficiency.py wrote to OUT_DIR; writes <name>.json to OUT_DIR/json.
"""
import json, math, os
import pandas as pd

OUT_DIR = os.environ.get("OUT_DIR", "outputs/predictability")
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(OUT_DIR, "json")


def code(*names):
    return [{"label": n, "value": open(os.path.join(HERE, n)).read(), "type": "code", "lang": "python"} for n in names]


def clean(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        v = v.item()
        return None if isinstance(v, float) and math.isnan(v) else v
    return v


def write(name, df, scripts, inputs, digits=5):
    rows = [{k: clean(round(v, digits) if isinstance(v, float) else v) for k, v in r.items()}
            for r in df.to_dict("records")]
    meta = code(*scripts) + [{"label": "Inputs", "value": inputs}]
    with open(os.path.join(DEST, f"{name}.json"), "w") as f:
        json.dump({"rows": rows, "meta": meta}, f, separators=(",", ":"))
    print(name, len(rows), os.path.getsize(os.path.join(DEST, f"{name}.json")))


PBP = "nflverse play_by_play 2016-2026 (2026 through week 14), regular season"
CALLERS = "play-callers: github.com/samhoppen/NFL_public data/all_playcallers.csv"
PART = "nflverse pbp_participation 2016-2025 (personnel, formation, box count)"
FTN = "nflverse ftn_charting 2022-2026 (play-action, screen, RPO, sneak)"

if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    rd = lambda n: pd.read_csv(os.path.join(OUT_DIR, n))
    sit_code = ("prep.py", "model.py", "situations.py", "export.py")
    eff_code = ("prep.py", "model.py", "efficiency.py", "export.py")
    s = rd("situations_by_caller_season.csv")
    write("situation_counts", s[["situation", "label", "off_play_caller", "season", "posteam", "k", "n", "league"]],
          sit_code, "; ".join([PBP, CALLERS, PART]))
    c = rd("callers.csv")
    now = s[s.season == 2026].groupby("off_play_caller").posteam.agg(lambda x: "/".join(sorted(set(x))))
    c["team_2026"] = c.off_play_caller.map(now)
    write("callers", c, sit_code, "; ".join([PBP, CALLERS, PART]))
    write("curves", rd("curves.csv"), eff_code, "; ".join([PBP, PART, FTN]))
    write("decomposition", rd("decomposition.csv"), eff_code, "; ".join([PBP, PART, FTN]))
    write("box", rd("box.csv"), eff_code, "; ".join([PBP, PART]))
    write("mix", rd("mix.csv"), eff_code, "; ".join([PBP, PART, FTN]))
    write("model_fit", rd("model_fit.csv"), eff_code, "; ".join([PBP, CALLERS, PART]))
    write("team_seasons", rd("team_seasons.csv"), eff_code, "; ".join([PBP, CALLERS, PART]))
