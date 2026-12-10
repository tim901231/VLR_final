"""Chart data for the project page (docs/assets/data/charts.js), from the rush-hour results.

    python scope2/analysis/make_web_data.py

Reads scope2/experiments/rush_omni/{results,recovery,swap}.json (tracked) and the training curves
runs/rush_omni/report/curves.json (written by runs/rush_omni/compile_results.py, not tracked). Writes one small JS
file that sets window.LHC_DATA, so the page also works when opened from disk. Three charts use it:
  curves  score during PPO training, mean and min-max over 3 seeds, for true state / 224 px / 64 px
  seeds   final score of every seed (20 test games), and whether it still cooks onion soup
  jam     the jam test: share of cases where the pot is filled / spoiled / the soup is taken out
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.path.join(REPO, "scope2", "experiments", "rush_omni")
CURVES = os.path.join(REPO, "runs", "rush_omni", "report", "curves.json")
OUT = os.path.join(REPO, "docs", "assets", "data", "charts.js")


def load(name):
    d = json.load(open(os.path.join(EXP, name)))
    return d["rows"] if isinstance(d, dict) else d


def seeds(base):
    return [base, base + "_s2", base + "_s3"]


def curves():
    rows = json.load(open(CURVES))["rows"]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["run"]].append((r["step_m"], r["train_return"]))
    out = []
    for key, label, base in [("state", "true state", "C_bc_omni_full"), ("px224", "224 px", "X224_bc_omni_amp"),
                             ("px64", "64 px", "X64_bc_omni_amp")]:
        runs = [by[r] for r in seeds(base)]
        n = min(len(r) for r in runs)
        pts = []
        for i in range(n):
            steps = [r[i][0] for r in runs]
            assert max(steps) - min(steps) < 1e-6, (base, i, steps)  # seeds are logged at the same steps
            v = [r[i][1] for r in runs]
            pts.append([round(steps[0], 3), round(sum(v) / len(v), 1), round(min(v), 1), round(max(v), 1)])
        out.append(dict(key=key, label=label, points=pts))
    return out


def seed_scores(res):
    groups = [("true state", seeds("C_bc_omni_full")), ("224 px", seeds("X224_bc_omni_amp")),
              ("64 px", seeds("X64_bc_omni_amp")),
              ("224 px, harsher training", seeds("X224_bc_wrong60") + seeds("X224_bc_rand")),
              ("true state, no demos", seeds("E_scratch_omni_orig"))]
    out = []
    for label, runs in groups:
        dots = []
        for run in runs:
            r = res[run]
            dots.append(dict(run=run, seed=1 if run[-3:-1] != "_s" else int(run[-1]), score=round(r["score"], 1),
                             onion=round(r["onion_served"] or 0, 1), tomato=round(r["tomato_served"] or 0, 1),
                             both=(r["onion_served"] or 0) >= 1, what=r.get("what") or ""))
        out.append(dict(label=label, dots=dots))
    return out


def jam():
    rec = {r["run"]: r for r in load("recovery.json")}
    sw = {(r["run"], r["kitchen"]): r for r in load("swap.json")}
    groups = [("no random starts, 3M", [rec[r] for r in seeds("A_bc_noomni")]),
              ("no random starts, 13M", [rec["H_cont_A_noomni"]]),
              ("random starts, 3M", [rec[r] for r in seeds("C_bc_omni_full")]),
              ("random starts, 13M", [rec["G_cont_C_omni_full"]]),
              ("224 px, random starts, 1.5M", [rec[r] for r in seeds("X224_bc_omni_amp")]),
              ("boxes swapped in training, 13M", [sw[("SWAP_G_s%d" % k, "normal")] for k in (1, 2, 3)])]
    mean = lambda rs, k, n: round(100 * sum(r[k] for r in rs) / len(rs) / n, 1)  # noqa: E731
    return [dict(label=lab, seeds=len(rs), filled=mean(rs, "plates_usual_ok", 20),
                 spoiled=mean(rs, "plates_other_spoiled", 20), taken=mean(rs, "ready_taken", 40))
            for lab, rs in groups]


def main():
    res = {r["run"]: r for r in load("results.json")}
    data = dict(
        ref=dict(teacher=round(res["teacher"]["score"], 1), best_rule=round(res["best_rule"]["score"], 1)),
        curves=curves(), seeds=seed_scores(res), jam=jam())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("// written by scope2/analysis/make_web_data.py, do not edit by hand\n")
        f.write("window.LHC_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("wrote", os.path.relpath(OUT, REPO), os.path.getsize(OUT), "bytes")
    print("reference:", data["ref"])
    for g in data["seeds"]:
        print(f"  {g['label']:28s}", [(d["score"], "both" if d["both"] else "tomato") for d in g["dots"]])
    for j in data["jam"]:
        print(f"  {j['label']:32s} filled {j['filled']:5.1f}  spoiled {j['spoiled']:5.1f}  taken {j['taken']:5.1f}")


if __name__ == "__main__":
    main()
