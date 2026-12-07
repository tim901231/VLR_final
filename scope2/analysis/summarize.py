"""Collect results/*/results.json into a comparison table (markdown + csv)."""
import glob, json, os, sys
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "/workspace/overcook/results"
COLS = ["score", "state_exact_dec", "state_exact", "player_loc/acc", "orient/f1", "held/f1", "counter_obj/f1",
        "pot_n/f1", "pot_tomato/f1", "pot_status/f1", "cook_prog/f1"]
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
    r = json.load(open(f)); a = r["args"]
    for split in ["test", "test_layout"]:
        rows.append(dict(run=os.path.basename(os.path.dirname(f)), encoder=a["encoder"], layer=a["layer"] or "last",
                         mode=a["mode"], head=a["head"], timer=a["timer"], frac=a.get("train_frac", 1.0),
                         split=split, **{c: r[split].get(c) for c in COLS}))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(root, "summary.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for split in ["test", "test_layout"]:
    d = df[df.split == split].drop(columns=["run", "split"]).sort_values(["timer", "frac", "mode", "head", "encoder"])
    print(f"\n### {split}\n"); print(d.round(3).to_markdown(index=False))
