"""Figures for the timed-order run (BC from the state CNN, then PPO with the order reward).

rl_order_curve.png  top: linear probes on the policy's 256-d decision vector (order_probe.py, balanced accuracy):
                    recipe of the oldest / 2nd order, time left of the oldest order; plus the kitchen-state tile
                    probe (rl_ckpt_probe.py) for context. bottom: return over 10 games vs the two scripted experts.
rl_ticket_test.png  final PPO policy with real / fake / hidden tickets (ticket_test.py): return and wrong soups.
"""
import json, os, re
import numpy as np
import matplotlib.pyplot as plt

from make_slide_assets import OUT, BLUE, ORANGE, AQUA, INK, INK2, GRID

R = "/workspace/overcook/rl_soup_rush"
PURPLE = "#8e5bd8"
BC_END = 4230


def xkey(k):
    m = re.search(r"bc_step(\d+)\.pt", k)
    if m:
        return "bc", int(m.group(1))
    if k.endswith("/bc.pt"):
        return "bc", BC_END
    return "ppo", int(re.search(r"ppo_u(\d+)\.pt", k).group(1))


def curve():
    op = json.load(open(f"{R}/order_probe.json")); sp = json.load(open(f"{R}/probe_orders.json"))
    pl = json.load(open(f"{R}/play10_orders.json")); tt = json.load(open(f"{R}/ticket_test.json"))
    cks = sorted([k for k in op if not k.startswith("reference")], key=lambda k: (xkey(k)[0] != "bc", xkey(k)[1]))
    nu = max(xkey(k)[1] for k in cks if xkey(k)[0] == "ppo")
    X = np.array([np.log10(1 + x) / np.log10(1 + BC_END) if st == "bc" else 1 + x / nu for st, x in map(xkey, cks)])

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 6.6), dpi=200, sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    series = [(lambda k: op[k]["hidden"]["slot0/recipe/bal_acc"], "oldest order: recipe", BLUE, 2.6),
              (lambda k: op[k]["hidden"]["slot1/recipe/bal_acc"], "2nd order: recipe", AQUA, 1.8),
              (lambda k: op[k]["hidden"]["slot0/urgency/bal_acc"], "oldest order: time left", ORANGE, 1.8),
              (lambda k: sp[k]["probe"]["score"], "kitchen state (tile probe)", PURPLE, 1.8)]
    for fn, lab, col, lw in series:
        y = [fn(k) for k in cks]
        a1.plot(X, y, color=col, lw=lw, marker="o", ms=4, label=lab, zorder=3)
        a1.annotate(f"{y[-1]:.2f}", (X[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=11, color=INK)
    a1.set_ylim(0.3, 1.04); a1.set_ylabel("probe score", fontsize=13)
    a1.set_title("Does the policy learn the orders?", fontsize=15, weight="bold", loc="left", pad=26)
    a1.legend(frameon=False, loc="lower right", fontsize=10.5, ncol=2)

    ret = np.array([pl[k]["return"] for k in cks]); sd = np.array([pl[k]["return_std"] for k in cks])
    a2.fill_between(X, ret - sd, ret + sd, color=BLUE, alpha=0.15, lw=0)
    a2.plot(X, ret, color=BLUE, lw=2.4, marker="o", ms=4, zorder=3)
    for key, lab, ls in (("expert_orders", "order-aware expert", "--"), ("expert_naive", "naive expert", ":")):
        v = tt[key]["return"]; a2.axhline(v, color=INK2, lw=1.3, ls=ls)
        a2.text(0.02, v + 10, f"{lab}: {v:.0f}", color=INK2, fontsize=11, va="bottom")
    a2.axhline(0, color="#999999", lw=0.8)
    a2.set_ylim(min(-60, (ret - sd).min() - 10), 560); a2.set_ylabel("game score", fontsize=13)

    for ax in (a1, a2):
        ax.axvline(1, color="#bbbbbb", lw=1.2, zorder=1)
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
    for xx, t in ((0.5, "behaviour cloning"), (1.5, "PPO")):
        a1.text(xx, 1.0, t, transform=a1.get_xaxis_transform(), ha="center", va="bottom", fontsize=12, color=INK2,
                weight="bold")
    bt = [0, 100, 1000, BC_END]; pt = [nu // 2, nu]
    a2.set_xticks([np.log10(1 + b) / np.log10(1 + BC_END) for b in bt] + [1 + u / nu for u in pt])
    a2.set_xticklabels([str(b) for b in bt] + [f"upd {u}" for u in pt], fontsize=10)
    fig.tight_layout(); p = os.path.join(OUT, "rl_order_curve.png"); fig.savefig(p, facecolor="white"); plt.close(fig)
    print("wrote", p)


def ticket_chart():
    tt = json.load(open(f"{R}/ticket_test.json"))
    ppo = sorted({k.split("|")[0] for k in tt if "ppo_u" in k})[-1]
    modes = [("real", "real\ntickets", BLUE), ("fake", "fake\ntickets", ORANGE), ("hidden", "no\ntickets", "#9a9a9a")]
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=200)
    for ax, (key, ttl) in zip(axs, (("return", "Game return"), ("wrong", "Wrong soups per game"))):
        vals = [tt[f"{ppo}|{m}"][key] for m, _, _ in modes]
        bars = ax.bar(range(3), vals, 0.6, color=[c for _, _, c in modes], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (8 if key == "return" else 0.08), f"{v:.0f}" if key == "return"
                    else f"{v:.1f}", ha="center", va="bottom", fontsize=12, color=INK)
        for ek, ls in (("expert_orders", "--"), ("expert_naive", ":")):
            ax.axhline(tt[ek][key], color=INK2, lw=1.3, ls=ls, zorder=2)
        ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in modes], fontsize=11)
        ax.set_title(ttl, fontsize=13, weight="bold"); ax.grid(axis="y", color=GRID, zorder=0)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", length=0)
    axs[0].set_ylim(0, 520); axs[1].set_ylim(0, max(4.6, tt["expert_naive"]["wrong"] * 1.15))
    axs[0].text(2.45, tt["expert_orders"]["return"] + 6, "order-aware expert", ha="right", fontsize=10, color=INK2)
    axs[0].text(2.45, tt["expert_naive"]["return"] - 8, "naive expert", ha="right", va="top", fontsize=10, color=INK2)
    axs[1].text(2.45, tt["expert_naive"]["wrong"] + 0.08, "naive expert", ha="right", fontsize=10, color=INK2)
    axs[1].text(2.45, tt["expert_orders"]["wrong"] + 0.08, "order-aware expert", ha="right", fontsize=10, color=INK2)
    fig.suptitle("Final PPO policy: same game, different tickets shown", fontsize=14, weight="bold", x=0.02, ha="left")
    fig.tight_layout(); p = os.path.join(OUT, "rl_ticket_test.png"); fig.savefig(p, facecolor="white"); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    curve(); ticket_chart()
