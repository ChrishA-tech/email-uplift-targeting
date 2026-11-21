import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("reports")


def main():
    r = json.loads((R / "results.json").read_text())
    h = {x["subgroup"]: x for x in r["heterogeneity"]["womens_visit"]}
    hm = {x["subgroup"]: x for x in r["heterogeneity"]["mens_visit"]}
    groups = ["bought_womens_last_year", "bought_mens_last_year", "new_customer", "spent_over_350"]
    labels = ["Bought women's\nlast year", "Bought men's\nlast year", "New customer", "Spent over $350"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = range(len(groups)); w = 0.38
    ax.bar([i - w / 2 for i in x], [100 * hm[g]["effect_in"] for g in groups], w, color="0.35", label="Men's email")
    ax.bar([i + w / 2 for i in x], [100 * h[g]["effect_in"] for g in groups], w, color="0.75", label="Women's email")
    for i, g in enumerate(groups):
        ax.text(i - w / 2, 100 * hm[g]["effect_in"] + 0.2, f'{100 * hm[g]["effect_in"]:.1f}', ha="center", fontsize=8)
        ax.text(i + w / 2, 100 * h[g]["effect_in"] + 0.2, f'{100 * h[g]["effect_in"]:.1f}', ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Visit lift vs no email (pp)"); ax.set_ylim(0, 11); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    ax.set_title("Who each email works for (randomised test, 64,000 customers)")
    fig.tight_layout(); fig.savefig(R / "01_who_responds.png", dpi=150); plt.close(fig)

    q = r["uplift"]["womens"]["qini_curve"]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot([100 * f for f in q["fraction"]], q["incremental_visits"], "k-", label=f'{r["uplift"]["womens"]["chosen_on_validation"].replace("_", "-")} (chosen on validation)')
    ax.plot([0, 100], [0, q["incremental_visits"][-1]], color="0.6", ls="--", label="Random targeting")
    ax.set_xlabel("% of customers emailed (highest predicted uplift first)"); ax.set_ylabel("Incremental visits")
    ax.set_title("Women's email: Qini curve on held-out customers"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(R / "02_qini_womens.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
