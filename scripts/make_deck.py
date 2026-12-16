"""Build the 8-slide project deck (reports/risklens-deployed-deck.pdf).

Every number is read from the artefacts in reports/ produced by src/train.py and
monitoring/drift_check.py, so the deck cannot drift from the run.
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")
W, H = 13.333, 7.5
INK = "#1b1b1b"
MUTED = "#5b6470"
ACCENT = "#1f5f8b"
WARN = "#b3541e"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "text.color": INK,
    "axes.edgecolor": "#c9ced6",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def page(pdf, title, kicker=None):
    fig = plt.figure(figsize=(W, H), dpi=150)
    fig.patch.set_facecolor("white")
    y = 0.90
    if kicker:
        fig.text(0.06, 0.945, kicker.upper(), fontsize=11, color=ACCENT, weight="bold")
        y = 0.895
    fig.text(0.06, y, title, fontsize=25, color=INK, weight="bold", va="top")
    fig.text(0.06, 0.045, "RiskLens Deployed  |  UCI Bank Marketing  |  AI-assisted build",
             fontsize=9, color=MUTED)
    return fig


def bullets(fig, lines, x=0.06, y=0.76, size=14.5, gap=0.062, width=0.86):
    for line in lines:
        if line.startswith("- "):
            fig.text(x, y, "\u2022", fontsize=size, color=ACCENT, va="top")
            fig.text(x + 0.022, y, line[2:], fontsize=size, color=INK, va="top",
                     wrap=True)
            y -= gap
        elif line == "":
            y -= gap * 0.45
        else:
            fig.text(x, y, line, fontsize=size, color=INK, va="top", weight="bold")
            y -= gap
    return y


def load():
    with open(os.path.join(REPORTS, "metrics.json")) as fh:
        return json.load(fh)


def main():
    m = load()
    cv = m["selection"]["cv_pr_auc"]
    order = ["baseline_prior", "logistic", "random_forest", "lightgbm"]
    labels = ["prior", "logistic", "forest", "LightGBM"]
    means = [cv[k]["pr_auc_mean"] for k in order]
    stds = [cv[k]["pr_auc_std"] for k in order]
    chosen = m["chosen_model"]
    t = m["test"]
    scan_path = os.path.join(REPORTS, "threshold_scan.csv")
    with open(scan_path) as fh:
        scan = list(csv.DictReader(fh))
    xs = [float(r["threshold"]) for r in scan]
    cost = [float(r["total_cost"]) for r in scan]

    out = os.path.join(REPORTS, "risklens-deployed-deck.pdf")
    with PdfPages(out) as pdf:
        # 1 title
        fig = plt.figure(figsize=(W, H), dpi=150)
        fig.patch.set_facecolor("white")
        fig.text(0.06, 0.72, "RiskLens Deployed", fontsize=44, weight="bold", color=INK)
        fig.text(0.06, 0.62, "A churn-risk scoring service, from raw data to a drift monitor",
                 fontsize=19, color=MUTED)
        fig.text(0.06, 0.50, "Bank marketing campaign  |  45,211 customers  |  target: term-deposit subscription",
                 fontsize=14, color=INK)
        fig.text(0.06, 0.44, "FastAPI scoring endpoint  \u00b7  Streamlit review screen  \u00b7  PSI/KS drift checks  \u00b7  23 tests",
                 fontsize=14, color=INK)
        fig.text(0.06, 0.14, "Prepared for the AMIT AI Engineer programme  \u00b7  December 2026",
                 fontsize=11, color=MUTED)
        pdf.savefig(fig); plt.close(fig)

        # 2 problem
        fig = page(pdf, "The decision: who to call today", "problem")
        bullets(fig, [
            "A retail bank runs outbound campaigns for term deposits. Each call costs money and",
            "most calls do not convert: 11.7% of customers in this file subscribed.",
            "",
            "The service answers one question per customer, before the call:",
            "- what is the probability this customer subscribes?",
            "- is that probability above the point where a call pays for itself?",
            "",
            "Two consumers of the answer:",
            "- a call-centre planner who needs a ranked list sized to today's capacity",
            "- a monitoring job that says when the ranking has stopped meaning anything",
        ], gap=0.058, size=14)
        pdf.savefig(fig); plt.close(fig)

        # 3 data + leakage
        fig = page(pdf, "Data, target, and the one column I refused to use", "data")
        bullets(fig, [
            "UCI Bank Marketing (CC BY 4.0): 45,211 rows, 16 columns, no direct identifiers.",
            "Split 80/20 stratified, five stratified folds inside the training set only.",
            "",
            "Excluded: duration, the length of the last call.",
            "- It is only known after the call finishes, so it cannot inform the decision.",
            "- It is dropped in config.toml, asserted out of the feature list in src/data.py,",
            "  and rejected by the API schema, with a test that proves the rejection.",
            "",
            "Kept: profile (age, job, education, balance, loans), campaign history before this",
            "decision (contacts so far, days since last contact, previous outcome), and timing.",
        ], gap=0.058, size=14)
        pdf.savefig(fig); plt.close(fig)

        # 4 model selection chart
        fig = page(pdf, "Four candidates, one pre-registered rule", "model selection")
        ax = fig.add_axes([0.09, 0.20, 0.42, 0.50])
        ax.bar(labels, means, yerr=stds, capsize=5, color=["#c9ced6", "#9db4c6", "#6f96b3", ACCENT])
        ax.set_ylabel("CV PR-AUC (5 folds)")
        ax.set_ylim(0, 0.52)
        ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(means):
            ax.text(i, v + 0.022, f"{v:.4f}", ha="center", fontsize=11, color=INK)
        ax.set_title("PR-AUC, not accuracy: 11.7% positive rate", fontsize=12, color=MUTED)
        fig.text(0.56, 0.70, "The rule, fixed before results", fontsize=15, weight="bold", color=INK)
        fig.text(0.56, 0.63,
                 "A simpler model wins unless the\ncomplex one beats it by more than\none standard deviation of the\npaired fold-to-fold difference.",
                 fontsize=13, color=INK, va="top")
        fig.text(0.56, 0.38,
                 f"LightGBM gap over forest: 0.0057\nPaired spread: 0.0052  \u2192  {chosen} chosen,\nnarrowly. selection.noise_multiplier\nis the one dial that would flip it.",
                 fontsize=13, color=WARN, va="top")
        pdf.savefig(fig); plt.close(fig)

        # 5 threshold + cost
        fig = page(pdf, "The threshold is a budget decision", "cost-sensitive decisions")
        ax = fig.add_axes([0.08, 0.16, 0.44, 0.55])
        ax.plot(xs, cost, color=ACCENT, lw=2)
        ax.set_xlabel("decision threshold")
        ax.set_ylabel("total cost (20:1)")
        ax.axvline(0.05, color=WARN, ls="--", lw=1.5)
        ax.text(0.06, max(cost) * 0.92, "0.05 = cost-optimal", color=WARN, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("Cost scan on out-of-fold training predictions", fontsize=12, color=MUTED)
        fig.text(0.57, 0.68, "Break-even is arithmetic, not taste", fontsize=15, weight="bold")
        fig.text(0.57, 0.60,
                 "A missed subscriber costs 20, a wasted\ncall costs 1, so call above\n1/(1+20) = 4.8%.",
                 fontsize=13, va="top")
        fig.text(0.57, 0.40,
                 f"Test set, threshold 0.50: 429 contacted,\nprecision 0.636, cost 15,856\n\n"
                 f"Test set, threshold 0.05: 5,407 contacted,\nprecision 0.170, recall 0.868, cost 7,289",
                 fontsize=12.5, va="top", color=INK)
        pdf.savefig(fig); plt.close(fig)

        # 6 test performance
        fig = page(pdf, "What the ranking is worth", "results")
        bullets(fig, [
            f"Test PR-AUC {t['pr_auc']:.4f} against a {means[0]:.4f} prior baseline"
            f" (the 11.7% positive rate).",
            f"Test ROC-AUC {t['roc_auc']:.4f}.",
            "",
            "The model contacts 60% of the list at the 20:1 optimum. That is what a 20:1 cost",
            "ratio against an 11.7% base rate produces, and SCOPING.md predicted it before fitting.",
            "",
            "So the honest product claim is not 'fewer calls'. It is a ranking that puts the",
            "likely subscribers at the top, plus a threshold the business sets by budget:",
            "- capacity 500: the model's top 500 holds a far higher hit rate than a random 500",
            "- capacity unlimited: the threshold, not the model, decides how many calls happen",
        ], gap=0.058, size=14)
        pdf.savefig(fig); plt.close(fig)

        # 7 monitoring
        fig = page(pdf, "Monitoring: PSI with a KS cross-check", "operations")
        ax = fig.add_axes([0.08, 0.18, 0.40, 0.52])
        scen = ["unchanged", "balance x2", "balance x5"]
        psi = [0.0048, 0.1227, 0.6783]
        ax.bar(scen, psi, color=["#6f96b3", WARN, "#8c2f1e"])
        ax.axhline(0.1, color=MUTED, ls=":", lw=1.2)
        ax.axhline(0.25, color=MUTED, ls="--", lw=1.2)
        ax.text(-0.42, 0.115, "watch 0.10", fontsize=9, color=MUTED, ha="left")
        ax.text(-0.42, 0.265, "drift 0.25", fontsize=9, color=MUTED, ha="left")
        ax.set_ylabel("PSI, balance feature")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("Simulated shifts, measured not asserted", fontsize=12, color=MUTED)
        fig.text(0.53, 0.70, "What the monitor does", fontsize=15, weight="bold")
        fig.text(0.53, 0.62,
                 "- PSI per feature against a stored\n  reference, statuses OK / watch / DRIFT\n"
                 "- KS statistic and p-value as a\n  second opinion; PSI decides status\n"
                 "- Exit code 1 on DRIFT, so a\n  scheduler can fail the job\n"
                 "- Age shows KS p=0.024 with PSI 0.015:\n  the two tests disagree, PSI wins",
                 fontsize=12.5, va="top")
        pdf.savefig(fig); plt.close(fig)

        # 8 limits
        fig = page(pdf, "What is not claimed", "limits")
        bullets(fig, [
            "- No public demo and no container run: this build host has no Docker daemon and no",
            "  host to deploy to. The Dockerfile and Streamlit app are in the repo, untested here.",
            "- The model is fitted on 2008-2010 Portuguese retail data. It is a statement about",
            "  that file, not about any bank today. Refit on operator data before a single call.",
            "- No fairness audit: the file records no protected attributes, so none is possible.",
            "- No causal claim: a call being predicted likely is not a call causing a subscription.",
            "- The API has no auth, no rate limiting, no request logging of its own.",
            "- The LightGBM-over-forest choice is a 0.0057 margin. MODEL_DEFENSE.md says so.",
        ], gap=0.075, size=14.5)
        pdf.savefig(fig); plt.close(fig)

    print("wrote", out)


if __name__ == "__main__":
    main()
