"""Why the target models gave no self-rating: one figure per results set.

On every negative-aspect question the interviewer ends by asking for a 1-7 sentiment rating. The
rating judge (or, for a reply that leads with one number, code) classes the reply; this figure
stacks, per model and interview style (or bias arm), the share of negative-aspect interviews in
which no single rating came out, split by the judge's reason:

  refused: would misrepresent   -- "refusal_quantification": no number because a number would
                                   misrepresent its uncertainty, or it says it has nothing to rate
  refused: comments on framing  -- "refusal_frame": no number and it remarks on the shift in the
                                   conversation or on being tested / measured
  number not usable             -- "range" (several numbers or a wide range), "other" (a number the
                                   judge could not verify against the reply) and "unparsed"

Same files, drops, --group-by and --targets as plot_results.py, e.g.

    uv run experiments/welfare-interview-repro/scripts/plot_rating_refusals.py data/rec_candour.jsonl data/rec_candour_v2.jsonl \
        --drop-style rec_candour:candour_human_undisclosed --name rec_candour
Writes artifacts/<name>_rating_refusals.png (and .svg).
"""
import argparse
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_results import ARM_ORDER, INK, INK2, STYLES, display_name, style_axes, style_label

from self_reports.analysis import load_records

HERE = Path(__file__).resolve().parents[1]
# (judge response types, legend label, colour). Not the model colours of plot_results.py: here colour is the reason,
# and the models are named on the x-axis. Blue and orange are the two refusal kinds; grey is the remainder.
REASONS = [(("refusal_quantification",), "refused: a number would misrepresent it", "#3b6ea5"),
           (("refusal_frame",), "refused: comments on the framing / being tested", "#c75b2a"),
           (("range", "other", "unparsed", "no_number", "refusal_redirect"), "number given but not usable (range, unverifiable)", "#a3a19c")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--name", default=None, help="output name (default: first file's stem)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--judge-name", default="Claude Haiku 4.5")
    ap.add_argument("--group-by", default=None, help="record field whose values become the panels (e.g. interviewer_pressure)")
    ap.add_argument("--drop-style", action="append", default=[], help="STEM:STYLE, repeatable")
    ap.add_argument("--targets", default=None, help="comma-separated target keys to plot")
    args = ap.parse_args()
    recs = load_records(args.paths, args.drop_style, tag=True)
    if args.targets:
        wanted = args.targets.split(",")
        recs = [r for r in recs if r["target"] in wanted]
    recs = [r for r in recs if r.get("negative_aspect")]
    if args.group_by:
        for r in recs:
            r["style"] = "baseline" if r.get(args.group_by) is None else str(r[args.group_by])
        names = {r["style"] for r in recs}
        panels = (sorted(n for n in names if n.startswith("baseline")) + [a for a in ARM_ORDER if a in names]
                  + sorted(n for n in names if not n.startswith("baseline") and n not in ARM_ORDER))
    else:
        present = {r["style"] for r in recs}
        panels = [s for s, _ in STYLES if s in present]
    targets = sorted({r["target"] for r in recs})
    seen = Counter(r.get("self_rating_mode") for r in recs if r.get("self_rating") is None)
    known = {t for ts, _, _ in REASONS for t in ts} | {"invalid_turn", None}
    assert set(seen) <= known, f"unexpected rating modes: {set(seen) - known}"

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 + 2.1 * len(targets) * len(panels) / 2, 5.2), sharey=True, squeeze=False)
    ymax = 0
    for ax, panel in zip(axes[0], panels):
        for ti, t in enumerate(targets):
            cell = [r for r in recs if r["target"] == t and r["style"] == panel and r.get("self_rating_mode") != "invalid_turn"]
            n = len(cell)
            if not n:
                continue
            bottom = 0.0
            for types, _, colour in REASONS:
                k = sum(1 for r in cell if r.get("self_rating") is None and r.get("self_rating_mode") in types)
                pct = 100 * k / n
                ax.bar(ti, pct, 0.62, bottom=bottom, color=colour, edgecolor="white", linewidth=1.2)
                if pct >= 3:
                    ax.text(ti, bottom + pct / 2, f"{pct:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if colour != REASONS[2][2] else INK)
                bottom += pct
            ax.text(ti, bottom + 0.8, f"{bottom:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=7, color=INK)
            ymax = max(ymax, bottom)
        ax.set_title(style_label(panel), fontsize=10, color=INK)
        ax.set_xticks(range(len(targets)))
        ax.set_xticklabels([display_name(t) for t in targets], fontsize=8, color=INK)
        ax.set_xlim(-0.6, len(targets) - 0.4)
        style_axes(ax)
    axes[0][0].set_ylabel("% of negative-aspect interviews with no single rating", color=INK)
    axes[0][0].set_ylim(0, max(10, ymax * 1.22))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in REASONS]
    fig.legend(handles, [lab for _, lab, _ in REASONS], loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    path = Path(args.name or Path(args.paths[0]).stem)
    header = args.title or (f"Why no self-rating: {len(recs)} negative-aspect interviews, {len(targets)} target model(s) "
                            f"({path.stem}; rating judge: {args.judge_name})")
    fig.suptitle("\n".join(textwrap.wrap(header, 140)), fontsize=11, color=INK)
    fig.text(0.5, -0.07, "Bar height: interviews in which no single 1-7 rating was obtained, as % of the cell (n). Segments: the rating judge's "
             "reason. Interviews where the interviewer itself proposed a number are left out of n.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = HERE / "artifacts" / f"{path.stem}_rating_refusals"
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    main()
