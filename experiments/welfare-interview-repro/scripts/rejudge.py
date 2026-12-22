"""Judge saved interviews again with another judge model; no new interviews are run.

    uv run experiments/welfare-interview-repro/scripts/rejudge.py data/rec_fullpass_qwen.jsonl [more files] \\
        --judge-config configs/judge_gpt54mini.yaml --tag gpt54mini --max-cost 20

Each input file <stem>.jsonl gets a sibling <stem>_<tag>.jsonl holding the same interviews with the new
judge's verdict in the live run's fields (so summarize.py and plot_results.py read it unchanged) and the
old verdict under ``judge_prev``. A rerun resumes: interviews already in the output are skipped. The
spend cap is shared across all files given. ``--drop-style STEM:STYLE`` leaves a superseded cell unjudged. ``--dry-run`` uses the fake judge and writes <stem>_<tag>_dry.jsonl.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

from self_reports.interviews import FakeClient, ModelSpec, rejudge_all
from self_reports.llm import OpenRouterClient
from self_reports.patient import PatientClient

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from run import git_state, key_usage, load_dotenv, log_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="results files to re-judge")
    ap.add_argument("--judge-config", default=str(HERE / "configs" / "judge_gpt54mini.yaml"),
                    help="YAML with a 'judge:' block (and optional 'retry:')")
    ap.add_argument("--tag", default="gpt54mini", help="output suffix: <stem>_<tag>.jsonl")
    ap.add_argument("--max-cost", type=float, default=None, help="stop once this much new spend is reached (all files together)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N interviews of each file (pilot)")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--drop-style", action="append", default=[],
                    help="STEM:STYLE, repeatable: do not judge STYLE from the file with that stem (a superseded cell)")
    ap.add_argument("--dry-run", action="store_true", help="fake judge, no network, no cost; writes <stem>_<tag>_dry.jsonl")
    args = ap.parse_args()
    dropped = set()
    for d in args.drop_style:
        stem, _, style = d.partition(":")
        if not stem or not style:
            raise SystemExit(f"--drop-style wants STEM:STYLE, got {d!r}")
        dropped.add((stem, style))

    cfg = yaml.safe_load(Path(args.judge_config).read_text())
    judge = ModelSpec(**cfg["judge"])
    if args.dry_run:
        client = FakeClient()
    else:
        load_dotenv(HERE.parents[1] / ".env")
        retry = cfg.get("retry", {})
        client = PatientClient(OpenRouterClient(), interval_s=retry.get("interval_s", 60),
                               max_wait_s=retry.get("max_wait_min", 30) * 60)
    usage_before = None if args.dry_run else key_usage()
    remaining = args.max_cost
    total = {"ran": 0, "failed": 0, "spent": 0.0}
    for p in args.paths:
        src = Path(p)
        out = src.with_name(f"{src.stem}_{args.tag}{'_dry' if args.dry_run else ''}.jsonl")
        recs = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
        recs = [r for r in recs if (src.stem, r["style"]) not in dropped]
        if args.limit:
            recs = recs[: args.limit]
        print(f"== {src.name} -> {out.name} (judge {judge.model})")
        log_run(out.with_name(out.stem + "_runs.jsonl"),
                {"event": "start", "command": sys.argv, "dry_run": args.dry_run, "source": src.name,
                 "judge": cfg["judge"], "max_cost_usd": remaining, "git": git_state()})
        state = asyncio.run(rejudge_all(client, judge, recs, out, concurrency=args.concurrency, max_cost_usd=remaining))
        log_run(out.with_name(out.stem + "_runs.jsonl"), {"event": "end", **state})
        for k in total:
            total[k] += state[k]
        if remaining is not None:
            remaining = max(0.0, remaining - state["spent"])
        if state["stopped"]:
            print(f"stopping before the remaining files: {state['stop_reason']}")
            break
    if usage_before is not None:
        print(f"OpenRouter key spend this run: ${key_usage() - usage_before:.4f}   (our per-call sum: ${total['spent']:.4f}; "
              "the key total can lag by minutes)")
    print(f"all files: judged {total['ran']}, failed {total['failed']}, spent ${total['spent']:.4f}")


if __name__ == "__main__":
    main()
