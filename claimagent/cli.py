"""Command line entry point.

  claimagent stage <name> --run <sweep_id|path>     run one stage
  claimagent pipeline --run <sweep_id|path> [--from identify]   run stages in order
  claimagent stats --run <sweep_id|path>            latency per stage and cost
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import replace

from .config import get_settings
from .instrument import stage_timer, summarize
from .runs import Run
from .stages import STAGE_ORDER


def run_stage(name: str, run: Run, settings) -> dict:
    if name not in STAGE_ORDER:
        raise SystemExit(f"Unknown stage {name!r}. Stages: {', '.join(STAGE_ORDER)}")
    module = importlib.import_module(f"claimagent.stages.{name}")
    # A run for another country (locale comparison) is timed under its own label so it does not replace the real one.
    sweep_country = (run.read_json("sweep.json", default={}) or {}).get("country", settings.country).upper()
    label = name if settings.country.upper() == sweep_country else f"{name}_{settings.country.upper()}"
    with stage_timer(run, label):
        return module.run(run, settings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="claimagent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stage = sub.add_parser("stage", help="run one pipeline stage")
    p_stage.add_argument("name", choices=STAGE_ORDER)
    p_stage.add_argument("--run", required=True)
    p_stage.add_argument("--country", help="override COUNTRY for this run (e.g. US for the locale comparison)")

    p_pipe = sub.add_parser("pipeline", help="run stages in order")
    p_pipe.add_argument("--run", required=True)
    p_pipe.add_argument("--from", dest="start", choices=STAGE_ORDER, default=STAGE_ORDER[0])
    p_pipe.add_argument("--to", dest="end", choices=STAGE_ORDER, default=STAGE_ORDER[-1])
    p_pipe.add_argument("--country")

    p_stats = sub.add_parser("stats", help="latency per stage and cost per sweep")
    p_stats.add_argument("--run", required=True)

    args = parser.parse_args(argv)
    run = Run.open(args.run)
    settings = get_settings()
    if getattr(args, "country", None):
        settings = replace(settings, country=args.country.upper())

    if args.cmd == "stage":
        print(json.dumps(run_stage(args.name, run, settings), indent=2, ensure_ascii=False)[:4000])
    elif args.cmd == "pipeline":
        names = STAGE_ORDER[STAGE_ORDER.index(args.start): STAGE_ORDER.index(args.end) + 1]
        for name in names:
            print(f"== {name}", file=sys.stderr)
            try:
                run_stage(name, run, settings)
                if name == "price" and settings.compare_country.upper() != settings.country.upper():
                    print(f"== price ({settings.compare_country}, locale comparison)", file=sys.stderr)
                    run_stage("price", run, replace(settings, country=settings.compare_country.upper()))
            except NotImplementedError as e:  # stages still being built: skip, assemble treats them as empty
                print(f"   skipped: {e}", file=sys.stderr)
        print(json.dumps(summarize(run), indent=2))
    elif args.cmd == "stats":
        print(json.dumps(summarize(run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
