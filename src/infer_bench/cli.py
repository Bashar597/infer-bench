"""The infer-bench command."""

import argparse
import json
import sys


def _parser():
    parser = argparse.ArgumentParser(prog="infer-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, help, needs_config=False):
        command = commands.add_parser(name, help=help)
        command.add_argument("--out", default="results", help="folder for results (default: results)")
        if needs_config:
            command.add_argument("--config", required=True, help="YAML file, see configs/")
        return command

    add("env", "save GPU, driver and package versions to env.json")
    add("run", "measure every setting in a config; skips the ones already measured", needs_config=True)
    quality = add("quality", "compare the answers and perplexity of each precision", needs_config=True)
    quality.add_argument("--precisions", nargs="+", default=["fp16", "int8"], help="must include fp16, the reference")
    add("plot", "draw the charts")
    add("report", "print the result tables as Markdown")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    # Imported here so that --help stays fast.
    if args.command == "env":
        from .runner import save_environment

        print(json.dumps(save_environment(args.out), indent=2))
    elif args.command == "run":
        from .config import load_config
        from .runner import run_sweep

        run_sweep(load_config(args.config), args.out)
    elif args.command == "quality":
        from .config import load_config
        from .quality import run_quality

        if "fp16" not in args.precisions:
            parser.error("--precisions must include fp16")
        run_quality(load_config(args.config), args.out, args.precisions)
    elif args.command == "plot":
        from .plot import plot_all

        plot_all(args.out)
    elif args.command == "report":
        from .report import print_report

        print_report(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
