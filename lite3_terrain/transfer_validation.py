"""Second, prospectively frozen seed draw for the existing Lite3 transfer protocol."""
import argparse
import importlib.util
from pathlib import Path
import sys


def _isolated_panel():
    # The original 4900-series protocol remains importable and unchanged in this process.
    path = Path(__file__).with_name("transfer_panel.py")
    name = f"{__package__}._transfer_5200_core"
    spec = importlib.util.spec_from_file_location(name, path)
    panel = importlib.util.module_from_spec(spec)
    sys.modules[name] = panel
    spec.loader.exec_module(panel)
    panel.VERSION = "lite3_transfer_5200_v1"
    panel.SEEDS = (52000013, 52000067, 52000121, 52000173)
    panel.EXPECTED = {(layout, seed) for layout in panel.LAYOUTS for seed in panel.SEEDS}
    return panel


_panel = _isolated_panel()
_original_spec = _panel.protocol_spec
_original_trial = _panel.record_trial


def protocol_spec():
    spec = _original_spec()
    spec["physical_files"]["transfer_validation.py"] = _panel.file_hash(Path(__file__), text=True)
    return spec


def record_trial(job):
    # Spawned workers import this wrapper, so every child uses the same seed table.
    return _original_trial(job)


_panel.protocol_spec = protocol_spec
_panel.record_trial = record_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--lock", type=Path, required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--policy-root", type=Path, required=True)
    run.add_argument("--module", default="finish_control")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1)
    compare = commands.add_parser("compare")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        _panel.freeze(args.out)
    elif args.command == "run":
        _panel.run(args)
    else:
        _panel.compare(args)


if __name__ == "__main__":
    main()

