"""Command-line entry points for the BrainWeb experiments."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .brainweb import MODALITIES, SLICES, fetch, load_volume


def _plan(args):
    if args.command == "fit":
        return [(args.modality, args.slice, args.variant)]
    if args.command == "ablate":
        # All three ablation panels (Figs. 6–8) match row 2 in Figs. 9–11.
        return [(m, 2, v) for m in MODALITIES for v in ("mse", "mse-ssim", "desn")]
    return [(m, r, "desn") for m in MODALITIES for r in range(1, len(SLICES) + 1)]


def _summary(results, path):
    fields = ("psnr", "ssim", "ie", "ag")
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["modality", "variant", "slice", "z", "steps", *fields])
        groups = {}
        for row in results:
            values = [row["metrics"][k] for k in fields]
            key = row["modality"], row["variant"]
            writer.writerow([*key, row["slice"], row["z"], row["steps"], *values])
            groups.setdefault(key, []).append(values)
        for key, values in groups.items():
            if len(values) == 4:
                writer.writerow([*key, "Average", "", results[0]["steps"], *np.mean(values, axis=0)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("fetch", "Download or verify all three BrainWeb volumes"),
        ("fit", "Optimize one slice"),
        ("benchmark", "Run the 12 DESN fits for Figs. 9–11"),
        ("ablate", "Run the 9 loss ablations for Figs. 6–8"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--data", type=Path, default=Path("data/brainweb"))
        if name == "fetch":
            continue
        if name == "fit":
            p.add_argument("--modality", required=True, choices=MODALITIES)
            p.add_argument("--slice", required=True, type=int, choices=range(1, 5),
                           help="Row in Figs. 9–11, starting at 1")
            p.add_argument("--variant", choices=("mse", "mse-ssim", "desn"), default="desn")
        p.add_argument("--output", type=Path, default=Path("runs") / name)
        p.add_argument("--steps", type=int, default=50000, help="Total steps including resumed steps")
        p.add_argument("--save-every", type=int, default=1000)
        p.add_argument("--seed", type=int, default=42, help="Model and fixed input seed")
        p.add_argument("--ie-gradient", choices=("linear", "none"), default="linear")
    args = parser.parse_args()
    if args.command == "fetch":
        for m in MODALITIES:
            print("Verified", fetch(args.data, m), flush=True)
        return

    from .experiment import STEPS, run_case

    if not 1 <= args.steps <= STEPS or args.save_every < 1:
        parser.error("Use 1–50000 steps and a positive checkpoint interval")
    if not 0 <= args.seed < 2**31:
        parser.error("Seed must be in [0, 2**31)")
    plan = _plan(args)
    volumes = {m: load_volume(args.data, m) for m in dict.fromkeys(case[0] for case in plan)}
    results = [run_case(volumes[m], m, row, v, args) for m, row, v in plan]
    label = args.command
    if args.command == "fit":
        label = "%s-%d-%s" % plan[0]
    summary = args.output / ("%s-%d.csv" % (label, args.steps))
    _summary(results, summary)
    print("Local measurements:", summary)


if __name__ == "__main__":
    main()
