"""Run the complete experiment from a terminal. See Module 8."""
import argparse
from pathlib import Path
from safety_lab import (load_splits, setup_experiment, ensure_models, select_model,
                        robustness_report, final_test, write_json)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "tutorial", "full"], default="tutorial")
    parser.add_argument("--output", default="btbb_artifacts")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    if args.final_test and args.profile != "full":
        parser.error("--final-test requires --profile full")
    root = Path(args.output) / args.profile
    splits = load_splits(args.profile)
    manifest = setup_experiment(splits, root, args.profile, args.max_length, args.batch_size)
    ensure_models(splits, root, manifest)
    selection, grid = select_model(splits, root)
    grid.to_csv(root / "threshold_grid.csv", index=False)
    robust = robustness_report(splits, root, manifest, selection)
    report = {"experiment": manifest, "selection": selection, "robustness": robust,
              "test": final_test(splits, root, manifest, selection) if args.final_test else None}
    write_json(root / "research_report.json", report)
    print(f"Aggregate results saved in {root.resolve()}")

if __name__ == "__main__":
    main()
