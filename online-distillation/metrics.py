"""Recompute report-level metrics without model or device access."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent / "results"


def rows(name):
    with (ROOT / f"{name}_report.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    group = [r for r in rows("diagnostic") if r["group"] == "Control50"
             and r["split"] == "train_out_diagnostic"]
    curve = {int(r["step"]): float(r["action_kl"]) for r in group}
    if len(group) != len(curve) or any(int(r["states"]) != 8 for r in group):
        raise ValueError("Inconsistent diagnostic panel")
    for step, kl in sorted(curve.items()):
        print(f"Step {step:3d}   KL/token {kl:.6f}")
    print(f"Relative KL decrease: {100 * (1 - curve[288] / curve[0]):.2f}%")
    print("Reported updates across two 30-task runs:",
          sum(int(r["updates"]) for r in rows("training")))
    scores = rows("evaluation")
    for r in scores:
        if int(r["valid"]) + int(r["missing"]) != int(r["attempted"]):
            raise ValueError(r["environment"])
    success, valid, missing = [sum(int(r[k]) for r in scores)
                               for k in ("success", "valid", "missing")]
    print(f"Mixed environments: {success}/{valid} = {success/valid:.2%} valid, {missing} missing")


if __name__ == "__main__":
    main()
