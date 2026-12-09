"""Plot per-entity F1 from the saved serving-path evaluation metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "metrics" / "serving_crf.json"
GAZETTEER_PATH = ROOT / "metrics" / "serving_crf_gazetteer.json"
OUTPUT_PATH = ROOT / "figures" / "f1_by_type.png"
ENTITY_TYPES = ("art", "eve", "geo", "gpe", "nat", "org", "per", "tim")


def load_metrics(path):
    if not path.exists():
        raise FileNotFoundError(f"Required metrics file not found: {path}")
    with open(path, encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def main():
    baseline = load_metrics(BASELINE_PATH)
    gazetteer = load_metrics(GAZETTEER_PATH)
    entity_types = sorted(
        ENTITY_TYPES,
        key=lambda entity_type: baseline["per_type"][entity_type]["f1-score"],
        reverse=True,
    )
    baseline_f1 = [baseline["per_type"][entity_type]["f1-score"]
                   for entity_type in entity_types]
    gazetteer_f1 = [gazetteer["per_type"][entity_type]["f1-score"]
                    for entity_type in entity_types]

    figure, axis = plt.subplots(figsize=(8, 5))
    positions = list(range(len(entity_types)))
    bar_height = 0.36
    baseline_bars = axis.barh(
        [position - bar_height / 2 for position in positions],
        baseline_f1,
        height=bar_height,
        color="#386cb0",
        label="Baseline",
    )
    gazetteer_bars = axis.barh(
        [position + bar_height / 2 for position in positions],
        gazetteer_f1,
        height=bar_height,
        color="#f28e2b",
        label="With name gazetteer",
    )

    axis.bar_label(baseline_bars, fmt="%.2f", padding=4, fontsize=9)
    axis.bar_label(gazetteer_bars, fmt="%.2f", padding=4, fontsize=9)
    axis.set_yticks(positions, [entity_type.upper() for entity_type in entity_types])
    axis.invert_yaxis()
    axis.set_xlim(0, 1.08)
    axis.set_xlabel("F1")
    axis.set_title("Entity F1 by type - baseline vs rejected name gazetteer")
    axis.grid(axis="x", linestyle=":", alpha=0.4)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", frameon=False)
    figure.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=150)
    plt.close(figure)
    print(f"Saved {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
