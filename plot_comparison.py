
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

results = pd.read_csv(
    ROOT_DIR / "final_model_comparison.csv"
)

metrics = ["precision@5", "recall@5", "ndcg@5"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, metric in zip(axes, metrics):
    data = results.sort_values(metric, ascending=True)

    ax.barh(data["model"], data[metric])
    ax.set_title(metric.upper())
    ax.set_xlabel("Score")
    ax.set_xlim(0, max(data[metric]) * 1.15)
    ax.grid(axis="x", alpha=0.25)

plt.suptitle("Movie Recommendation Model Comparison", fontsize=15)
plt.tight_layout()

output_dir = ROOT_DIR / "images"
output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Graph saved successfully!")
