"""Generate publication-style metrics and robustness figures from one/many benchmark CSVs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_csvs(paths: list[str], output: str):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    data = pd.concat([pd.read_csv(p).assign(run=Path(p).parent.name) for p in paths], ignore_index=True)
    data = data.query("status == 'ok'")
    if data.empty:
        raise ValueError("No successful rows in the provided metrics CSVs")
    by_method = data.groupby("method", as_index=False)["iou"].agg(["mean", "std", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(by_method["method"], by_method["mean"], yerr=by_method["std"].fillna(0), capsize=4)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Mean IoU ± std. dev."); ax.set_title("Guided segmentation: average IoU")
    fig.tight_layout(); fig.savefig(out / "iou_by_method.png", dpi=160); plt.close(fig)
    if "box_jitter" in data and data["box_jitter"].nunique() > 1:
        curves = data.groupby(["box_jitter", "method"], as_index=False)["iou"].mean()
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for method, group in curves.groupby("method"):
            ax.plot(100 * group["box_jitter"], group["iou"], marker="o", label=method)
        ax.set_ylim(0, 1.05); ax.set_xlabel("Box perturbation (% of box dimension)")
        ax.set_ylabel("Mean IoU"); ax.set_title("Sensitivity to prompt error"); ax.legend()
        fig.tight_layout(); fig.savefig(out / "prompt_robustness.png", dpi=160); plt.close(fig)
    if "gt_area_px" in data:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for method, group in data.groupby("method"):
            ax.scatter(group["gt_area_px"], group["iou"], s=11, alpha=.35, label=method)
        ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlabel("GT object area at evaluation resolution (px²)")
        ax.set_ylabel("IoU"); ax.legend(); ax.set_title("Mask accuracy versus object size")
        fig.tight_layout(); fig.savefig(out / "iou_vs_area.png", dpi=160); plt.close(fig)
    print(f"Charts written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", nargs="+", help="metrics.csv paths from experiment outputs")
    p.add_argument("--output", default="results/charts")
    a = p.parse_args()
    plot_csvs(a.csv, a.output)
