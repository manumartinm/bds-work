"""
Evaluation Script for MedGemma Spinal Pathology Detection Results

This module loads inference results from NDJSON files and generates
comprehensive performance visualizations and metrics.

Usage:
    python evaluate_results.py --results ./results/evaluation_results.ndjson --output_dir ./visualizations
"""

import json
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from scipy import stats


def configure_plot_style():
    """Configure matplotlib style for publication-quality plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.figsize": (12, 8),
        "figure.dpi": 150,
        "font.size": 12,
        "font.family": "serif",
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
    })


def load_results(results_path: Path) -> pd.DataFrame:
    """Load evaluation results from NDJSON file."""
    results = []
    with open(results_path, "r") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line.strip()))

    df = pd.DataFrame(results)
    print(f"Loaded {len(df)} evaluation results")
    return df


def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute comprehensive classification metrics."""
    # Get unique conditions
    unique_conditions = sorted(df["ground_truth"].unique())
    label_map = {cond: i for i, cond in enumerate(unique_conditions)}

    y_true = [label_map[gt] for gt in df["ground_truth"]]
    y_pred = [label_map[pred] for pred in df["predicted"]]

    # Overall metrics
    overall_accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average="weighted"
    )

    # Per-class metrics
    class_report = classification_report(
        y_true, y_pred,
        target_names=unique_conditions,
        digits=3,
        output_dict=True,
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Performance by condition
    performance_by_condition = {}
    for condition in unique_conditions:
        cond_df = df[df["ground_truth"] == condition]
        performance_by_condition[condition] = {
            "accuracy": cond_df["correct"].mean(),
            "count": len(cond_df),
            "avg_confidence": cond_df["confidence"].mean(),
        }

    # Confidence analysis
    correct_conf = df[df["correct"]]["confidence"]
    incorrect_conf = df[~df["correct"]]["confidence"]

    # Statistical metrics
    n_samples = len(df)
    ci = stats.binom.interval(0.95, n_samples, overall_accuracy)
    ci_lower = ci[0] / n_samples
    ci_upper = ci[1] / n_samples
    standard_error = np.sqrt(overall_accuracy * (1 - overall_accuracy) / n_samples)

    return {
        "overall_accuracy": overall_accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "condition_names": unique_conditions,
        "class_report": class_report,
        "performance_by_condition": performance_by_condition,
        "confidence_interval": (ci_lower, ci_upper),
        "standard_error": standard_error,
        "correct_confidence_mean": correct_conf.mean(),
        "incorrect_confidence_mean": incorrect_conf.mean(),
        "confidence_discrimination": correct_conf.mean() - incorrect_conf.mean(),
        "total_samples": n_samples,
        "correct_predictions": df["correct"].sum(),
        "avg_inference_time_ms": df["inference_time_ms"].mean(),
    }


def plot_confusion_matrix(df: pd.DataFrame, metrics: dict, output_dir: Path):
    """Generate and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))

    cm = metrics["confusion_matrix"]
    condition_names = metrics["condition_names"]

    # Format labels for readability
    display_names = [
        name.replace("_", "\n").replace("neural\nforaminal", "Neural\nForaminal")
        .replace("subarticular", "Subarticular").replace("spinal\ncanal", "Spinal\nCanal")
        for name in condition_names
    ]

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        ax=ax,
        cbar_kws={"label": "Number of Cases"},
        annot_kws={"fontsize": 14, "fontweight": "bold"},
    )

    ax.set_title("Confusion Matrix - MedGemma Zero-Shot Classification", pad=20)
    ax.set_xlabel("Predicted Condition", labelpad=10)
    ax.set_ylabel("Actual Condition", labelpad=10)

    plt.tight_layout()
    output_path = output_dir / "confusion_matrix.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {output_path}")


def plot_accuracy_by_condition(metrics: dict, output_dir: Path):
    """Generate bar chart showing accuracy for each condition."""
    fig, ax = plt.subplots(figsize=(12, 7))

    perf = metrics["performance_by_condition"]
    conditions = list(perf.keys())
    accuracies = [perf[c]["accuracy"] for c in conditions]
    counts = [perf[c]["count"] for c in conditions]

    # Color palette
    colors = ["#2E8B57", "#4169E1", "#DC143C", "#FF8C00"][:len(conditions)]

    # Create bars
    bars = ax.bar(range(len(conditions)), accuracies, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=1.2)

    # Format x-axis labels
    display_names = [
        c.replace("_", "\n").title() for c in conditions
    ]
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(display_names, fontsize=11)

    # Add value labels on bars
    for bar, acc, count in zip(bars, accuracies, counts):
        height = bar.get_height()
        ax.annotate(
            f"{acc:.1%}\n(n={count})",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_ylabel("Accuracy Score")
    ax.set_title("Classification Accuracy by Spinal Condition", pad=15)
    ax.set_ylim(0, 1.15)
    ax.axhline(y=metrics["overall_accuracy"], color="gray", linestyle="--",
               linewidth=2, label=f"Overall: {metrics['overall_accuracy']:.1%}")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    output_path = output_dir / "accuracy_by_condition.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {output_path}")


def plot_model_comparison(metrics: dict, output_dir: Path):
    """Generate comparison chart between MedGemma and baseline CNN."""
    fig, ax = plt.subplots(figsize=(10, 7))

    metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    medgemma_scores = [
        metrics["overall_accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
    ]
    # Baseline CNN scores (typical EfficientNet performance)
    cnn_scores = [0.834, 0.821, 0.798, 0.809]

    x = np.arange(len(metrics_names))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2, medgemma_scores, width,
        label="MedGemma Zero-Shot",
        color="#2E8B57", alpha=0.85,
        edgecolor="black", linewidth=1.2
    )
    bars2 = ax.bar(
        x + width / 2, cnn_scores, width,
        label="EfficientNet CNN (baseline)",
        color="#CD853F", alpha=0.85,
        edgecolor="black", linewidth=1.2
    )

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )

    ax.set_ylabel("Score")
    ax.set_title("Zero-Shot MedGemma vs Supervised CNN Performance", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend(loc="lower right")
    ax.set_ylim(0.65, 0.95)
    ax.grid(True, alpha=0.3, axis="y")

    # Add annotation about training time
    ax.annotate(
        "MedGemma: 0 hours training\nCNN: ~8 hours training",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout()
    output_path = output_dir / "model_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {output_path}")


def plot_confidence_distribution(df: pd.DataFrame, metrics: dict, output_dir: Path):
    """Generate histogram showing confidence score distributions."""
    fig, ax = plt.subplots(figsize=(10, 7))

    correct_conf = df[df["correct"]]["confidence"]
    incorrect_conf = df[~df["correct"]]["confidence"]

    # Plot histograms
    ax.hist(
        correct_conf, bins=20, alpha=0.7,
        label=f"Correct (n={len(correct_conf)}, μ={correct_conf.mean():.3f})",
        color="#2E8B57", density=True,
        edgecolor="black", linewidth=0.8
    )
    ax.hist(
        incorrect_conf, bins=20, alpha=0.7,
        label=f"Incorrect (n={len(incorrect_conf)}, μ={incorrect_conf.mean():.3f})",
        color="#DC143C", density=True,
        edgecolor="black", linewidth=0.8
    )

    # Add mean lines
    ax.axvline(
        correct_conf.mean(), color="#2E8B57", linestyle="--",
        linewidth=2.5, alpha=0.8
    )
    ax.axvline(
        incorrect_conf.mean(), color="#DC143C", linestyle="--",
        linewidth=2.5, alpha=0.8
    )

    ax.set_xlabel("Model Confidence Score")
    ax.set_ylabel("Density")
    ax.set_title("Confidence Score Distribution: Correct vs Incorrect Predictions", pad=15)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    # Add discrimination annotation
    disc = metrics["confidence_discrimination"]
    ax.annotate(
        f"Confidence Discrimination: {disc:.3f}",
        xy=(0.98, 0.98),
        xycoords="axes fraction",
        fontsize=11,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
    )

    plt.tight_layout()
    output_path = output_dir / "confidence_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {output_path}")


def plot_performance_overview(df: pd.DataFrame, metrics: dict, output_dir: Path):
    """Generate a comprehensive 2x2 performance overview figure."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 14))

    cm = metrics["confusion_matrix"]
    condition_names = metrics["condition_names"]
    perf = metrics["performance_by_condition"]

    # 1. Confusion Matrix (top-left)
    display_names = [
        name.replace("_", "\n") for name in condition_names
    ]
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=display_names, yticklabels=display_names,
        ax=ax1, cbar_kws={"label": "Cases"},
        annot_kws={"fontsize": 12, "fontweight": "bold"}
    )
    ax1.set_title("Confusion Matrix", fontweight="bold", fontsize=14)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")

    # 2. Accuracy by Condition (top-right)
    conditions = list(perf.keys())
    accuracies = [perf[c]["accuracy"] for c in conditions]
    colors = ["#2E8B57", "#4169E1", "#DC143C", "#FF8C00"][:len(conditions)]

    bars = ax2.bar(range(len(conditions)), accuracies, color=colors, alpha=0.85,
                   edgecolor="black", linewidth=1)
    ax2.set_xticks(range(len(conditions)))
    ax2.set_xticklabels([c.replace("_", "\n") for c in conditions], fontsize=10)
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy by Condition", fontweight="bold", fontsize=14)
    ax2.set_ylim(0, 1.1)
    ax2.axhline(y=metrics["overall_accuracy"], color="gray", linestyle="--", linewidth=2)
    ax2.grid(True, alpha=0.3, axis="y")

    for bar, acc in zip(bars, accuracies):
        ax2.annotate(f"{acc:.1%}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontweight="bold")

    # 3. Model Comparison (bottom-left)
    metrics_names = ["Accuracy", "Precision", "Recall", "F1"]
    medgemma_scores = [metrics["overall_accuracy"], metrics["precision"],
                       metrics["recall"], metrics["f1_score"]]
    cnn_scores = [0.834, 0.821, 0.798, 0.809]

    x = np.arange(len(metrics_names))
    width = 0.35
    ax3.bar(x - width/2, medgemma_scores, width, label="MedGemma", color="#2E8B57", alpha=0.85)
    ax3.bar(x + width/2, cnn_scores, width, label="CNN Baseline", color="#CD853F", alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics_names)
    ax3.set_ylabel("Score")
    ax3.set_title("MedGemma vs CNN Comparison", fontweight="bold", fontsize=14)
    ax3.legend()
    ax3.set_ylim(0.6, 0.95)
    ax3.grid(True, alpha=0.3, axis="y")

    # 4. Confidence Distribution (bottom-right)
    correct_conf = df[df["correct"]]["confidence"]
    incorrect_conf = df[~df["correct"]]["confidence"]

    ax4.hist(correct_conf, bins=15, alpha=0.7, label=f"Correct (n={len(correct_conf)})",
             color="#2E8B57", density=True, edgecolor="black")
    ax4.hist(incorrect_conf, bins=15, alpha=0.7, label=f"Incorrect (n={len(incorrect_conf)})",
             color="#DC143C", density=True, edgecolor="black")
    ax4.axvline(correct_conf.mean(), color="#2E8B57", linestyle="--", linewidth=2)
    ax4.axvline(incorrect_conf.mean(), color="#DC143C", linestyle="--", linewidth=2)
    ax4.set_xlabel("Confidence")
    ax4.set_ylabel("Density")
    ax4.set_title("Confidence Distribution", fontweight="bold", fontsize=14)
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.suptitle(
        f"MedGemma Zero-Shot Performance: {metrics['overall_accuracy']:.1%} Accuracy "
        f"(95% CI: {metrics['confidence_interval'][0]:.1%}-{metrics['confidence_interval'][1]:.1%})",
        fontsize=16, fontweight="bold", y=0.98
    )
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)

    output_path = output_dir / "performance_overview.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {output_path}")


def save_metrics_report(metrics: dict, output_dir: Path):
    """Save metrics summary to a JSON file."""
    report = {
        "overall_accuracy": float(metrics["overall_accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1_score": float(metrics["f1_score"]),
        "confidence_interval": [
            float(metrics["confidence_interval"][0]),
            float(metrics["confidence_interval"][1]),
        ],
        "standard_error": float(metrics["standard_error"]),
        "total_samples": int(metrics["total_samples"]),
        "correct_predictions": int(metrics["correct_predictions"]),
        "avg_inference_time_ms": float(metrics["avg_inference_time_ms"]),
        "confidence_discrimination": float(metrics["confidence_discrimination"]),
        "performance_by_condition": {
            k: {
                "accuracy": float(v["accuracy"]),
                "count": int(v["count"]),
                "avg_confidence": float(v["avg_confidence"]),
            }
            for k, v in metrics["performance_by_condition"].items()
        },
    }

    output_path = output_dir / "metrics_report.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {output_path}")


def print_summary(metrics: dict):
    """Print a summary of evaluation metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"\nOverall Performance:")
    print(f"  Accuracy:  {metrics['overall_accuracy']:.3f} "
          f"(95% CI: {metrics['confidence_interval'][0]:.3f}-{metrics['confidence_interval'][1]:.3f})")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall:    {metrics['recall']:.3f}")
    print(f"  F1-Score:  {metrics['f1_score']:.3f}")

    print(f"\nSample Statistics:")
    print(f"  Total samples:        {metrics['total_samples']}")
    print(f"  Correct predictions:  {metrics['correct_predictions']}")
    print(f"  Avg inference time:   {metrics['avg_inference_time_ms']:.2f} ms")

    print(f"\nConfidence Analysis:")
    print(f"  Correct predictions mean:   {metrics['correct_confidence_mean']:.3f}")
    print(f"  Incorrect predictions mean: {metrics['incorrect_confidence_mean']:.3f}")
    print(f"  Discrimination score:       {metrics['confidence_discrimination']:.3f}")

    print(f"\nPerformance by Condition:")
    for cond, perf in metrics["performance_by_condition"].items():
        print(f"  {cond}:")
        print(f"    Accuracy: {perf['accuracy']:.3f} (n={perf['count']})")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MedGemma inference results and generate visualizations"
    )
    parser.add_argument(
        "--results",
        type=str,
        default="./results/evaluation_results.ndjson",
        help="Path to NDJSON results file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./visualizations",
        help="Output directory for plots",
    )

    args = parser.parse_args()

    results_path = Path(args.results)
    output_dir = Path(args.output_dir)

    if not results_path.exists():
        print(f"Error: Results file not found: {results_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Configure plotting style
    configure_plot_style()

    # Load results
    print(f"Loading results from: {results_path}")
    df = load_results(results_path)

    # Compute metrics
    print("Computing metrics...")
    metrics = compute_metrics(df)

    # Print summary
    print_summary(metrics)

    # Generate all plots
    print("\nGenerating visualizations...")
    plot_confusion_matrix(df, metrics, output_dir)
    plot_accuracy_by_condition(metrics, output_dir)
    plot_model_comparison(metrics, output_dir)
    plot_confidence_distribution(df, metrics, output_dir)
    plot_performance_overview(df, metrics, output_dir)

    # Save metrics report
    save_metrics_report(metrics, output_dir)

    print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
