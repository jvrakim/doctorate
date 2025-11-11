"""
This script runs the analysis for the Laplace, Ensemble, and Posterior models.

It loads the trained models, runs the analysis for each model, and then plots
the combined results.
"""

from pathlib import Path
import torch
import argparse
import numpy as np
from typing import Dict, Any
from datetime import datetime

# Laplace imports
from src.training_methods.laplace.metric_utils import LaplaceMetric
from src.training_methods.laplace.analysis_utils import LaplaceAnalyzer

# Ensemble imports
from src.training_methods.ensemble.metric_utils import EnsembleMetric
from src.training_methods.ensemble.analysis_utils import EnsembleAnalyzer

# Posterior imports
from src.training_methods.posterior.metric_utils import PosteriorMetric
from src.training_methods.posterior.analysis_utils import PosteriorAnalyzer

# For plotting
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(fromfile_prefix_chars="@")

parser.add_argument(
    "--laplace_path",
    type=Path,
    required=True,
    help="path to the laplace experiment directory",
)
parser.add_argument(
    "--ensemble_path",
    type=Path,
    required=True,
    help="path to the ensemble experiment directory",
)
parser.add_argument(
    "--posterior_path",
    type=Path,
    required=True,
    help="path to the posterior experiment directory",
)
parser.add_argument(
    "--results_path",
    type=Path,
    default="/home/user/results",
    help="path to save images",
)
args = parser.parse_args()


def _parse_dataset_name(dir_name: str) -> tuple[str, str] | None:
    """Parses a directory name like 'name_test_data_date'."""
    parts = dir_name.rsplit("_test_data_", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return None


def _get_latest_datasets(path: Path) -> dict[str, str]:
    """Gets the latest dataset names from a directory."""
    datasets = {}
    test_results_path = path / "test_results"
    if not test_results_path.is_dir():
        return {}

    for d in test_results_path.iterdir():
        if d.is_dir():
            parsed = _parse_dataset_name(d.name)
            if parsed:
                name, date_str = parsed
                try:
                    current_date = datetime.strptime(date_str, "%Y-%m-%d-%H-%M")
                    if name not in datasets or current_date > datasets[name][1]:
                        datasets[name] = (d.name, current_date)
                except ValueError:
                    # Ignore directories that don't match the date format
                    pass
    return {name: full_name for name, (full_name, _) in datasets.items()}


def find_common_datasets(
    laplace_path: Path, ensemble_path: Path, posterior_path: Path
) -> list[Dict[str, str]]:
    """
    Finds the common test datasets between the three models.
    It considers the naming scheme 'dataset_name_test_data_date'
    and handles duplicates by choosing the newest dataset.

    Args:
        laplace_path (Path): The path to the Laplace experiment directory.
        ensemble_path (Path): The path to the Ensemble experiment directory.
        posterior_path (Path): The path to the Posterior experiment directory.

    Returns:
        list[Dict[str, str]]: A list of dictionaries, each containing the
                            'name' of the dataset and the full directory names
                            for 'laplace', 'ensemble', and 'posterior'.
    """
    laplace_datasets = _get_latest_datasets(laplace_path)
    ensemble_datasets = _get_latest_datasets(ensemble_path)
    posterior_datasets = _get_latest_datasets(posterior_path)

    common_dataset_names = list(
        laplace_datasets.keys()
        & ensemble_datasets.keys()
        & posterior_datasets.keys()
    )

    result = []
    for name in common_dataset_names:
        result.append(
            {
                "name": name,
                "laplace": laplace_datasets[name],
                "ensemble": ensemble_datasets[name],
                "posterior": posterior_datasets[name],
            }
        )

    return result


def plot_combined_results(
    analyzers: Dict[str, Any], results_path: Path, dataset_name: str,
    training_hadronic_model: str, split: str,
):
    """
    Plots the combined results of the analysis.

    Args:
        analyzers (dict): A dictionary of analyzer objects, where the keys are
            the model names and the values are the analyzer objects.
        results_path (str): The path to save the plots to.
        dataset_name (str): The name of the dataset being analyzed.
    """
    colors = ["#0077BB", "#EE7733", "#009988"]
    alpha = 0.9
    fontsize = 18
    figsize = (10, 6)
    model_names = list(analyzers.keys())

    # Create a directory for the dataset
    dataset_results_path = results_path / (dataset_name + "_" + training_hadronic_model + "_" + split)
    dataset_results_path.mkdir(exist_ok=True)

    # Calibration Curve
    plt.figure(figsize=figsize)
    ax1 = plt.subplot(111)
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.7, label="Perfect Calibration")

    n_bins = 20
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    bin_centers = (bin_lowers + bin_uppers) / 2
    total_bar_width = 0.8 * (1.0 / n_bins)
    individual_bar_width = total_bar_width / len(model_names)

    for i, (name, analyzer_obj) in enumerate(analyzers.items()):
        accuracies, confidences_in_bins = analyzer_obj.get_calibration_curve(
            n_bins=n_bins
        )
        offset = (i - len(model_names) / 2 + 0.5) * individual_bar_width
        ax1.bar(
            bin_centers + offset,
            accuracies,
            width=individual_bar_width,
            color=colors[i],
            alpha=alpha,
            edgecolor="black",
            linewidth=0.5,
            label=name,
        )

    ax1.set_xticks(bin_boundaries[::2])
    ax1.set_xticklabels(
        [f"{x:.2f}" for x in bin_boundaries[::2]], rotation=45, ha="right"
    )
    ax1.set_xticks(bin_boundaries[1::2], minor=True)
    ax1.set_xlabel("Confidence", fontsize=fontsize + 3)
    ax1.set_ylabel("Accuracy", fontsize=fontsize + 3)
    ax1.set_title("Calibration Curve", fontsize=fontsize + 4)
    ax1.legend(fontsize=fontsize)
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(
        dataset_results_path / "combined_calibration_curve.pdf",
        dpi=150,
        format="pdf",
    )
    plt.close()

    # ROC Curve
    plt.figure(figsize=figsize)
    for i, (name, analyzer_obj) in enumerate(analyzers.items()):
        fpr, tpr, roc_auc = analyzer_obj.get_roc_curve()
        plt.plot(
            fpr,
            tpr,
            color=colors[i],
            lw=3,
            label=f"{name} (AUC = {roc_auc:.3f})",
        )

    plt.plot(
        [0, 1],
        [0, 1],
        color="navy",
        lw=3,
        linestyle="--",
        label="Random Classifier",
    )
    plt.plot(
        [0, 0, 1],
        [0, 1, 1],
        color="green",
        lw=3,
        linestyle=":",
        label="Perfect Classifier",
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)", fontsize=fontsize + 3)
    plt.ylabel("True Positive Rate (TPR)", fontsize=fontsize + 3)
    plt.xticks(fontsize=fontsize + 2)
    plt.yticks(fontsize=fontsize + 2)
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=fontsize + 4)
    plt.legend(fontsize=fontsize, loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        dataset_results_path / "combined_roc_curve.pdf",
        dpi=150,
        format="pdf",
    )
    plt.close()

    # Risk-Coverage Curve
    plt.figure(figsize=figsize)
    for i, (name, analyzer_obj) in enumerate(analyzers.items()):
        coverages, risks, rc_auc = analyzer_obj.get_risk_coverage_curve()
        plt.plot(
            coverages,
            risks,
            color=colors[i],
            lw=3,
            label=f"{name} (AUC = {rc_auc:.3f})",
        )

    plt.xlabel("Coverage", fontsize=fontsize + 3)
    plt.ylabel("Risk", fontsize=fontsize + 3)
    plt.title("Risk-Coverage Curve", fontsize=fontsize + 4)
    plt.xticks(fontsize=fontsize + 2)
    plt.yticks(fontsize=fontsize + 2)
    plt.legend(fontsize=fontsize)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        dataset_results_path / "combined_risk_coverage_curve.pdf",
        dpi=150,
        format="pdf",
    )
    plt.close()

    # Print metrics
    for name, analyzer_obj in analyzers.items():
        print(f"\n{name} Metrics for {dataset_name}:")
        for key, value in analyzer_obj.results.items():
            if isinstance(value, (float, int, np.float32, np.float64)):
                print(f"  {key}: {value:.4f}")


if __name__ == "__main__":

    device = "cpu"

    laplace_path = args.laplace_path
    ensemble_path = args.ensemble_path
    posterior_path = args.posterior_path

    assert laplace_path.stem.split("_")[2] == ensemble_path.stem.split("_")[2] == posterior_path.stem.split("_")[2] \
        , "Training hadronic models must be the same for all three paths."
    assert laplace_path.stem.split("_")[3] == ensemble_path.stem.split("_")[3] == posterior_path.stem.split("_")[3] \
        , "Data split must be the same for all three paths."

    training_hadronic_model = laplace_path.stem.split("_")[2]
    split = laplace_path.stem.split("_")[3]

    if "simplified" in laplace_path:
        split = split + "_simplified"
        assert "simplified" in ensemble_path and "simplified" in posterior_path, \
            "All paths must be for simplified models if one is."

    common_datasets_info = find_common_datasets(
        laplace_path, ensemble_path, posterior_path
    )

    for dataset_info in common_datasets_info:
        dataset_name = dataset_info["name"]
        print(f"\n--- Analyzing Dataset: {dataset_name} ---")

        analyzers = {}

        # Load results
        laplace_raw_results = torch.load(
            laplace_path / "test_results" / dataset_info["laplace"] / "test_results.pt", weights_only=False
        )
        ensemble_raw_results = torch.load(
            ensemble_path / "test_results" / dataset_info["ensemble"] / "test_results.pt", weights_only=False
        )
        posterior_raw_results = torch.load(
            posterior_path / "test_results" / dataset_info["posterior"] / "test_results.pt", weights_only=False
        )

        # Calculate metrics
        la_metric = LaplaceMetric(device)
        laplace_results = la_metric.get_metrics(
            samples=laplace_raw_results["predictions"],
            target=laplace_raw_results["targets"],
            ids=laplace_raw_results["ids"],
        )

        e_metric = EnsembleMetric(device=device)
        ensemble_results = e_metric.get_metrics(
            probs=ensemble_raw_results["probs"],
            individual_probs=ensemble_raw_results["individual_probs"],
            ids=ensemble_raw_results["ids"],
            target=ensemble_raw_results["targets"],
        )

        post_metric = PosteriorMetric(device)
        post_results = post_metric.get_metrics(
            alphas=posterior_raw_results["alphas"],
            ids=posterior_raw_results["ids"],
            target=posterior_raw_results["targets"],
        )

        # Create analyzers
        analyzers["Laplace"] = LaplaceAnalyzer(laplace_results)
        analyzers["Ensemble"] = EnsembleAnalyzer(ensemble_results)
        analyzers["Posterior"] = PosteriorAnalyzer(post_results)

        plot_combined_results(analyzers, args.results_path, dataset_name, training_hadronic_model, split)
