import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.neighbors import LocalOutlierFactor

from baselines.isolation_forest import make_isolation_forest_scorer
from baselines.knn_distance import make_knn_scorer
from baselines.pca_recon import make_pca_scorer
from src.evaluator import make_lof_scorer

DATASET_ORDER: tuple[str, ...] = ("thyroid", "cardio", "creditcard")
MODEL_ORDER: tuple[str, ...] = ("lof", "knn", "pca", "isolation_forest")

DATASET_LABELS: dict[str, str] = {
    "thyroid": "ODDS Thyroid (n=3,772, d=6)",
    "cardio": "ADBench Cardio (n=1,831, d=21)",
    "creditcard": "Credit Card Fraud (n=284,807, d=29)",
}

DATASET_SHORT_LABELS: dict[str, str] = {
    "thyroid": "Thyroid",
    "cardio": "Cardio",
    "creditcard": "Credit Card",
}

MODEL_LABELS: dict[str, str] = {
    "lof": "LOF (Ours)",
    "knn": "k-NN Distance",
    "pca": "PCA Recon.",
    "isolation_forest": "Isolation Forest",
}

MODEL_STYLES: dict[str, dict[str, Any]] = {
    "lof": {"color": "#0072B2", "linestyle": "-", "linewidth": 2.3, "zorder": 4},
    "knn": {"color": "#E69F00", "linestyle": "--", "linewidth": 1.8, "zorder": 3},
    "pca": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.8, "zorder": 2},
    "isolation_forest": {"color": "#D55E00", "linestyle": ":", "linewidth": 2.0, "zorder": 3},
}


def _configure_matplotlib_style() -> None:
    """Apply clean publication styling compatible with PDF slides and LaTeX."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    """Export figure as both 300 DPI PNG and vector PDF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_seed_curve_data(
    test_report: dict[str, Any],
    raw_scores_dir: Path,
    dataset: str,
    model: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load per-seed (y_test, scores) arrays from raw_scores npz archives."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for seed_str, entry in test_report["results_by_seed"].items():
        npz_path = Path(entry.get("raw_scores_path", ""))
        if not npz_path.is_file():
            npz_path = raw_scores_dir / f"{dataset}_{model}_seed{seed_str}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing raw scores archive '{npz_path}'.")
        with np.load(npz_path) as data:
            pairs.append((np.asarray(data["y_test"], dtype=np.int64), np.asarray(data["scores"], dtype=np.float64)))
    return pairs


def _compute_interpolated_curves(
    seed_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    grid_points: int = 501,
) -> dict[str, Any]:
    """Interpolate per-seed PR and ROC curves onto common grids for mean +/- std bands."""
    grid = np.linspace(0.0, 1.0, grid_points)
    pr_curves = []
    roc_curves = []
    aps = []
    aucs = []
    pos_rates = []

    for y_true, scores in seed_pairs:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        # sklearn returns recall descending from 1.0 to 0.0; reverse for np.interp
        recall_rev = recall[::-1]
        precision_rev = precision[::-1]
        pr_interp = np.interp(grid, recall_rev, precision_rev)
        pr_curves.append(pr_interp)

        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_interp = np.interp(grid, fpr, tpr)
        roc_interp[0] = 0.0
        roc_curves.append(roc_interp)

        aps.append(float(average_precision_score(y_true, scores)))
        aucs.append(float(roc_auc_score(y_true, scores)))
        pos_rates.append(float(np.mean(y_true == 1)))

    pr_stack = np.vstack(pr_curves)
    roc_stack = np.vstack(roc_curves)

    return {
        "grid": grid,
        "pr_mean": np.mean(pr_stack, axis=0),
        "pr_std": np.std(pr_stack, axis=0),
        "roc_mean": np.mean(roc_stack, axis=0),
        "roc_std": np.std(roc_stack, axis=0),
        "ap_mean": float(np.mean(aps)),
        "ap_std": float(np.std(aps)),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "pos_rate": float(np.mean(pos_rates)),
    }


def _draw_pr_roc_pair(
    ax_pr: plt.Axes,
    ax_roc: plt.Axes,
    dataset: str,
    model_stats: dict[str, dict[str, Any]],
    models: Sequence[str],
    *,
    show_title: bool = True,
) -> None:
    """Draw PR and ROC mean +/- std curves for one dataset onto a pair of axes."""
    pos_rate = next(iter(model_stats.values()))["pos_rate"]

    for model in models:
        stats = model_stats[model]
        style = MODEL_STYLES[model]
        label_base = MODEL_LABELS[model]
        grid = stats["grid"]

        pr_lo = np.clip(stats["pr_mean"] - stats["pr_std"], 0.0, 1.0)
        pr_hi = np.clip(stats["pr_mean"] + stats["pr_std"], 0.0, 1.0)
        ax_pr.plot(
            grid,
            stats["pr_mean"],
            label=f"{label_base} ({stats['ap_mean']:.3f} ± {stats['ap_std']:.3f})",
            **style,
        )
        ax_pr.fill_between(grid, pr_lo, pr_hi, color=style["color"], alpha=0.14)

        roc_lo = np.clip(stats["roc_mean"] - stats["roc_std"], 0.0, 1.0)
        roc_hi = np.clip(stats["roc_mean"] + stats["roc_std"], 0.0, 1.0)
        ax_roc.plot(
            grid,
            stats["roc_mean"],
            label=f"{label_base} ({stats['auc_mean']:.3f} ± {stats['auc_std']:.3f})",
            **style,
        )
        ax_roc.fill_between(grid, roc_lo, roc_hi, color=style["color"], alpha=0.14)

    pos_label = f"Random ({pos_rate:.4f})" if pos_rate < 0.01 else f"Random ({pos_rate:.3f})"
    ax_pr.axhline(
        pos_rate,
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        alpha=0.75,
        label=pos_label,
    )
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax_roc.plot([0.0, 1.0], [0.0, 1.0], color="#666666", linestyle="--", linewidth=1.0, alpha=0.75, label="Random (0.500)")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", frameon=True, framealpha=0.9)

    if show_title:
        ds_title = DATASET_LABELS.get(dataset, dataset)
        ax_pr.set_title(f"{ds_title} — Precision-Recall")
        ax_roc.set_title(f"{ds_title} — ROC")


def plot_pr_roc_curves(
    test_dir: Path = Path("results/test"),
    raw_scores_dir: Path = Path("results/raw_scores"),
    output_dir: Path = Path("results/figures"),
    datasets: Sequence[str] = DATASET_ORDER,
    models: Sequence[str] = MODEL_ORDER,
) -> list[Path]:
    """Generate per-dataset and combined 3x2 PR & ROC curve figures (mean +/- std across seeds)."""
    _configure_matplotlib_style()
    test_dir = Path(test_dir)
    raw_scores_dir = Path(raw_scores_dir)
    saved_paths: list[Path] = []

    all_stats: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset in datasets:
        model_stats: dict[str, dict[str, Any]] = {}
        for model in models:
            test_report = _load_json(test_dir / f"{dataset}_{model}.json")
            seed_pairs = _load_seed_curve_data(test_report, raw_scores_dir, dataset, model)
            model_stats[model] = _compute_interpolated_curves(seed_pairs)
        all_stats[dataset] = model_stats

        fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        _draw_pr_roc_pair(ax_pr, ax_roc, dataset, model_stats, models)
        fig.tight_layout()
        saved_paths.extend(_save_figure(fig, output_dir, f"pr_roc_curves_{dataset}"))

    if len(datasets) > 1:
        fig, axes = plt.subplots(len(datasets), 2, figsize=(12.2, 4.1 * len(datasets)))
        for row_idx, dataset in enumerate(datasets):
            ax_pr, ax_roc = axes[row_idx]
            _draw_pr_roc_pair(ax_pr, ax_roc, dataset, all_stats[dataset], models)
        fig.suptitle(
            "Held-Out Test Precision-Recall & ROC Curves (Mean ± Std Across 5 Seeds)",
            fontsize=13,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        saved_paths.extend(_save_figure(fig, output_dir, "pr_roc_overview"))

    return saved_paths


def plot_minpts_sensitivity(
    validation_dir: Path = Path("results/validation"),
    output_dir: Path = Path("results/figures"),
    datasets: Sequence[str] = DATASET_ORDER,
    core_range: tuple[int, int] = (10, 50),
) -> list[Path]:
    """Plot validation Average Precision sensitivity across MinPts for custom LOF."""
    _configure_matplotlib_style()
    validation_dir = Path(validation_dir)

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.8 * len(datasets), 4.4), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for idx, (ax, dataset) in enumerate(zip(axes, datasets)):
        val_report = _load_json(validation_dir / f"{dataset}_lof.json")
        min_pts_grid = list(val_report["parameter_grid"]["min_pts"])

        # Collect per-seed AP trajectories aligned with min_pts_grid
        ap_matrix = []
        for seed_entry in val_report["results_by_seed"].values():
            ap_by_param = {
                int(item["params"]["min_pts"]): float(item["mean"]["ap"])
                for item in seed_entry["history"]
            }
            ap_matrix.append([ap_by_param[k] for k in min_pts_grid])

        ap_arr = np.asarray(ap_matrix, dtype=np.float64)
        ap_mean = np.mean(ap_arr, axis=0)
        ap_std = np.std(ap_arr, axis=0)

        ax.axvspan(
            core_range[0],
            core_range[1],
            color="#F0E442",
            alpha=0.22,
            label=f"Core grid [{core_range[0]}, {core_range[1]}]",
        )
        ax.axvline(core_range[0], color="#B7950B", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.axvline(core_range[1], color="#B7950B", linestyle=":", linewidth=1.0, alpha=0.8)

        ax.plot(
            min_pts_grid,
            ap_mean,
            color="#0072B2",
            marker="o",
            markersize=5.5,
            linewidth=2.2,
            label="Mean Validation AP",
        )
        ax.fill_between(
            min_pts_grid,
            np.clip(ap_mean - ap_std, 0.0, 1.0),
            np.clip(ap_mean + ap_std, 0.0, 1.0),
            color="#0072B2",
            alpha=0.18,
            label="± 1 Std (5 seeds)",
        )

        best_idx = int(np.argmax(ap_mean))
        best_k = min_pts_grid[best_idx]
        best_ap = float(ap_mean[best_idx])
        ax.scatter([best_k], [best_ap], color="#D55E00", s=85, zorder=5, marker="*", label=f"Peak MinPts={best_k}")

        low_curve = best_ap < 0.15
        offset_xy = (0, 14) if low_curve else (0, -28 if idx == 0 else -30)
        va_align = "bottom" if low_curve else "center"
        legend_loc = "upper left" if (low_curve and best_k >= 100) else "lower right"

        ax.annotate(
            f"Peak: {best_k}\n({best_ap:.3f})",
            xy=(best_k, best_ap),
            xytext=offset_xy,
            textcoords="offset points",
            ha="center",
            va=va_align,
            fontsize=8.5,
            fontweight="bold",
            color="#B03A2E",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#D55E00", "alpha": 0.9},
        )

        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.set_xlabel("MinPts")
        if idx == 0:
            ax.set_ylabel("Validation Average Precision (AP)")
        ax.set_xticks(min_pts_grid)
        ax.tick_params(axis="x", rotation=35)
        ax.set_ylim(0.0, min(1.0, float(np.max(ap_mean + ap_std)) + 0.12))
        ax.legend(loc=legend_loc, frameon=True, framealpha=0.9, fontsize=8)

    fig.suptitle(
        "LOF Validation AP Sensitivity Across MinPts (Mean ± Std, 5 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, output_dir, "minpts_sensitivity")


def _make_tie_free_varying_density_split(
    seed: int = 42,
    n_train_per_cluster: int = 60,
    n_eval_per_cluster: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Create tie-free varying-density (X_train, X_eval) splits with local and global outliers."""
    rng = np.random.default_rng(seed)
    dense_train = rng.normal(loc=(0.0, 0.0), scale=0.15, size=(n_train_per_cluster, 2))
    sparse_train = rng.normal(loc=(15.0, 15.0), scale=2.5, size=(n_train_per_cluster, 2))
    X_train = np.vstack([dense_train, sparse_train])

    dense_eval = rng.normal(loc=(0.0, 0.0), scale=0.15, size=(n_eval_per_cluster, 2))
    sparse_eval = rng.normal(loc=(15.0, 15.0), scale=2.5, size=(n_eval_per_cluster, 2))
    outliers = np.array(
        [
            [1.6, 1.4],
            [-1.5, 1.3],
            [1.8, -1.2],
            [27.5, 26.0],
            [-7.5, 19.0],
        ],
        dtype=np.float64,
    )
    X_eval = np.vstack([dense_eval, sparse_eval, outliers])
    return X_train, X_eval


def plot_sklearn_parity_and_runtime(
    output_dir: Path = Path("results/figures"),
    *,
    parity_min_pts: int = 20,
    runtime_sizes: Sequence[int] = (250, 500, 1000, 2000, 4000),
    runtime_d: int = 10,
    runtime_k: int = 20,
    seed: int = 42,
) -> list[Path]:
    """
    Generate Figure 1:
    Left: Custom inductive (novelty=True) LOF vs -sklearn.score_samples parity scatter & residual inset.
    Right: Empirical wall-clock runtime scaling across sample sizes N.
    """
    _configure_matplotlib_style()

    # 1. Inductive parity check on tie-free varying-density synthetic split
    X_train_parity, X_eval_parity = _make_tie_free_varying_density_split(seed=seed)
    inductive_scorer = make_lof_scorer(min_pts=parity_min_pts, novelty=True)
    our_lof = inductive_scorer(X_train_parity, X_eval_parity)

    sk_lof_model = LocalOutlierFactor(
        n_neighbors=parity_min_pts, metric="euclidean", novelty=True
    )
    sk_lof_model.fit(X_train_parity)
    sklearn_lof = -sk_lof_model.score_samples(X_eval_parity)

    residuals = our_lof - sklearn_lof
    max_abs_diff = float(np.max(np.abs(residuals)))

    # 2. Runtime scaling benchmark
    rng = np.random.default_rng(seed)
    timing_records: dict[str, list[float]] = {
        "lof_ours": [],
        "lof_sklearn": [],
        "knn": [],
        "pca": [],
        "isolation_forest": [],
    }
    n_pca = min(5, runtime_d - 1)

    for n in runtime_sizes:
        X_tr = rng.normal(size=(n, runtime_d))
        X_ev = rng.normal(size=(n, runtime_d))

        # Custom inductive LOF (fit on X_tr, score X_ev)
        lof_scorer = make_lof_scorer(min_pts=runtime_k, novelty=True)
        t0 = time.perf_counter()
        _ = lof_scorer(X_tr, X_ev)
        timing_records["lof_ours"].append(time.perf_counter() - t0)

        # scikit-learn inductive LOF (fit on X_tr, score_samples X_ev)
        t0 = time.perf_counter()
        sk_rt = LocalOutlierFactor(
            n_neighbors=runtime_k, metric="euclidean", novelty=True
        ).fit(X_tr)
        _ = sk_rt.score_samples(X_ev)
        timing_records["lof_sklearn"].append(time.perf_counter() - t0)

        # Baselines (fit on X_tr, score X_ev)
        knn_scorer = make_knn_scorer(k=runtime_k)
        t0 = time.perf_counter()
        _ = knn_scorer(X_tr, X_ev)
        timing_records["knn"].append(time.perf_counter() - t0)

        pca_scorer = make_pca_scorer(n_components=n_pca)
        t0 = time.perf_counter()
        _ = pca_scorer(X_tr, X_ev)
        timing_records["pca"].append(time.perf_counter() - t0)

        if_scorer = make_isolation_forest_scorer(
            n_estimators=100,
            max_samples=min(256, n),
            random_state=seed,
        )
        t0 = time.perf_counter()
        _ = if_scorer(X_tr, X_ev)
        timing_records["isolation_forest"].append(time.perf_counter() - t0)

    fig, (ax_par, ax_rt) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Left panel: parity scatter + residual inset
    lims = [
        min(float(np.min(our_lof)), float(np.min(sklearn_lof))) * 0.95,
        max(float(np.max(our_lof)), float(np.max(sklearn_lof))) * 1.05,
    ]
    ax_par.plot(lims, lims, color="#444444", linestyle="--", linewidth=1.3, label="Identity (y = x)")
    ax_par.scatter(
        sklearn_lof,
        our_lof,
        s=28,
        alpha=0.82,
        color="#0072B2",
        edgecolors="white",
        linewidths=0.4,
        label=f"Eval points (n_eval={len(X_eval_parity)}, n_train={len(X_train_parity)}, MinPts={parity_min_pts})",
        zorder=3,
    )
    ax_par.set_xlim(lims)
    ax_par.set_ylim(lims)
    ax_par.set_xlabel("scikit-learn Inductive LOF (-score_samples)")
    ax_par.set_ylabel("Custom Inductive LOF Score")
    ax_par.set_title("scikit-learn Inductive Parity (novelty=True, Tie-Free)")
    ax_par.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax_par.text(
        0.04,
        0.74,
        f"max |Δ| = {max_abs_diff:.2e}\n(threshold ≤ 1.00e-10)",
        transform=ax_par.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8F9F9", "edgecolor": "#0072B2", "alpha": 0.92},
    )

    ax_inset = ax_par.inset_axes([0.50, 0.12, 0.46, 0.30])
    ax_inset.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax_inset.scatter(
        np.arange(len(residuals)),
        residuals,
        s=10,
        color="#D55E00",
        alpha=0.8,
    )
    ax_inset.set_title("Residuals (Ours − sklearn)", fontsize=8)
    ax_inset.tick_params(labelsize=7)
    ax_inset.yaxis.get_offset_text().set_fontsize(7)

    # Right panel: log-log runtime scaling
    n_arr = np.asarray(runtime_sizes, dtype=np.float64)
    rt_styles = [
        ("lof_ours", "LOF (Ours, O(N²) matrix)", "#0072B2", "o", "-"),
        ("lof_sklearn", "scikit-learn LOF", "#56B4E9", "s", "-"),
        ("knn", "k-NN Distance", "#E69F00", "^", "--"),
        ("pca", "PCA Reconstruction", "#009E73", "D", "-."),
        ("isolation_forest", "Isolation Forest", "#D55E00", "v", ":"),
    ]
    for key, label, color, marker, ls in rt_styles:
        ax_rt.loglog(
            n_arr,
            timing_records[key],
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0 if key == "lof_ours" else 1.6,
            markersize=5.5,
            label=label,
        )

    # Reference O(N^2) slope anchored near Custom LOF at the middle N
    mid_idx = len(n_arr) // 2
    ref_quad = timing_records["lof_ours"][mid_idx] * (n_arr / n_arr[mid_idx]) ** 2
    ax_rt.loglog(
        n_arr,
        ref_quad,
        color="#777777",
        linestyle="--",
        linewidth=1.1,
        alpha=0.7,
        label="O(N²) reference slope",
    )

    ax_rt.set_xlabel("Sample Size N (d=10, k=MinPts=20)")
    ax_rt.set_ylabel("Wall-Clock Runtime (s)")
    ax_rt.set_title("Empirical Runtime Scaling Comparison")
    ax_rt.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8)

    fig.tight_layout()
    return _save_figure(fig, output_dir, "sklearn_parity_and_runtime")


def plot_benchmark_summary_bars(
    test_dir: Path = Path("results/test"),
    output_dir: Path = Path("results/figures"),
    datasets: Sequence[str] = DATASET_ORDER,
    models: Sequence[str] = MODEL_ORDER,
) -> list[Path]:
    """Generate grouped bar chart comparing Test AP, ROC-AUC, and Precision@1% Budget across models & datasets."""
    _configure_matplotlib_style()
    test_dir = Path(test_dir)

    records: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset in datasets:
        for model in models:
            records[(dataset, model)] = _load_json(test_dir / f"{dataset}_{model}.json")["summary"]

    metrics_spec = [
        ("ap", "Test Average Precision (AP)"),
        ("roc_auc", "Test ROC-AUC"),
        ("precision_at_1pct", "Test Precision@1% Budget"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    x = np.arange(len(datasets), dtype=np.float64)
    n_models = len(models)
    bar_width = 0.8 / n_models

    for ax_idx, (ax, (metric_key, metric_title)) in enumerate(zip(axes, metrics_spec)):
        for m_idx, model in enumerate(models):
            offset = (m_idx - (n_models - 1) / 2.0) * bar_width
            means = [float(records[(ds, model)]["mean"][metric_key]) for ds in datasets]
            stds = [float(records[(ds, model)]["std"][metric_key]) for ds in datasets]
            color = MODEL_STYLES[model]["color"]

            bars = ax.bar(
                x + offset,
                means,
                width=bar_width * 0.92,
                yerr=stds,
                capsize=3,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.92,
                label=MODEL_LABELS[model] if ax_idx == 0 else None,
                error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
            )
            for bar, mean_val, std_val in zip(bars, means, stds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(1.08, bar.get_height() + std_val + 0.02),
                    f"{mean_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=45,
                )

        ax.set_title(metric_title)
        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_SHORT_LABELS.get(ds, ds) for ds in datasets])
        ax.set_ylim(0.0, 1.18)
        if ax_idx == 0:
            ax.set_ylabel("Score (Mean ± Std, 5 Seeds)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(models),
        frameon=True,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.suptitle(
        "Held-Out Test Benchmark Summary Across Datasets and Models",
        fontsize=13,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout()
    return _save_figure(fig, output_dir, "benchmark_summary_bars")


def generate_all_figures(
    *,
    validation_dir: Path = Path("results/validation"),
    test_dir: Path = Path("results/test"),
    raw_scores_dir: Path = Path("results/raw_scores"),
    output_dir: Path = Path("results/figures"),
    datasets: Sequence[str] = DATASET_ORDER,
    models: Sequence[str] = MODEL_ORDER,
) -> list[Path]:
    """Generate all four presentation and report figure sets in PNG (300 DPI) and PDF."""
    paths: list[Path] = []
    paths.extend(
        plot_pr_roc_curves(
            test_dir=test_dir,
            raw_scores_dir=raw_scores_dir,
            output_dir=output_dir,
            datasets=datasets,
            models=models,
        )
    )
    paths.extend(
        plot_minpts_sensitivity(
            validation_dir=validation_dir,
            output_dir=output_dir,
            datasets=datasets,
        )
    )
    paths.extend(plot_sklearn_parity_and_runtime(output_dir=output_dir))
    paths.extend(
        plot_benchmark_summary_bars(
            test_dir=test_dir,
            output_dir=output_dir,
            datasets=datasets,
            models=models,
        )
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export 300 DPI PNG and vector PDF figures for presentation slides and LaTeX report."
    )
    parser.add_argument("--validation-dir", type=Path, default=Path("results/validation"))
    parser.add_argument("--test-dir", type=Path, default=Path("results/test"))
    parser.add_argument("--raw-scores-dir", type=Path, default=Path("results/raw_scores"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    generated = generate_all_figures(
        validation_dir=args.validation_dir,
        test_dir=args.test_dir,
        raw_scores_dir=args.raw_scores_dir,
        output_dir=args.output_dir,
    )
    print(f"Generated {len(generated)} figure files in {args.output_dir}:")
    for p in generated:
        print(f" - {p}")


if __name__ == "__main__":
    main()
