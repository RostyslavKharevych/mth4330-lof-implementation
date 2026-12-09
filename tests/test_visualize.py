import json
from pathlib import Path

import numpy as np

from src.evaluation.visualize import (
    generate_all_figures,
    plot_benchmark_summary_bars,
    plot_minpts_sensitivity,
    plot_pr_roc_curves,
    plot_sklearn_parity_and_runtime,
)


def _create_synthetic_results(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create minimal synthetic validation, test, and raw_scores artifacts."""
    val_dir = base_dir / "validation"
    test_dir = base_dir / "test"
    raw_dir = base_dir / "raw_scores"
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    datasets = ("thyroid", "cardio")
    models = ("lof", "knn")
    min_pts_grid = [10, 20, 30, 40, 50, 75]
    seeds = [42, 123]

    for ds in datasets:
        for model in models:
            val_by_seed = {}
            test_by_seed = {}
            aps, aucs, p1s, pns, rts = [], [], [], [], []
            for seed in seeds:
                y_test = np.array([0] * 40 + [1] * 10, dtype=np.int64)
                scores = np.concatenate([
                    rng.normal(0.0, 0.5, size=40),
                    rng.normal(2.5 if model == "lof" else 1.8, 0.5, size=10),
                ])
                npz_path = raw_dir / f"{ds}_{model}_seed{seed}.npz"
                np.savez_compressed(npz_path, y_test=y_test, scores=scores, seed=np.int64(seed))

                history = [
                    {
                        "params": {"min_pts": k} if model == "lof" else {"k": k},
                        "mean": {"ap": 0.5 + 0.004 * k, "roc_auc": 0.85, "precision_at_1pct": 0.8, "precision_at_n": 0.6},
                        "std": {"ap": 0.0, "roc_auc": 0.0, "precision_at_1pct": 0.0, "precision_at_n": 0.0},
                    }
                    for k in min_pts_grid
                ]
                val_by_seed[str(seed)] = {
                    "best_params": {"min_pts": 40} if model == "lof" else {"k": 40},
                    "best_validation": {"ap": 0.78, "roc_auc": 0.90, "precision_at_1pct": 0.85, "precision_at_n": 0.70},
                    "history": history,
                }
                ap = float(0.75 + rng.uniform(-0.02, 0.02))
                auc = float(0.88 + rng.uniform(-0.02, 0.02))
                p1 = float(0.80 + rng.uniform(-0.05, 0.05))
                pn = float(0.65 + rng.uniform(-0.05, 0.05))
                rt = 0.01
                aps.append(ap)
                aucs.append(auc)
                p1s.append(p1)
                pns.append(pn)
                rts.append(rt)

                test_by_seed[str(seed)] = {
                    "best_params": {"min_pts": 40} if model == "lof" else {"k": 40},
                    "n_test": 50,
                    "n_test_anomalies": 10,
                    "validation_metrics": val_by_seed[str(seed)]["best_validation"],
                    "test_metrics": {"ap": ap, "roc_auc": auc, "precision_at_1pct": p1, "precision_at_n": pn},
                    "runtime_sec": rt,
                    "raw_scores_path": str(npz_path),
                }

            with (val_dir / f"{ds}_{model}.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "dataset": ds,
                        "model": model,
                        "n_samples": 250,
                        "n_features": 6,
                        "seeds": seeds,
                        "parameter_grid": {"min_pts": min_pts_grid} if model == "lof" else {"k": min_pts_grid},
                        "selection_metric": "ap",
                        "results_by_seed": val_by_seed,
                    },
                    f,
                )

            with (test_dir / f"{ds}_{model}.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "dataset": ds,
                        "model": model,
                        "n_samples": 250,
                        "n_features": 6,
                        "n_test": 50,
                        "n_test_anomalies": 10,
                        "seeds": seeds,
                        "selection_metric": "ap",
                        "results_by_seed": test_by_seed,
                        "summary": {
                            "mean": {
                                "ap": float(np.mean(aps)),
                                "roc_auc": float(np.mean(aucs)),
                                "precision_at_1pct": float(np.mean(p1s)),
                                "precision_at_n": float(np.mean(pns)),
                                "runtime_sec": float(np.mean(rts)),
                            },
                            "std": {
                                "ap": float(np.std(aps)),
                                "roc_auc": float(np.std(aucs)),
                                "precision_at_1pct": float(np.std(p1s)),
                                "precision_at_n": float(np.std(pns)),
                                "runtime_sec": float(np.std(rts)),
                            },
                        },
                    },
                    f,
                )

    return val_dir, test_dir, raw_dir


def _assert_nonempty_files(paths: list[Path]) -> None:
    assert len(paths) >= 2
    for path in paths:
        assert path.is_file(), f"Expected figure file '{path}' to exist."
        assert path.stat().st_size > 0, f"Expected figure file '{path}' to be non-empty."


def test_plot_pr_roc_and_summary_bars_and_minpts(tmp_path: Path) -> None:
    val_dir, test_dir, raw_dir = _create_synthetic_results(tmp_path)
    fig_dir = tmp_path / "figures"

    pr_roc_paths = plot_pr_roc_curves(
        test_dir=test_dir,
        raw_scores_dir=raw_dir,
        output_dir=fig_dir,
        datasets=("thyroid", "cardio"),
        models=("lof", "knn"),
    )
    _assert_nonempty_files(pr_roc_paths)
    assert (fig_dir / "pr_roc_curves_thyroid.png").is_file()
    assert (fig_dir / "pr_roc_curves_thyroid.pdf").is_file()
    assert (fig_dir / "pr_roc_overview.png").is_file()
    assert (fig_dir / "pr_roc_overview.pdf").is_file()

    minpts_paths = plot_minpts_sensitivity(
        validation_dir=val_dir,
        output_dir=fig_dir,
        datasets=("thyroid", "cardio"),
    )
    _assert_nonempty_files(minpts_paths)
    assert (fig_dir / "minpts_sensitivity.png").is_file()
    assert (fig_dir / "minpts_sensitivity.pdf").is_file()

    bar_paths = plot_benchmark_summary_bars(
        test_dir=test_dir,
        output_dir=fig_dir,
        datasets=("thyroid", "cardio"),
        models=("lof", "knn"),
    )
    _assert_nonempty_files(bar_paths)
    assert (fig_dir / "benchmark_summary_bars.png").is_file()
    assert (fig_dir / "benchmark_summary_bars.pdf").is_file()


def test_plot_sklearn_parity_and_runtime_smoke(tmp_path: Path) -> None:
    fig_dir = tmp_path / "figures"
    paths = plot_sklearn_parity_and_runtime(
        output_dir=fig_dir,
        parity_min_pts=10,
        runtime_sizes=(50, 100, 200),
        runtime_d=6,
        runtime_k=10,
    )
    _assert_nonempty_files(paths)
    assert (fig_dir / "sklearn_parity_and_runtime.png").is_file()
    assert (fig_dir / "sklearn_parity_and_runtime.pdf").is_file()


def test_generate_all_figures_respects_custom_dirs(monkeypatch, tmp_path: Path) -> None:
    val_dir, test_dir, raw_dir = _create_synthetic_results(tmp_path)
    fig_dir = tmp_path / "figures_all"

    orig_parity = plot_sklearn_parity_and_runtime
    monkeypatch.setattr(
        "src.evaluation.visualize.plot_sklearn_parity_and_runtime",
        lambda output_dir=fig_dir: orig_parity(
            output_dir=output_dir,
            parity_min_pts=10,
            runtime_sizes=(50, 100),
            runtime_d=6,
            runtime_k=10,
        ),
    )

    paths = generate_all_figures(
        validation_dir=val_dir,
        test_dir=test_dir,
        raw_scores_dir=raw_dir,
        output_dir=fig_dir,
        datasets=("thyroid", "cardio"),
        models=("lof", "knn"),
    )
    _assert_nonempty_files(paths)
