
import numpy as np
import pytest

from src.preprocessing import DatasetSplit
from src.tuning.grid_search import grid_search_validation
from src.tuning import run_experiments as runner


def make_toy_split(seed):
    return DatasetSplit(
        X_train=np.array([[10.0], [11.0]]),
        X_val=np.array([[0.0], [1.0], [2.0], [3.0]]),
        X_test=np.array([[100.0], [101.0]]),
        y_train=np.array([0, 0]),
        y_val=np.array([0, 0, 1, 1]),
        y_test=np.array([1, 0]),
        seed=seed,
    )


def toy_scorer_factory(direction=1):
    def _score(X_train, X_eval):
        # Fail if the tuner accidentally evaluates test observations.
        assert np.max(X_eval[:, 0]) <= 3.0
        return direction * X_eval[:, 0]

    return _score


def test_selects_highest_validation_ap():
    splits = {
        42: make_toy_split(42),
        123: make_toy_split(123),
    }

    result = grid_search_validation(
        scorer_factory=toy_scorer_factory,
        param_grid={"direction": [-1, 1]},
        splits=splits,
    )

    assert result["best_params"] == {"direction": 1}
    assert result["best_validation"]["mean"]["ap"] == pytest.approx(1.0)
    assert len(result["history"]) == 2


def test_rejects_empty_splits():
    with pytest.raises(ValueError):
        grid_search_validation(
            toy_scorer_factory,
            {"direction": [-1, 1]},
            {},
        )

def test_parameter_grids():
    assert runner.build_parameter_grid(
        "lof", "thyroid", 6
    ) == {"min_pts": [10, 20, 30, 40, 50, 75, 100, 150]}

    assert runner.build_parameter_grid(
        "pca", "thyroid", 6
    ) == {"n_components": [1, 2, 3, 4, 5]}

    assert runner.build_parameter_grid(
        "knn", "thyroid", 6
    ) == {"k": [10, 20, 30, 40, 50, 75, 100, 150]}

    assert runner.build_parameter_grid(
        "pca", "cardio", 21
    ) == {"n_components": [1, 2, 4, 6, 8, 12, 15]}

    assert runner.build_parameter_grid(
        "pca", "creditcard", 29
    ) == {"n_components": [1, 2, 5, 10, 15, 20, 25]}


def test_runner_on_synthetic_data(monkeypatch):
    rng = np.random.default_rng(42)

    X = rng.normal(size=(300, 6))
    y = np.array([0] * 240 + [1] * 60)

    # Create a small group of anomalous observations.
    X[y == 1] += 4.0

    def fake_loader(name, **kwargs):
        assert name == "thyroid"
        return X, y

    monkeypatch.setattr(
        runner, "load_dataset", fake_loader
    )

    result = runner.run_validation_experiments(
        "thyroid",
        "knn",
        seeds=(42, 123),
    )

    assert result["n_samples"] == 300
    assert result["n_features"] == 6
    assert result["seeds"] == [42, 123]
    assert set(result["results_by_seed"]) == {"42", "123"}

    for seed_result in result["results_by_seed"].values():
        assert seed_result["best_params"]["k"] in [
            10, 20, 30, 40, 50, 75, 100, 150
        ]
        assert 0.0 <= seed_result["best_validation"]["ap"] <= 1.0
        assert len(seed_result["history"]) == 8


def test_rejects_unknown_model():
    with pytest.raises(ValueError):
        runner.run_validation_experiments(
            "thyroid", "unknown"
        )


def test_run_test_experiments_and_summary_tables(monkeypatch, tmp_path):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 6))
    y = np.array([0] * 240 + [1] * 60)
    X[y == 1] += 4.0

    def fake_loader(name, **kwargs):
        return X, y

    monkeypatch.setattr(runner, "load_dataset", fake_loader)

    raw_dir = tmp_path / "raw_scores"
    test_report = runner.run_test_experiments(
        "thyroid",
        "knn",
        seeds=(42, 123),
        raw_scores_dir=raw_dir,
    )

    assert test_report["dataset"] == "thyroid"
    assert test_report["model"] == "knn"
    assert test_report["n_test"] == 60
    assert test_report["n_test_anomalies"] == 12
    assert set(test_report["results_by_seed"]) == {"42", "123"}
    assert set(test_report["summary"]) == {"mean", "std"}

    for seed in ("42", "123"):
        entry = test_report["results_by_seed"][seed]
        assert entry["runtime_sec"] >= 0.0
        assert entry["n_test"] == 60
        assert entry["n_test_anomalies"] == 12
        assert set(entry["test_metrics"]) == {"ap", "roc_auc", "precision_at_1pct", "precision_at_n"}
        npz_path = tmp_path / "raw_scores" / f"thyroid_knn_seed{seed}.npz"
        assert npz_path.is_file()
        with np.load(npz_path) as data:
            assert data["y_test"].shape == data["scores"].shape
            assert data["y_test"].shape[0] == 60

    csv_path, md_path = runner.write_summary_tables([test_report], tmp_path / "test")
    assert csv_path.is_file() and csv_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "n_test_anomalies" in csv_text and "precision_at_1pct_mean" in csv_text
    md_text = md_path.read_text(encoding="utf-8")
    assert "thyroid" in md_text and "knn" in md_text and "Precision@1%" in md_text and "n_test_anomalies" in md_text


def test_run_all_benchmarks_smoke(monkeypatch, tmp_path):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 6))
    y = np.array([0] * 240 + [1] * 60)
    X[y == 1] += 4.5

    monkeypatch.setattr(runner, "load_dataset", lambda name, **kwargs: (X, y))

    reports = runner.run_all_benchmarks(
        datasets=("thyroid",),
        models=("knn", "pca"),
        seeds=(42, 123),
        validation_dir=tmp_path / "validation",
        test_dir=tmp_path / "test",
        raw_scores_dir=tmp_path / "raw_scores",
        reuse_validation=False,
    )

    assert len(reports) == 2
    assert (tmp_path / "validation" / "thyroid_knn.json").is_file()
    assert (tmp_path / "test" / "thyroid_pca.json").is_file()
    assert (tmp_path / "test" / "summary_table.csv").is_file()
    assert (tmp_path / "test" / "summary_table.md").is_file()