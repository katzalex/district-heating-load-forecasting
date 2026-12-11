import json

from heating_forecast.benchmark import cli_main, load_benchmark_config
from heating_forecast.plotting import generate_all_figures
from heating_forecast.synthetic import get_project_root


def test_benchmark_config_and_cli_dry_run(capsys):
    root = get_project_root()
    cfg = load_benchmark_config(root / "configs" / "benchmark.yaml")
    assert cfg["evaluation"]["horizons"] == [1, 24]

    cli_main(["--dry-run"])
    out = capsys.readouterr().out
    assert "Resolved District Heating Benchmark Plan" in out


def test_generate_all_figures_into_tmp(tmp_path):
    root = get_project_root()
    paths = generate_all_figures(
        config_path=root / "configs" / "benchmark.yaml",
        results_dir=tmp_path / "results",
        out_dir=tmp_path / "assets",
    )
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 20_000
    assert (tmp_path / "results" / "synthetic_benchmark_summary.csv").exists()
    assert (tmp_path / "results" / "nwp_sensitivity.csv").exists()


def test_demo_notebook_is_clean_and_nda_free():
    nb_path = get_project_root() / "notebooks" / "demo_district_heating.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        assert "google.colab" not in src
        assert "/content/" not in src
        assert "master_new" not in src
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
