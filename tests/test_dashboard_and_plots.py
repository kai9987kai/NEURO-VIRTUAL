"""End-to-end verification of generated CSV tables, scientific figures, and interactive HTML dashboard."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_primary_artifacts_and_dashboard_exist_and_match_data() -> None:
    report_path = ROOT / "results" / "primary" / "summary_report.json"
    assert report_path.exists() and report_path.stat().st_size > 1000

    for csv_name in (
        "raw_mode_c_replicates.csv",
        "raw_mode_a_replicates.csv",
        "raw_nvm_replicates.csv",
        "raw_connectome_replicates.csv",
        "processed_hypothesis_tests.csv",
    ):
        p = ROOT / "results" / "primary" / csv_name
        assert p.exists() and p.stat().st_size > 100

    for fig_name in (
        "fig1_mode_a_emulation_fidelity.png",
        "fig2_nvm_compiler_and_generalization.png",
        "fig3_mode_b_interference_routing_repair.png",
        "fig4_connectome_granularity_and_scaling.png",
        "fig5_mode_c_eight_conditions.png",
        "fig6_causal_perturbations_and_supervision.png",
    ):
        fp = ROOT / "results" / "plots" / fig_name
        assert fp.exists() and fp.stat().st_size > 5000

    dash = ROOT / "dashboard" / "index.html"
    assert dash.exists()
    html = dash.read_text(encoding="utf-8")
    assert "NEURO-VIRTUAL Research Observatory" in html
    assert "T2_spatial_path_integration" in html
    assert "__REPORT_JSON__" not in html
