"""Configuration sanity checks (step 0)."""
import yaml

from wall.config import CONFIG_DIR, PROJECT_ROOT, load_labels, load_splits


def test_protocol_defaults():
    lab = load_labels()
    assert lab["smyth"]["slowdown_threshold"] == 0.25
    assert lab["smyth"]["min_sustained_km"] == 5
    assert lab["threshold_surface"]["slowdown"] == [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    assert lab["threshold_surface"]["sustained_km"] == [5, 10]
    assert lab["peers"]["min_runners_per_group"] == 200
    assert lab["mixture"]["fit_on"] == "training_editions"


def test_split_years_disjoint_and_training_first():
    sp = load_splits()["temporal"]
    val, test = set(sp["validation_years"]), set(sp["test_years"])
    assert not val & test
    assert sp["train_max_year"] < min(val | test)


def test_blinding_lifted_by_d21_but_feasibility_guard_kept():
    sp = load_splits()
    bl = sp["blinding"]
    assert bl["project01_plan_frozen"] is True
    assert bl["project01_plan_tag"] == "p01-analysis-plan-v1"
    assert str(bl["project01_plan_commit"]) == "2a39b43"
    guard = sp["feasibility_guard"]
    assert guard["model_performance_outside_training"] is False
    assert guard["label_parameters_from"] == "training"
    assert sp["loro"]["min_positives_per_held_out_race"] == 100


def test_paths_template_has_required_keys():
    tpl = yaml.safe_load((CONFIG_DIR / "paths.example.yaml").read_text(encoding="utf-8"))
    assert {"core_dir", "person_ids_dir"} <= set(tpl["pace_notes"])
    assert "results_core" in tpl["project01"]


def test_gitignore_protects_data_and_local_paths():
    lines = {l.strip() for l in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    for entry in ["data/", "config/paths.yaml", "outputs/**/*.parquet", ".env*", "!.env.example", "local/",
                  "CLAUDE.md", "*.docx"]:
        assert entry in lines, entry


def test_labels_frozen_with_d25_parameters():
    from wall.config import load_labels
    c = load_labels()
    assert c["frozen"] is True
    w = c["wall_v2"]
    assert w["delta"] == 0.25 and w["gamma"] == 0.125 and w["gamma"] == w["gamma_factor"] * w["delta"]
    assert w["delta_grid"] == [0.10, 0.1054, 0.15, 0.20, 0.25, 0.30]
    assert c["mixture"]["keep_soft_label"] is False
    assert c["wall_felt30"]["role"] == "descriptive"


def test_splits_frozen_with_confirmed_holdout_years():
    sp = load_splits()
    assert sp["frozen"] is True
    t = sp["temporal"]
    assert t["train_max_year"] == 2019 and t["validation_years"] == [2021, 2022]
    assert t["test_years"] == [2023, 2024, 2025, 2026]
