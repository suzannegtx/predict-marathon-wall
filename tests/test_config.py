"""Configuration sanity checks (step 0)."""
import yaml

from wall.config import CONFIG_DIR, PROJECT_ROOT, load_labels, load_splits


def test_labels_not_frozen_during_feasibility():
    lab = load_labels()
    assert lab["frozen"] is False
    # delta and gamma come from the mixture on training editions (F5); never set before checkpoint 4
    assert lab["wall_v2"]["delta"] is None
    assert lab["wall_v2"]["gamma"] is None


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
    for entry in ["data/", "config/paths.yaml", "outputs/**/*.parquet", ".env"]:
        assert entry in lines, entry
