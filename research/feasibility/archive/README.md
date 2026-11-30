# Archive — superseded by D25

These aggregated tables (training editions, no row-level content) come from the first F5 run at
checkpoint 4, with the mixture-derived δ = 0.1054 (γ = 0.0527) and the soft label π. **Superseded by D25**
(2026-11-29): the mixture assumption is not met, δ = 0.25, γ = 0.125 are frozen, and π is dropped. They are
kept for the record only; current results are in `outputs/tables/` (`f5_*`, `f6_*`) and
`research/feasibility/F5_F6_mixture_validity.md`.

| File | Content |
|------|---------|
| `f5_soft_label_train.csv` | Pooled distribution of π (count, mean, quantiles) |
| `f5_typology_candidate_train.csv` | Typology shares at δ = 0.1054 |
| `f5_prevalence_candidate_train.csv` | Prevalence of the five labels, `wall_v2` at δ = 0.1054 |
