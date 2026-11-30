"""Main-sample row rules (plan v1 §2; D24, D29)."""
import pandas as pd

from wall import samples as S


def test_sex_age_and_temperature_rules():
    df = pd.DataFrame({"sex": ["M", "F", "X", None, "M"], "age_band_common": ["30-34", "30-34", "30-34", "30-34", None],
                       "race": ["New York", "Berlin", "Berlin", "Berlin", "Berlin"], "year": [2026, 2024, 2024, 2024, 2024]})
    assert S.sex_rule(df).tolist() == [True, True, False, False, True]
    assert S.main_rows(df).tolist() == [True, True, False, False, False]
    assert S.main_rows(df, uses_age=False).tolist() == [True, True, False, False, True]
    assert S.without_missing_temperature(df).tolist() == [False, True, True, True, True]
