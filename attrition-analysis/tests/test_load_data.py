from pathlib import Path

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data
from src.metrics import attrition_by_overtime, attrition_rate

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


def make_row(**overrides):
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 3,
        "overtime": "No",
        "travel_frequency": "Rarely",
        "years_at_company": 2,
        "attrition": "No",
    }
    row.update(overrides)
    return row


def test_missing_required_column_raises_clear_error():
    df = pd.DataFrame([make_row()]).drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_clean_standardizes_text_and_attrition_labels():
    df = pd.DataFrame([make_row(department="  Sales ", attrition=" yes ")])
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "attrition"] == "Yes"


def test_clean_fills_missing_values_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_row(employee_id=1, monthly_income=4000),
            make_row(employee_id=2, monthly_income=6000),
            make_row(
                employee_id=3,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
        ]
    )
    cleaned = clean_employee_data(df)
    row = cleaned.loc[2]
    assert row["department"] == "Unknown"
    assert row["overtime"] == "No"
    assert row["travel_frequency"] == "Rarely"
    assert row["job_satisfaction"] == 3
    assert row["monthly_income"] == 5000  # median of 4000 and 6000


def test_clean_does_not_modify_input():
    df = pd.DataFrame([make_row(department=" Sales ")])
    before = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, before)


# ---------- regression checks on the real data file ----------

@pytest.fixture(scope="module")
def real_data():
    return clean_employee_data(load_employee_data(str(DATA_PATH)))


def test_real_data_has_all_required_columns_and_no_duplicate_ids(real_data):
    assert set(REQUIRED_COLUMNS) <= set(real_data.columns)
    assert real_data["employee_id"].is_unique
    assert len(real_data) == 30


def test_real_data_attrition_labels_are_only_yes_or_no(real_data):
    assert set(real_data["attrition"].unique()) <= {"Yes", "No"}


def test_real_data_overall_attrition_rate(real_data):
    assert attrition_rate(real_data) == 43.33  # 13 of 30


def test_real_data_overtime_breakdown(real_data):
    result = attrition_by_overtime(real_data).set_index("overtime")
    assert result.loc["Yes", "leavers"] == 13
    assert result.loc["No", "leavers"] == 0
