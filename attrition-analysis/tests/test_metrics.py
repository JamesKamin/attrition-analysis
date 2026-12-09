import pandas as pd
import pytest

from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def df():
    """Six employees with answers worked out by hand.

    id  dept   overtime  income  satisfaction  attrition
    1   Sales  Yes       4000    1             Yes
    2   Sales  Yes       5000    2             Yes
    3   Sales  No        6000    2             No
    4   HR     No        7000    4             No
    5   HR     No        5000    2             Yes
    6   HR     Yes       3000    3             No
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "overtime": ["Yes", "Yes", "No", "No", "No", "Yes"],
            "monthly_income": [4000, 5000, 6000, 7000, 5000, 3000],
            "job_satisfaction": [1, 2, 2, 4, 2, 3],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No"],
        }
    )


# ---------- attrition_rate ----------

def test_attrition_rate_overall(df):
    assert attrition_rate(df) == 50.0  # 3 of 6 left


@pytest.mark.parametrize(
    "labels, expected",
    [
        (["No", "No", "No", "No"], 0.0),
        (["Yes", "Yes", "Yes", "Yes"], 100.0),
        (["Yes", "No", "No"], 33.33),  # rounded to 2 decimals
    ],
)
def test_attrition_rate_edge_values(labels, expected):
    data = pd.DataFrame({"employee_id": range(len(labels)), "attrition": labels})
    assert attrition_rate(data) == expected


@pytest.mark.xfail(
    strict=True,
    raises=ZeroDivisionError,
    reason="Known gap: attrition_rate crashes on an empty DataFrame. "
    "Remove this marker once it raises a clear error or returns 0.",
)
def test_attrition_rate_empty_data():
    empty = pd.DataFrame({"employee_id": [], "attrition": []})
    attrition_rate(empty)


# ---------- attrition_by_department ----------

def test_attrition_by_department_values(df):
    result = attrition_by_department(df).set_index("department")
    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67
    assert result.loc["HR", "employees"] == 3
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 33.33


def test_attrition_by_department_columns_and_sort_order(df):
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    assert list(result["department"]) == ["Sales", "HR"]  # highest rate first


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(df):
    result = attrition_by_overtime(df).set_index("overtime")
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 2
    assert result.loc["Yes", "attrition_rate"] == 66.67
    assert result.loc["No", "employees"] == 3
    assert result.loc["No", "leavers"] == 1
    assert result.loc["No", "attrition_rate"] == 33.33


def test_attrition_by_overtime_columns(df):
    result = attrition_by_overtime(df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(df):
    result = average_income_by_attrition(df).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4666.67  # (4000+5000+5000)/3
    assert result.loc["No", "avg_monthly_income"] == 5333.33  # (6000+7000+3000)/3


def test_average_income_by_attrition_columns(df):
    result = average_income_by_attrition(df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_values(df):
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "total_employees"] == 1
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[2, "total_employees"] == 3
    assert result.loc[2, "leavers"] == 2
    assert result.loc[2, "attrition_rate"] == 66.67  # 2 of 3, not a share of all leavers
    assert result.loc[3, "attrition_rate"] == 0.0
    assert result.loc[4, "attrition_rate"] == 0.0


def test_satisfaction_summary_columns_and_sort_order(df):
    result = satisfaction_summary(df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


def test_satisfaction_summary_rates_do_not_add_up_to_100(df):
    """Regression test: the old bug made rates a share of all leavers, which always summed to 100."""
    result = satisfaction_summary(df)
    assert result["attrition_rate"].sum() != 100.0


def test_satisfaction_summary_group_without_leavers_is_zero_not_nan():
    data = pd.DataFrame(
        {
            "employee_id": [1, 2],
            "job_satisfaction": [3, 4],
            "attrition": ["No", "No"],
        }
    )
    result = satisfaction_summary(data)
    assert list(result["attrition_rate"]) == [0.0, 0.0]


# ---------- consistency across all breakdowns ----------

@pytest.mark.parametrize(
    "table_func, count_col",
    [
        (attrition_by_department, "employees"),
        (attrition_by_overtime, "employees"),
        (satisfaction_summary, "total_employees"),
    ],
)
def test_breakdowns_add_up_to_overall_totals(df, table_func, count_col):
    result = table_func(df)
    assert result[count_col].sum() == len(df)
    assert result["leavers"].sum() == (df["attrition"] == "Yes").sum()


@pytest.mark.parametrize(
    "table_func, count_col",
    [
        (attrition_by_department, "employees"),
        (attrition_by_overtime, "employees"),
        (satisfaction_summary, "total_employees"),
    ],
)
def test_each_rate_equals_leavers_over_group_size(df, table_func, count_col):
    result = table_func(df)
    expected = (result["leavers"] / result[count_col] * 100).round(2)
    assert list(result["attrition_rate"]) == list(expected)


def test_metrics_do_not_modify_input(df):
    before = df.copy()
    attrition_rate(df)
    attrition_by_department(df)
    attrition_by_overtime(df)
    average_income_by_attrition(df)
    satisfaction_summary(df)
    pd.testing.assert_frame_equal(df, before)
