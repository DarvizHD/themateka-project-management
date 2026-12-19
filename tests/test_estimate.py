import json

import pytest

from tools.estimate import DEFAULT_PLAN, calculate, render


def task(code, hours, deps=()):
    return {'id': code, 'omp': [hours]*3, 'deps': list(deps), 'role': 'test'}


def test_parallel_diamond_has_expected_slack_and_critical_path():
    result = calculate([task('A', 2), task('B', 3, ['A']), task('C', 1, ['A']), task('D', 2, ['B', 'C'])])
    assert result['total_person_hours'] == 8
    assert result['ideal_parallel_hours'] == 7
    assert result['critical_paths'] == [['A', 'B', 'D']]
    rows = {t['id']: t for t in result['tasks']}
    assert rows['C']['slack'] == 2
    assert rows['C']['latest_start'] == 4


def test_equal_parallel_paths_are_both_reported():
    result = calculate([task('A', 1), task('B', 1), task('C', 2, ['A', 'B'])])
    assert result['critical_paths'] == [['A', 'C'], ['B', 'C']]


@pytest.mark.parametrize('tasks', [
    [task('A', 1), task('A', 2)],
    [task('A', 1, ['missing'])],
    [task('A', 1, ['B']), task('B', 1, ['A'])],
    [{'id': 'A', 'omp': [3, 2, 1], 'deps': [], 'role': 'test'}],
    [{'id': 'A', 'omp': [0, 1, float('nan')], 'deps': [], 'role': 'test'}],
    [task('A', -1)],
])
def test_invalid_plan_is_rejected(tasks):
    with pytest.raises(ValueError):
        calculate(tasks)


def test_empty_plan_has_zero_duration():
    result = calculate([])
    assert result['total_person_hours'] == result['ideal_parallel_hours'] == 0
    assert result['critical_paths'] == []


def test_coursework_plan_totals_and_outputs_are_reproducible():
    plan = json.loads(DEFAULT_PLAN.read_text(encoding='utf-8'))
    result, markdown, csv_data = render(plan)
    assert result['total_person_hours'] == 25
    assert result['ideal_parallel_hours'] == 16.5
    assert result['by_role'] == {'analyst': 12, 'backend': 4.5, 'devops': 2, 'qa': 6.5}
    assert len(csv_data.splitlines()) == 13
    assert 'PM-06' in markdown
    assert render(plan) == (result, markdown, csv_data)