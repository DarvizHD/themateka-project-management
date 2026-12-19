"""PERT/CPM on a dependency DAG; no third-party runtime dependencies.

Run from the repository root: python -m tools.estimate
All durations are estimates, not measured work logs. CPM assumes unlimited
resources; the serial lower bound is reported separately for the single author.
"""
import argparse
from collections import defaultdict
import csv
from datetime import date
import io
import json
from math import isfinite, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLAN = ROOT / 'docs' / 'management' / 'tasks.json'


def calculate(tasks):
    by_id = {}
    for task in tasks:
        code = task['id']
        if not isinstance(code, str) or not code or code in by_id:
            raise ValueError('Task IDs must be nonempty and unique')
        omp = task['omp']
        if len(omp) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                or not isfinite(x) or x < 0 for x in omp):
            raise ValueError('O/M/P must be three nonnegative finite numbers')
        if not omp[0] <= omp[1] <= omp[2]:
            raise ValueError('Expected O <= M <= P')
        if not isinstance(task['deps'], list) or len(set(task['deps'])) != len(task['deps']):
            raise ValueError('Dependencies must be a list without duplicates')
        by_id[code] = task
    for task in tasks:
        if any(dep not in by_id for dep in task['deps']):
            raise ValueError('Unknown dependency')

    # Deterministic Kahn topological sort; forward/backward passes use hours.
    successors = defaultdict(list)
    degree = {t['id']: len(t['deps']) for t in tasks}
    for task in tasks:
        for dep in task['deps']:
            successors[dep].append(task['id'])
    ready = sorted(code for code in by_id if degree[code] == 0)
    order = []
    while ready:
        code = ready.pop(0)
        order.append(code)
        for following in sorted(successors[code]):
            degree[following] -= 1
            if degree[following] == 0:
                ready.append(following)
                ready.sort()
    if len(order) != len(tasks):
        raise ValueError('Dependency cycle')

    rows = {}
    totals = defaultdict(float)
    for code in order:
        t = by_id[code]
        o, m, p = t['omp']
        expected = (o + 4*m + p)/6
        variance = ((p-o)/6)**2
        early = max((rows[d]['earliest_finish'] for d in t['deps']), default=0)
        rows[code] = {'id': code, 'expected': expected, 'variance': variance,
                      'earliest_start': early, 'earliest_finish': early+expected}
        totals[t['role']] += expected
    duration = max((r['earliest_finish'] for r in rows.values()), default=0)
    for code in reversed(order):
        r = rows[code]
        late = min((rows[d]['latest_start'] for d in successors[code]), default=duration)
        r.update(latest_finish=late, latest_start=late-r['expected'])
        r['slack'] = max(0, r['latest_start']-r['earliest_start'])
        r['critical'] = r['slack'] < 1e-9

    paths = []

    def collect(code, path):
        current = path + [code]
        next_codes = [d for d in sorted(successors[code]) if rows[d]['critical'] and
                      abs(rows[code]['earliest_finish']-rows[d]['earliest_start']) < 1e-9]
        if next_codes:
            for following in next_codes:
                collect(following, current)
        elif abs(rows[code]['earliest_finish']-duration) < 1e-9:
            paths.append(current)

    for code in order:
        if rows[code]['critical'] and not by_id[code]['deps']:
            collect(code, [])
    return {'tasks': [rows[t['id']] for t in tasks], 'topological_order': order,
            'total_person_hours': sum(totals.values()), 'by_role': dict(sorted(totals.items())),
            'ideal_parallel_hours': duration, 'single_author_hours': sum(totals.values()),
            'critical_paths': paths,
            'critical_path_sigma_hours': [sqrt(sum(rows[c]['variance'] for c in path)) for path in paths]}


def render(plan):
    tasks = plan['tasks']
    for t in tasks:
        start, end = map(date.fromisoformat, t['dates'])
        if end < start:
            raise ValueError('Planned finish precedes start')
    result = calculate(tasks)
    hours = plan['hours_per_day']
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not isfinite(hours) or hours <= 0:
        raise ValueError('hours_per_day must be positive and finite')
    result['basis'] = plan['basis']
    result['hours_per_day'] = hours
    result['ideal_parallel_workdays'] = result['ideal_parallel_hours']/hours
    result['single_author_workdays'] = result['single_author_hours']/hours
    by_id = {t['id']: t for t in tasks}
    lines = ['# Расчёт трудозатрат PERT и критического пути', '', plan['basis'], '',
        'Единицы: человеко-часы. E=(O+4M+P)/6; Var=((P−O)/6)².',
        'CPM допускает неограниченные параллельные ресурсы; это нижняя граница,',
        'а не ресурсно-выровненное расписание четырёх отделов.', '',
        '| Задача | O | M | P | E, ч | Var | ES | EF | LS | LF | Резерв |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['id','person','department','start_plan','due_plan','O','M','P','PERT_hours','variance','ES','EF','LS','LF','slack'])
    for r in result['tasks']:
        t=by_id[r['id']]
        nums=[*t['omp'],r['expected'],r['variance'],r['earliest_start'],r['earliest_finish'],r['latest_start'],r['latest_finish'],r['slack']]
        lines.append('| '+r['id']+' | '+' | '.join(f'{v:.3f}'.rstrip('0').rstrip('.') for v in nums)+' |')
        writer.writerow([r['id'],t['person'],t['department'],*t['dates'],*[round(n,6) for n in nums]])
    lines += ['', '## Загрузка исполнителей', '', '| Исполнитель | Отдел | Оценка, ч | При 8 ч/день |', '|---|---|---:|---:|']
    for role, total in result['by_role'].items():
        t=next(t for t in tasks if t['role']==role)
        lines.append(f'| {t["person"]} | {t["department"]} | {total:g} | {total/hours:g} |')
    lines += ['', f'**Сумма базового плана: {result["total_person_hours"]:g} чел.-ч.**',
        f'Идеализированная длительность DAG: **{result["ideal_parallel_hours"]:g} ч**',
        f'({result["ideal_parallel_workdays"]:g} рабочего дня по {hours:g} ч).',
        f'Один автор последовательно: **{result["single_author_hours"]:g} ч**',
        f'({result["single_author_workdays"]:g} рабочего дня), без перерывов и внешнего ожидания.', '',
        '## Критические пути', '']
    lines += ['- '+' → '.join(path)+f'; σ≈{sigma:.3f} ч.' for path,sigma in zip(result['critical_paths'],result['critical_path_sigma_hours'])]
    lines += ['', 'Дисперсии суммируются при условном предположении независимости оценок.',
        'Оценки и σ не являются статистически подтверждённым прогнозом дедлайна.', '',
        '## Зависимости', '', '```mermaid', 'flowchart LR']
    for t in tasks:
        lines.append('  '+t['id'].replace('-','_')+'["'+t['id']+'"]')
        for dep in t['deps']:
            lines.append('  '+dep.replace('-','_')+' --> '+t['id'].replace('-','_'))
    lines += ['```', '', '## Изменение плана', '',
        'Внеплановый дефект CI #16: оценка O/M/P=0.25/0.5/0.75 ч, E=0.5 ч.',
        'Он учитывается отдельно: **25.5 чел.-ч** вместо 25 в базовом плане.',
        'Это изменение учебной оценки, не измеренная длительность исправления.',
        'Фактическое время тестов читается из JUnit, события — из GitHub.']
    return result, '\n'.join(lines)+'\n', output.getvalue()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=DEFAULT_PLAN)
    p.add_argument('--output',type=Path,default=DEFAULT_PLAN.parent)
    a=p.parse_args()
    plan=json.loads(a.plan.read_text(encoding='utf-8'))
    result,markdown,csv_data=render(plan)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,content in [('estimates.json',json.dumps(result,ensure_ascii=False,indent=2)+'\n'),
                         ('estimates.md',markdown),('estimates.csv',csv_data)]:
        (a.output/name).write_bytes(content.encode('utf-8'))
    print(f'Total: {result["total_person_hours"]:g} person-hours; ideal DAG: {result["ideal_parallel_hours"]:g} hours')


if __name__=='__main__':
    main()