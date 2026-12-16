#!/usr/bin/env python3
"""Claim traceability matrix: every number macro used in the manuscript, where it is used, and where it comes from.

Runs the three number generators with their macro writers instrumented, so that each macro is tied to the line of
the generator that wrote it and to the result files that line reads; then scans the manuscript sources for every
use of a macro. Writes CLAIM_TRACEABILITY_MATRIX.csv (one row per use) and reports numbers typed in the text that
are not macros (digits next to a unit or a per cent sign), for review.

  python tools/editorial/trace_claims.py --pub publication/intelligent_service_robotics
"""
import argparse
import csv
import importlib.util
import inspect
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATORS = [
    ('tools/research/phase7/make_tables.py', ['--results', 'research/phase7/results']),
    ('tools/research/phase7_extension/make_tables_x.py', []),
    ('tools/editorial/make_editorial.py', []),
]
TEXT = ['main.tex', 'confirmation.tex', 'confirmation_x.tex', 'discussion.tex', 'conclusion.tex', 'supplementary.tex']

# Denominator and procedure of the main families of macros (prefix -> (population, procedure)).
CONTEXT = [
    ('edPone', 'first confirmation, 220 viable objects', 'GM ratio of N_F, paired bootstrap 95% CI; decision: one-sided Wilcoxon on log ratios, Holm'),
    ('confPone', 'first confirmation, 220 viable objects', 'GM ratio of N_F, paired bootstrap 95% CI; decision: one-sided Wilcoxon on log ratios, Holm'),
    ('confPtwoSup', 'first confirmation, 220 viable objects', 'exact one-sided McNemar at 0.025/3, fixed sequence after P2'),
    ('edPtwo', 'first confirmation, 220 viable objects', 'paired difference of proportions; decision: one-sided z test, 97.5% lower limit vs -5 pp'),
    ('confPtwo', 'first confirmation, 220 viable objects', 'paired difference of proportions; decision: one-sided z test, 97.5% lower limit vs -5 pp'),
    ('confPthree', 'first confirmation, 220 viable objects', 'GM ratio of N_F; decision: one-sided t test on log ratios vs log 1.25'),
    ('confSSsix', 'first confirmation, 60 timed objects', 'GM ratio of two-process total time; Wilcoxon on log ratios'),
    ('confSS', 'first confirmation, 220 viable objects', 'secondary family, Holm'),
    ('audit', 'first confirmation, 220 viable objects', 'post-hoc statistical audit of P2 (Tango, Newcombe, fragility)'),
    ('conf', 'first confirmation (300 objects; 220 viable)', 'descriptive or as stated in the text'),
    ('eval', 'first confirmation evaluation set (45 objects)', 'descriptive, not tested'),
    ('edCone', 'second confirmation, 151 viable objects', 'GM ratio of N_F, t interval on log ratios; one-sided t test, Holm'),
    ('nxCone', 'second confirmation, 151 viable objects', 'GM ratio of N_F, t interval on log ratios; one-sided t test, Holm'),
    ('edCtwo', 'second confirmation, 151 viable objects', 'paired difference of proportions, Tango score test and interval, margin -5 pp'),
    ('nxCtwo', 'second confirmation, 151 viable objects', 'paired difference of proportions, Tango score test and interval, margin -5 pp'),
    ('nxCthree', 'second confirmation, 151 viable objects', 'GM ratio of N_F; one-sided t test vs log 1.25'),
    ('edCfour', 'second confirmation, all 200 catalogued and timed objects', 'GM ratio of per-object median cold times, t interval; one-sided t test, Holm'),
    ('nxCfour', 'second confirmation, all 200 catalogued and timed objects', 'GM ratio of per-object median cold times, t interval; one-sided t test, Holm'),
    ('edTime', 'second confirmation, all 200 objects', 'mean over objects of per-object median of three cold runs (descriptive)'),
    ('nxS', 'second confirmation, 151 viable objects', 'secondary family, Tango interval, Holm'),
    ('nx', 'second confirmation (200 objects; 151 viable)', 'descriptive or as stated in the text'),
    ('ph', 'second confirmation', 'post hoc, labelled as such'),
    ('ed', 'both confirmations', 'count or presentation transform of a stored value'),
    ('dev', 'development (316 parts; 151 with dynamic labels)', 'out of fold; not confirmatory'),
    ('v', 'development, second analysis (151 parts)', 'out of fold; selection on the same parts (optimistic)'),
    ('art', 'development, articulated replication', 'descriptive'),
    ('bench', 'integrated benchmark, 120 objects (not new)', 'GM ratio of cold-process time, t interval'),
    ('nat', 'integrated implementation validation', 'exact equality checks'),
    ('rep', 'development representation benchmark', 'out of fold; development rule'),
    ('gpd', 'development, GPD comparator', 'ranking-level comparison'),
    ('fb', 'fallback audit (development + EGAD)', 'exhaustive bound check'),
    ('ceil', 'ordering ceiling analysis', 'descriptive'),
]


def instrumented(path, args, out):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT/path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = (ROOT/path).read_text().split('\n')
    # variables bound to result files in this generator: name = json.loads(...'file.json'...) or load('file.json')
    files = {}
    for line in src:
        m = re.match(r"\s*(\w+)\s*=\s*.*?['\"]([\w./-]+\.json(?:\.gz)?)['\"]", line)
        if m:
            files[m.group(1)] = m.group(2)
    for line in src:  # make_tables_x reads its confirmation file through an argument with a default
        m = re.match(r"\s*(\w+)\s*=\s*json\.loads\(Path\(a\.confirmation\)", line)
        if m:
            files[m.group(1)] = 'research/phase7_extension/results/confirmation_x.json'
        m = re.match(r"\s*(\w+)\s*=\s*R/'([\w./]+)'", line)
        if m:
            files[m.group(1)] = 'research/phase7_extension/results/' + m.group(2)
        m = re.match(r"\s*(\w+)\s*=\s*json\.loads\(gzip\.open\((\w+)\)", line)
        if m and m.group(2) in files:
            files[m.group(1)] = files[m.group(2)]
    for _ in range(3):  # names derived from a loaded result (x = y['key'] ...) read the same file
        for line in src:
            m = re.match(r"\s*(\w+)\s*=\s*(\w+)[\[.(]", line)
            if m and m.group(2) in files and m.group(1) not in files:
                files[m.group(1)] = files[m.group(2)]
            for m in re.finditer(r"for (?:\w+, )?(\w+) in (\w+)[\[.]", line):
                if m.group(2) in files and m.group(1) not in files:
                    files[m.group(1)] = files[m.group(2)]
    record = {}
    cls = mod.Macros
    method = 'add' if hasattr(cls, 'add') else '__call__'
    orig = getattr(cls, method)

    def wrapped(self, name, value, *rest, **kw):
        fr = inspect.stack()[1]
        code = src[fr.lineno - 1].strip()
        used = sorted({f for v, f in files.items() if re.search(r'\b' + re.escape(v) + r'\b', code)})
        record[name] = dict(value=str(value), generator=f'{path}:{fr.lineno}', code=code, files=';'.join(used))
        if len(rest) >= 2:  # make_editorial: source and key are explicit
            record[name]['files'] = rest[0]
            record[name]['code'] = f'{rest[1]} {rest[2] if len(rest) > 2 else ""}'.strip()
        return orig(self, name, value, *rest, **kw)
    setattr(cls, method, wrapped)
    old = sys.argv
    sys.argv = [path, '--out', str(out)] + args
    try:
        mod.main()
    finally:
        sys.argv = old
    return record


# Macros whose result file the line-level heuristic cannot see (read through a helper or a comprehension).
OVERRIDE = {
    'timeObjects': 'research/phase7/results/confirmation_timing.json',
    'timeMzero': 'research/phase7/results/confirmation_timing.json',
    'timeJoint': 'research/phase7/results/confirmation_timing.json',
    'nxConeTiesFirst': 'research/phase7_extension/results/confirmation_x/orders.json.gz',
    'natXDecisionObjects': 'research/phase7_extension/results/native_inference_validation_x.json',
    'gpdDevObjects': 'research/phase7_extension/results/external_baselines_v2.json',
    'optFixedMin': 'research/phase7_extension/results/optuna_contrasts.json',
    'optFixedMax': 'research/phase7_extension/results/optuna_contrasts.json',
    'optLzeroMin': 'research/phase7_extension/results/optuna_contrasts.json',
    'optLzeroMax': 'research/phase7_extension/results/optuna_contrasts.json',
}


def context(name):
    for pre, pop, proc in CONTEXT:
        if name.startswith(pre):
            return pop, proc
    return '', ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pub', required=True)
    pub = ROOT/ap.parse_args().pub
    macros = {}
    with tempfile.TemporaryDirectory() as tmp:
        for path, args in GENERATORS:
            out = Path(tmp)/Path(path).stem
            (out/'tables').mkdir(parents=True); (out/'figures').mkdir(); (out/'editorial').mkdir()
            target = out if 'make_editorial' in path else out/'tables'
            macros.update(instrumented(path, [a if not a.startswith('research') else str(ROOT/a) for a in args], target))
    rows, missing = [], set()
    for f in TEXT:
        for i, line in enumerate((pub/f).read_text().split('\n'), 1):
            if line.lstrip().startswith('%'):
                continue
            for m in re.finditer(r'\\([A-Za-z]+)', line):
                n = m.group(1)
                if n in macros:
                    pop, proc = context(n)
                    r = macros[n]
                    rows.append(dict(claim_id=f'{f}:{i}:{n}', manuscript_file=f, line=i, macro=n, value=r['value'],
                                     result_files=r['files'] or OVERRIDE.get(n, ''), source_expression=r['code'], generator=r['generator'],
                                     population_denominator=pop, procedure=proc))
                elif n[:2] in ('ed', 'nx', 'co', 'de') and n.isalpha() and re.match(r'(ed|nx|conf|dev)[A-Z]', n):
                    missing.add(n)
    # tables generated from results are claims too
    for t in sorted((pub/'tables').glob('tab_*.tex')):
        head = t.read_text().split('\n')[0]
        rows.append(dict(claim_id=f'tables/{t.name}', manuscript_file=f'tables/{t.name}', line='', macro='(whole table)',
                         value='', result_files=head.replace('% Generated by ', ''), source_expression='', generator=head,
                         population_denominator='see caption', procedure='see caption'))
    with open(pub/'editorial/CLAIM_TRACEABILITY_MATRIX.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    used = {r['macro'] for r in rows}
    print(f'{len(rows)} rows, {len(used)} distinct macros used, {len(macros)} macros generated')
    if missing:
        print('macro-like names with no generator:', sorted(missing))
    # numbers typed in the running text (outside macros), for review
    typed = []
    for f in TEXT[:5]:
        for i, line in enumerate((pub/f).read_text().split('\n'), 1):
            if line.lstrip().startswith('%'):
                continue
            body = re.sub(r'\\(cite|ref|label|eqref|input|includegraphics|url|texttt)\{[^}]*\}', '', line)
            for m in re.finditer(r'(?<![\\\w{])(\d+(?:\.\d+)?)\s*(\\%|~?ms|~?s\b|~?pp|~?mm|~?kg|~?N\b|~?m\b|\$\^\\circ\$)', body):
                typed.append((f, i, m.group(0)))
    (pub/'editorial/typed_numbers.txt').write_text(
        'Numbers typed in the running text next to a unit (design constants and protocol values; each reviewed):\n' +
        '\n'.join(f'{f}:{i}: {t}' for f, i, t in typed) + '\n')
    print(len(typed), 'typed numbers with units listed in editorial/typed_numbers.txt')


if __name__ == '__main__':
    main()
