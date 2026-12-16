#!/usr/bin/env python3
"""SHA-256 of the scientific artifacts that an editorial revision must not change.

Protected: confirmatory and development results, frozen models and freeze records, protocols and
hypotheses, the Rust planner (crates/), and the Python research tools except the presentation
generators (make_tables*.py, make_figures*.py), which only format stored results.

  python tools/editorial/protected_hashes.py --ref b8768bf --out manifest.json   # hashes at a commit
  python tools/editorial/protected_hashes.py --check manifest.json               # working tree vs manifest
"""
import argparse, hashlib, json, subprocess, sys

PREFIXES = ('research/phase7/results/', 'research/phase7/frozen/', 'research/phase7_extension/results/',
            'research/phase7_extension/frozen/', 'research/phase7_extension/native/', 'research/phase7_extension/power/',
            'crates/', 'tools/research/', 'research_grasping/')
FILES = ('research/phase7/PHASE7_PROTOCOL.md', 'research/phase7/PHASE7_HYPOTHESES.md', 'research/phase7/PHASE7_MODEL_FREEZE.json',
         'research/phase7/PHASE7_DATA_MANIFEST.json', 'research/phase7/egad_selection.json', 'research/phase7/egad_archives.sha256',
         'research/phase7_extension/PHASE7X_PROTOCOL.md', 'research/phase7_extension/PHASE7X_FREEZE.json',
         'research/phase7_extension/DEVELOPMENT_SELECTION_RULE.md')
PRESENTATION = ('make_tables', 'make_figures')


def git(*a):
    return subprocess.run(('git',) + a, check=True, capture_output=True).stdout


def protected(paths):
    out = []
    for p in paths:
        if p in FILES or p.startswith(PREFIXES):
            name = p.rsplit('/', 1)[-1]
            if p.startswith('tools/research/') and name.startswith(PRESENTATION):
                continue
            out.append(p)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref'); ap.add_argument('--out'); ap.add_argument('--check')
    a = ap.parse_args()
    if a.ref:
        paths = protected(git('ls-tree', '-r', '--name-only', a.ref).decode().split('\n'))
        man = {'ref': git('rev-parse', a.ref).decode().strip(),
               'files': {p: hashlib.sha256(git('show', f'{a.ref}:{p}')).hexdigest() for p in paths}}
        open(a.out, 'w').write(json.dumps(man, indent=1, sort_keys=True) + '\n')
        print(f"{len(paths)} protected files at {man['ref'][:7]}")
    if a.check:
        man = json.load(open(a.check))
        now = protected(git('ls-files').decode().split('\n'))
        bad = []
        for p, h in man['files'].items():
            try:
                cur = hashlib.sha256(open(p, 'rb').read()).hexdigest()
            except FileNotFoundError:
                cur = 'missing'
            if cur != h:
                bad.append((p, h[:12], cur[:12]))
        added = sorted(set(now) - set(man['files']))
        print(f"checked {len(man['files'])} files against {man['ref'][:7]}: {len(bad)} changed, {len(added)} added")
        for b in bad: print('CHANGED', *b)
        for p in added: print('ADDED', p)
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
