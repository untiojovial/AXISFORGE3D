#!/usr/bin/env python3
"""Check every reference of references.bib against Crossref, and the citations of the manuscript against the .bib.

For an entry with a DOI: the Crossref record of that DOI must exist, and its title, year and first author's family
name are compared with the entry. For an entry without a DOI: Crossref's bibliographic search is queried with the
title and the best match is reported (arXiv preprints usually have no Crossref record; they are reported as such).
Writes editorial/REFERENCE_CHECK.md and editorial/reference_check.json. Needs network access to api.crossref.org.

  python tools/editorial/check_references.py --pub publication/intelligent_service_robotics
"""
import argparse
import difflib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

UA = {'User-Agent': 'reference-check/1.0 (editorial script)'}


def norm(s):
    s = unicodedata.normalize('NFKD', s or '').encode('ascii', 'ignore').decode()
    s = re.sub(r'\\[a-zA-Z]+|[{}$\\]', '', s)
    return re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split()


def sim(a, b):
    return difflib.SequenceMatcher(None, ' '.join(norm(a)), ' '.join(norm(b))).ratio()


def parse_bib(text):
    """Entries by brace matching (entries may close with '}}' on the last field line)."""
    entries = {}
    for m in re.finditer(r'@(\w+)\s*\{\s*([^,\s]+)\s*,', text):
        depth, i = 1, m.end()
        while depth and i < len(text):
            depth += {'{': 1, '}': -1}.get(text[i], 0)
            i += 1
        body = text[m.end():i - 1]
        fields = {}
        for f in re.finditer(r'(\w+)\s*=\s*', body):
            j = f.end()
            if j < len(body) and body[j] == '{':
                d, k = 1, j + 1
                while d and k < len(body):
                    d += {'{': 1, '}': -1}.get(body[k], 0)
                    k += 1
                fields.setdefault(f.group(1).lower(), body[j + 1:k - 1].strip())
            else:
                v = re.match(r'"([^"]*)"|(\w+)', body[j:])
                if v:
                    fields.setdefault(f.group(1).lower(), (v.group(1) or v.group(2) or '').strip())
        entries[m.group(2)] = dict(kind=m.group(1).lower(), **fields)
    return entries


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** attempt)
        except Exception:
            time.sleep(2 ** attempt)
    return 'error'


def first_family(author):
    first = (author or '').split(' and ')[0].strip().strip('{}')
    return first.split(',')[0].strip('{} ') if ',' in first else first.split()[-1] if first else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pub', required=True)
    pub = Path(ap.parse_args().pub)
    bib = parse_bib((pub/'references.bib').read_text())
    tex = ''.join((pub/f).read_text() for f in ('main.tex', 'confirmation.tex', 'confirmation_x.tex', 'discussion.tex',
                                                  'conclusion.tex', 'supplementary.tex') + tuple(str(p.relative_to(pub)) for p in (pub/'tables').glob('tab_sota*.tex')))
    cited = set()
    for m in re.finditer(r'\\cite[tp]?\{([^}]*)\}', tex):
        cited |= {k.strip() for k in m.group(1).split(',')}
    out = []
    for key, e in sorted(bib.items()):
        rec = dict(key=key, cited=key in cited, title=e.get('title', ''), year=e.get('year', ''), doi=e.get('doi', ''),
                   preprint=bool(re.search(r'arxiv|preprint', ' '.join(e.values()), re.I)),
                   marked_preprint=bool(re.search(r'not peer reviewed|preprint', e.get('note', '') + e.get('journal', '') + e.get('howpublished', ''), re.I)))
        if rec['doi']:
            r = get('https://api.crossref.org/works/' + urllib.parse.quote(rec['doi']))
            if r in (None, 'error'):
                rec.update(status='DOI not found' if r is None else 'lookup error')
            else:
                m = r['message']
                ct = (m.get('title') or [''])[0]
                cy = str((m.get('issued', {}).get('date-parts') or [[None]])[0][0])
                cf = ((m.get('author') or [{}])[0]).get('family', '')
                rec.update(crossref_title=ct, crossref_year=cy, crossref_first_author=cf, title_similarity=round(sim(rec['title'], ct), 2))
                issues = []
                if rec['title_similarity'] < 0.85:
                    issues.append('title differs')
                if rec['year'] and cy and rec['year'] != cy:
                    issues.append(f'year {rec["year"]} vs Crossref {cy}')
                fam = first_family(e.get('author', ''))
                if cf and fam and norm(cf) != norm(fam):
                    issues.append(f'first author {fam} vs Crossref {cf}')
                rec.update(status='ok' if not issues else '; '.join(issues))
        else:
            q = urllib.parse.quote(rec['title'])
            r = get(f'https://api.crossref.org/works?query.bibliographic={q}&rows=1')
            if r in (None, 'error') or not r['message']['items']:
                rec.update(status='no DOI; no Crossref match' + (' (preprint)' if rec['preprint'] else ''))
            else:
                m = r['message']['items'][0]
                ct = (m.get('title') or [''])[0]
                s = sim(rec['title'], ct)
                rec.update(crossref_title=ct, crossref_doi=m.get('DOI', ''), title_similarity=round(s, 2),
                           crossref_year=str((m.get('issued', {}).get('date-parts') or [[None]])[0][0]))
                if s >= 0.9:
                    rec.update(status=f'no DOI in .bib; Crossref has {m.get("DOI")}')
                else:
                    rec.update(status='no DOI; no close Crossref match' + (' (preprint)' if rec['preprint'] else ''))
        if rec['preprint'] and not rec['marked_preprint']:
            rec['status'] += '; preprint not marked'
        out.append(rec)
        time.sleep(0.2)
    (pub/'editorial/reference_check.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    lines = ['# Reference check', '', 'Generated by `tools/editorial/check_references.py` against Crossref (api.crossref.org).',
             'A title similarity below 0.85, a different year or a different first author is flagged for a human look; '
             'a flag is not by itself an error (subtitles, capitalisation, online-first years).', '',
             f'Entries: {len(out)}; cited in the manuscript or supplement: {sum(r["cited"] for r in out)}; '
             f'not cited: {", ".join(r["key"] for r in out if not r["cited"]) or "none"}; '
             f'cited but missing from the .bib: {", ".join(sorted(cited - set(bib))) or "none"}.', '',
             '| Key | Year | DOI | Status |', '|---|---|---|---|']
    for r in out:
        lines.append(f"| {r['key']} | {r['year']} | {r['doi'] or '--'} | {r['status']} |")
    (pub/'editorial/REFERENCE_CHECK.md').write_text('\n'.join(lines) + '\n')
    flagged = [r for r in out if r['status'] != 'ok']
    print(len(out), 'entries;', len(flagged), 'flagged')
    for r in flagged:
        print(f"  {r['key']}: {r['status']}")


if __name__ == '__main__':
    main()
