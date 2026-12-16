# Pre-submission checklist

Checked on the editorial branch with the local build (older public `sn-jnl.cls`). ✅ done and verified;
⚠️ needs the author; ❌ not possible here.

## Automated checks

| Check | How | Result |
|---|---|---|
| LaTeX errors | `pdflatex` log, four documents | ✅ none from the manuscript (the older class lacks `\orcid`; the official class has it) |
| Overfull boxes | log | ✅ 0 in all four documents |
| Undefined references and citations | log, including cross-document references to Online Resource 1 (`xr`) | ✅ none |
| Undefined symbols | review of Sects. 3–4: every symbol defined before use (`C`, `x_i`, `q_i`, `g_i`, `a_i`, `δ`, `A`, `f_i`, `F_max`, `F_i`, `H_i`, `σ`, `N_F`, `T`, `w`, `π_i`, `p̂_i`, `r̂_i`, `r̂^(3)_i`, `p̃_i`, `c_i`, `d_i`, `D`, `φ_i`, `φ̂_i`, `ε`, `β`, `W`, `N_L`, `N_D`, `N_H`) | ✅ |
| Acronyms | GM, CI, pp, RQ defined; dataset and method names cited at first use | ✅ |
| Numbers traceable | `trace_claims.py`: 316 uses, 245 macros, 0 without a result file | ✅ |
| Text vs tables | text and tables draw on the same stored values (macros and generators); spot checks of P1–P3, C1–C4 | ✅ |
| Denominators | n column in both hypothesis tables; populations in captions of Tables 3–5 and Figs. 2–4 | ✅ |
| Units | ms, s, mm, kg, m (torsion), pp, %; ratios unitless | ✅ |
| Unsupported superiority or equivalence | grep for superior/equivalen/faster/more robust/improv; each occurrence reviewed | ✅ C2 superiority explicitly not claimed; C4 explicitly not equivalence |
| Wilcoxon wording | not presented as a test of the GM ratio | ✅ |
| Anonymity of the anonymous PDFs | `pdftotext` for name, e-mail, ORCID, city, repository, commit ids, file paths; `pdfinfo` metadata | ✅ none, except the third-person citation of the master's thesis (⚠️ author decision) |
| Fonts | `pdffonts` | ✅ no Type 3 fonts |
| Figures legible at print size | rendered at print size and inspected; 8 pt sans-serif; colour-blind-safe palette with dashes, markers or hatching | ✅ |
| Every page rendered and inspected | manuscript (18 pages) and Online Resource 1 (12 pages), both versions | ✅ |
| References | Crossref check (`REFERENCE_CHECK.md`) | ✅ for DOIs; ⚠️ arXiv/PMLR/JMLR/NeurIPS entries rely on the earlier verification register |
| Scientific invariance | `protected_hashes.py --check` | ✅ 368/368 unchanged |

## Before submitting

| Item | Status |
|---|---|
| Choose the target journal and apply its author guidelines (length, abstract limit, reference style, anonymisation rules) | ⚠️ |
| Rebuild with the official Springer Nature template (or the target journal's) and re-inspect every page | ⚠️ (❌ here: the official class is not downloadable from this environment) |
| Rewrite `cover_letter.md` for the target journal | ⚠️ |
| Set the commit of the revised version in Code availability and `title_page.tex` | ⚠️ |
| Decide on the third-person thesis citation in the anonymous copy | ⚠️ |
| Read the whole text once more as the author | ⚠️ |
| Do not submit from this branch automatically: the submission decision is the author's | — |
