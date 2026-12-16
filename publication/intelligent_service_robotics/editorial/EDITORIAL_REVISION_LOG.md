# Editorial revision log

Branch `claude/cool-pasteur-hg55dn`. Problem IDs refer to `EDITORIAL_AUDIT.md`.

## Manuscript (`main.tex` and included sections)

| Change | Problems |
|---|---|
| Abstract rewritten: context, problem, method, design (500 objects, 371 viable), results as percentage reductions with labelled 95 % CIs (39.1 %, 28.9–48.4 %; 55.1 %, 43.3–64.4 %), robustness and time limitations, simulation-only scope. 244 words | E1, E17 |
| Introduction: contributions reordered around the central finding (search effort falls; time and robustness do not follow); the fallback presented as a known property | E9, E15 |
| Related work: trimmed; foundation-model paragraph shortened, details to Online Resource 1 | narrative |
| New Sect. 3 *Problem formulation*: catalogue, features, preliminary score, gate (Eq. 1), feasibility and robustness events, order, examined candidates (Eq. 2), planning time (Eq. 3) | E2, E3 |
| Sect. 4 *Methods*: original order (Eq. 4) and exact replay; estimators (Eq. 5); normalisations (Eqs. 6–7); Joint and Joint-multi (Eqs. 8–9); encoding as implemented (Eq. 10); Table 2 of orders; Proposition 1 with proof | E4–E9 |
| Sect. 5 dynamic validation: unchanged content, tightened | — |
| New Sect. 6 *Experimental design*: development, confirmatory objects, freezes and deviations (all kept), statistical analysis (populations, CI types, decision limits, Wilcoxon caveat, fixed sequence, Tango after the audit, no equivalence from non-significance) | E10–E13, E15 |
| Sect. 7 *Results*: development (Table 3), first confirmation (Table 4), integrated implementation and cost, second confirmation (Table 5, Figs. 2–4) | E10–E19 |
| Discussion: new paragraphs "Search effort is not planning time" and "The fallback"; limitations kept | narrative |
| Declarations: anonymous copy withholds commit identifiers; generative-AI statement extended to the editorial revision (not reduced) | E21, E29 |

Removed from the article to Online Resource 1: representation benchmark details, earlier fusions under both
criteria (Table S2), development negative-transfer numbers, the EGAD evaluation set. Nothing was deleted: every
result remains in the article or the supplement.

## Tables

| File | Generator | Change |
|---|---|---|
| `tab_hyp_first.tex`, `tab_hyp_second.tex` (new) | `tools/editorial/make_editorial.py` | Every hypothesis of both confirmations: n, measure, estimate with interval type, margin or rule, test, adjusted p, decision; primary, fixed-sequence and secondary blocks |
| `tab_dev_methods.tex` | `tools/research/phase7/make_tables.py` | Informative headers; notation of Sect. 4; moved to Online Resource 1 |
| `tab_x_dev.tex` | `tools/research/phase7_extension/make_tables_x.py` | Informative headers |
| Table 2 (orders) | hand-written, definitions only | New |
| `tab_conf_primary.tex`, `tab_conf_secondary.tex` | unchanged generators | No longer included (superseded by `tab_hyp_first.tex`) |

## Figures

| Figure | Source | Change |
|---|---|---|
| Fig. 1 `fig_overview.tex` | TikZ, no data | Redrawn with the notation of Sect. 3 |
| Fig. 2 `fig_search.tex` (new) | `fig_search_{1,2}.dat` from the stored per-object orders | Share of objects with a grasp within k examined candidates, both confirmations |
| Fig. 3 `fig_effects.tex` | unchanged data | Kept; caption states interval types |
| Fig. 4 `fig_time.tex` (new) | `fig_time_stages.dat` from the stored second-confirmation timing | Mean time per object by stage. A first draft assigned row labels in reverse order (pgfplots maps an explicit label list by tick position); found on visual inspection and fixed so that labels come from the data |
| Online Resource 1 figures | `tools/research/phase7/make_figures.py` | Legend names use the article's notation; "FORTIS-R" removed |

## Other files

| File | Change |
|---|---|
| `references.bib` | Seven DOIs confirmed in Crossref added; `{van den Brand}` |
| `supplementary.tex` | Anonymisation of file names and commits (`\repo`, `\anon`); development material moved in; redundant secondary-hypothesis table removed (now Table 4 of the article); journal name removed from the title |
| `title_page.tex` | Journal name removed |
| `tables/numbers_ed.tex` (new) | 42 macros from `make_editorial.py` |
| `tools/editorial/` (new) | `protected_hashes.py`, `make_editorial.py`, `trace_claims.py`, `check_references.py` |
| PDFs | Rebuilt (older public class, see audit E27); originals in `original_pdfs/` |

## Second pass (after an external review of the revision)

| Change | Problems |
|---|---|
| Hypothesis tables split: primary families in the article (`tab_hyp_first.tex`, `tab_hyp_second.tex`, `\small`), secondary families in Online Resource 1 (`*_secondary.tex`, Tables S3 and S6); text and captions point to them | E18 |
| New Fig. 3 (`fig_egad.tex`, generated): four real EGAD objects of the second confirmation with their catalogues and the grasps of M0 and X, rendered with MuJoCo from the experiment's scene and control schedule. Selection rule: viable objects whose returned grasp differs between M0 and X, the four with the most candidates examined by M0. The EGAD training archive was downloaded from the dataset's QUT record and matched `research/phase7/egad_archives.sha256`; each object was rebuilt with `egad_prepare.py` and matched the confirmation's model and cell digests; the planner reproduced catalogue size, candidates examined and returned grasp for both orders; robustness labels are read from the archived trials. Rendering-only additions: colours, lights, a white sky; the camera is fixed on the part's start position | E20 |
| PDFs built with the official Springer Nature template (content 18782940 v12) | E27 |

## Build order

`make_tables.py`, `make_tables_x.py`, `make_editorial.py`, `make_figures.py`, `make_egad_figure.py` (needs the EGAD training archive, the planner binary and MuJoCo with an offscreen GL backend), figures (`pdflatex` in `figures/`),
then `supplementary` before `main` (the article reads the supplement's table and figure numbers through `xr`), and
the same for the anonymous pair. See `README.md`.
