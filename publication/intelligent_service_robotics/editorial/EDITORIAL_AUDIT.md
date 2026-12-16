# Editorial audit

Manuscript: *Learned Grasp Candidate Ordering with Feasibility Priors and Bounded Fallback: Two Prospective
Confirmations in Simulation*. Declined without review by *Intelligent Service Robotics* (December 2026) on
presentation grounds: unexplained expressions and numbers in the abstract, ambiguous presentation of numerical
results, inadequate equation notation.

## Reference state (frozen before any change)

| Item | Value |
|---|---|
| Reference branch | `research/axisforge-phase7-final-publication` (head `80013bc`, the submitted package) |
| Reference commit of the research and code | `b8768bff29307199e91bab78ef5603dbaeb4f4fe` |
| Editorial branch | `claude/cool-pasteur-hg55dn` (descends from the reference branch; history not rewritten) |
| Protected artifacts | 368 files: confirmatory and development results, frozen models and freeze records, protocols and hypotheses, the Rust planner (`crates/`), the Python research code (`research_grasping/`, `tools/research/` except the presentation generators). SHA-256 at `b8768bf` in `protected_sha256_b8768bf.json`, produced by `tools/editorial/protected_hashes.py` |
| Submitted PDFs | Copied to `original_pdfs/` with `SHA256SUMS` (taken from `80013bc`, the state that was uploaded) |
| Quantitative claims | 316 uses of 245 number macros, each tied to its generator line, result file and key: `CLAIM_TRACEABILITY_MATRIX.csv` (`tools/editorial/trace_claims.py`) |

## Problem register

Severity: **critical** (would justify rejection or misstates the method), **major** (misleads a careful reader),
**minor** (presentation). Status: resolved, partially resolved, pending.

| ID | Location (submitted version) | Severity | Evidence | Solution | Acceptance criterion | Status |
|---|---|---|---|---|---|---|
| E1 | Abstract | critical | `min(2N_L - 1, 2N_D)` with `N_L`, `N_D` never defined; "0.449 [0.356, 0.567] times" with no statement of what the ratio or the bracket is (editor's comment) | Abstract rewritten in six moves (context, problem, method, design, results, scope) with no formula; effects as percentage reductions with the interval named | No symbol, unlabelled interval, internal name or undefined acronym in the abstract; ≤ 250 words (244 in the build) | resolved |
| E2 | Eq. (1) | critical | `\mathbb{1}[\text{makeable}_i]`: a program variable as notation (editor's comment); `\mathbb{1}` does not exist in the AMS fonts and printed as a wrong glyph; `\mathrm{pre}_i` | Eq. (1) is now the gate indicator `g_i = 1[a_i + 2δ ≤ A]·1[f_i ≤ F_max]`; Eq. (4) uses `q_i`, `w`, `π_i`, `g_i` | Every symbol defined before use; no word-valued subscripts; indicator printed with `\mathbf{1}` | resolved |
| E3 | Sect. 3, "makeable" | major | Text: "candidates whose width fits the stroke". `planner.rs::gate()` also requires 5 mm clearance per jaw and sufficient grip force (`quality.rs::basics`, safety factor 2) | Gate defined exactly (Eq. 1) with δ, A, f_i, F_max | Equation matches `gate()` | resolved |
| E4 | Sect. 5, fused orders | major | Text: "sort the makeable candidates by the fused score alone (the preliminary score breaks ties)". Code (`learned.rs::fusion_order`, `phase6/fusion.py`): min–max normalised fused score, prior `(φ̂ + 2g)/3`, weight 10^6 in Eq. (4) | Encoding stated as implemented (Eq. 10); stated that it approximates but is not proven equal to a lexicographic order (values closer than 3/W can be reordered by `q`) | Description reproduces the code's arithmetic; no claim of exact lexicographic order | resolved |
| E5 | Sect. 5, centring term | major | `Q_cen` described as "one minus the lever arm … relative to the finger depth"; code clips to [0,1] **and** min–max normalises within the object, all zeros if constant; NaN offset read as 0 | Eqs. (6)–(7) and text give the clipping, normalisation, constant case and NaN rule | Matches `learned.rs::order` and `fusion.py::quality('cen')` | resolved |
| E6 | Sect. 5, feasibility normalisation | minor | `p̃ = P(F)/max P(F)`; code leaves `p` unscaled when the maximum is 0 | Stated after Eq. (6) | Matches `learned.rs::order` | resolved |
| E7 | Sect. 5, notation | major | `P(F|g)`, `P(H|F,g)`, `P(H|F)` used interchangeably; `Q_{cen}` with italic subscript; M4 printed without the floor the code applies | Estimators `p̂_i = P̂(F_i | x_i)`, `r̂_i = P̂(H_i | F_i, x_i)`, `r̂^(3)_i`; centring `c_i`; M4 with `max(c, ε)` | One notation throughout text, tables and figures | resolved |
| E8 | Sect. 5, methods | major | Joint and Joint-multi distinguished only in prose; training labels not stated together | Table 2: ranking, models, robustness label and role of every order | Each tested order appears once with its definition and study | resolved |
| E9 | Sect. 5, fallback | major | Bound stated with undefined `N_hybrid`, no proof, conditions in prose | Proposition 1 with definitions, assumptions, proof and scope (examined candidates only; no time, robustness or safety guarantee; known property, not claimed as new) | Proof complete; scope paragraph present | resolved |
| E10 | Second confirmation, hypotheses | major | "Four primary hypotheses on the viable objects", but C4 used all 200 catalogued objects | Text and Table 5 state C4's population (200, including 49 without a viable candidate) | Populations explicit for every hypothesis | resolved |
| E11 | First confirmation, P2 | major | Bootstrap CI [−5.0, 1.4] reported next to a decision that used a z-based lower limit (−4.9) | Table 4 labels interval type (b, z, t); text separates the bootstrap interval from the deciding limit; Tango, Newcombe and fragility kept | A reader can tell which limit decided P2 | resolved |
| E12 | First confirmation, P1 | major | Wilcoxon described next to the GM ratio as if it tested it; ties dropped not stated | Text and table: Wilcoxon tests a location shift, drops 148 tied objects; GM ratio and bootstrap CI are the effect size | No sentence presents Wilcoxon as a test of the GM ratio | resolved |
| E13 | First confirmation, P2-sup | minor | Fixed-sequence step listed in the Holm table | Separate block "fixed-sequence step outside Holm", unadjusted p | Visible separation | resolved |
| E14 | Primary p-values | minor | P1 and P3 Holm p stored as 0 and shown as `<10^-4` | Full-precision values from `corrections_addendum.json` | Value traceable | resolved |
| E15 | C2 and C4 wording | major | Risk of reading C2 as superiority and C4 as equal cost | Text: superiority not pre-specified, not claimed; C4 "not a test of equal cost" | No unsupported superiority or equivalence claim (checked by grep, see checklist) | resolved |
| E16 | GPD comparison | minor | Risk of generalising a ranking-level result | "ranking-level comparison, not the full GPD pipeline" in results and discussion | Present in both places | resolved |
| E17 | Results presentation | major | "examined 0.609 times as many candidates" style throughout; bare bracketed intervals | Metrics defined once (GM ratio, pp, CI); every effect as "N % fewer (GM ratio, 95 % CI)" | No "times as many" in the text | resolved |
| E18 | Tables | major | Cryptic headers (`N_F`, "Robust v3", "Load v2"); one hypothesis table only for the first confirmation's primaries; denominators implicit | Generated hypothesis tables for both confirmations (n, measure, estimate with interval type, margin or rule, test, adjusted p, decision); development tables with informative headers | Tables generated from results; denominators in tables or captions. Second pass: the article keeps the primary families at a larger type size; secondary families in Online Resource 1 (Tables S3, S6) | resolved |
| E19 | Figures | major | One results figure; no figure of the formulation or of where time goes | Fig. 1 (formulation and architecture, notation of Sect. 3), Fig. 2 (search effort per object, both confirmations), Fig. 3 (effects, kept), Fig. 4 (time by stage) | Vector, from stored data, legible at column width, colour-blind-safe palette with line or pattern redundancy | resolved |
| E20 | Figure with real objects and scene | minor | Proposed by the review brief | EGAD meshes are not in the repository (downloaded by scripts, not redistributed) and no rendered scene exists; replaced by a data figure (Fig. 2) rather than an illustration | No invented or AI-generated imagery. Second pass: Fig. 3 renders four real confirmatory objects, their catalogues and the grasps of M0 and X in the experiment's MuJoCo scene; EGAD archive SHA-256 matched the frozen record, and every object matched the confirmation's digests, catalogue size, candidates examined and returned grasp (`tools/editorial/make_egad_figure.py`, `figures/fig_egad/record.json`) | resolved |
| E21 | Anonymised copy | critical | Anonymous PDF printed the planner's name (unique, searchable), commit identifiers and repository file names | `\anon{}` around commit identifiers, file names and the source line of Online Resource 1; planner name removed from the text | `pdftotext` of both anonymous PDFs has no name, URL, commit id or repository path; PDF metadata empty | resolved |
| E22 | Anonymised copy: self-citation | minor | The master's thesis is cited in the third person and listed in the references with the author's name | Kept (third-person self-citation is the usual double-blind practice) | Author decides per target journal | pending (author) |
| E23 | Internal names | minor | "FORTIS-R Joint" in text, tables and supplementary figure legends | Removed; the order is "Joint" | No internal name in PDFs | resolved |
| E24 | Repository address | minor | Old address `Colegio-Rumareda` in data availability and title page | Current address | Matches `git remote` | resolved |
| E25 | References | major | Not re-verified since 27 Nov 2026; seven cited entries without DOI; `van den Brand` printed as `Brand` | Checked against Crossref (`REFERENCE_CHECK.md`): every DOI resolves to a record with matching title, year and first author (one online-first year difference, one Crossref metadata error); seven DOIs added; name fixed. arXiv, PMLR, JMLR and NeurIPS entries have no Crossref record and rely on the verification register | All cited DOIs confirmed | partially resolved |
| E26 | Fonts | minor | Title page and one manuscript font were bitmap (Type 3) | `cm-super` installed for the build | `pdffonts` shows no Type 3 font | resolved |
| E27 | Template | major | Built here with an older public copy of `sn-jnl.cls` (2019, v0.1); the official v12 class is not reachable from this environment | Layout checked visually at real size with the older class | Second pass: built with the official template (Springer Nature LaTeX author support, content 18782940 v12; zip SHA-256 equal to the one recorded in `README.md`), not redistributed | resolved |
| E28 | Journal-specific text | minor | Cover letter, README status and the title page named the rejecting journal | Title page neutral; README updated; cover letter left for the new journal | Cover letter rewritten for the target journal | pending (author) |
| E29 | Code availability | minor | Cites the submitted commit `b8768bf` | Identified copy also names the editorial branch | Final commit of the revision cited after the author's approval | pending (author) |

## Scientific discrepancies found

None that changes a result. Three descriptions in the submitted text did not match the frozen code (E3, E4, E5,
plus the missing floor in M4, E7); in each case the confirmatory results were produced by the code, so the text
was corrected to describe the code. No result, model, protocol, hypothesis, margin, test or object selection was
changed. One point is documented for the author rather than resolved: how often two normalised fused scores lie
within 3×10^-6 of each other (so that the preliminary score reorders them) was not measured, because per-candidate
scores are not stored; the confirmations evaluated the implemented order, whatever its tie behaviour.
