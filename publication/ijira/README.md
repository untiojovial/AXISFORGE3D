# Submission package: International Journal of Intelligent Robotics and Applications (IJIRA)

Target journal for the revised manuscript (sources in `../intelligent_service_robotics/`). Prepared 16 December
2026. Nothing has been submitted: the submission is the author's decision and action.

## What the journal requires, and how the package meets it

The journal's own instructions page (`link.springer.com/journal/41315/submission-guidelines`) serves a JavaScript
challenge to automated clients, so it could not be read from the build environment. The requirements below come
from Springer's journal pages as quoted in search results, and from Springer Nature's general rules. **Items marked
"to confirm" must be checked on that page before uploading.**

| Requirement | Source | Status in the package |
|---|---|---|
| Publisher and model: Springer, hybrid journal (subscription, or open access chosen **after acceptance**) | Springer journal page | Cover letter asks for the subscription route (no fee) |
| Open access fee if chosen: £2490 / $3390 / €2790 (CC BY or CC BY-NC-ND) | Springer journal page | Not needed for the subscription route |
| Scope: robotics broadly, including automation, mechatronics and novel and emerging applications; editor-in-chief Zhouping Yin | Springer journal page | Cover letter frames the fit; addressed to the editor-in-chief |
| Metrics (for information): Impact Factor 3.0 (2025), 5-year 2.6; SJR 2025 0.613, Q2; median 8 days to first decision | Springer journal page; SCImago | — |
| Submission through the "Submit manuscript" link of the journal page, uploading files as the system asks | Springer guidelines page | Files ready in `single_anonymized/` or `double_anonymized/` |
| Springer Nature LaTeX template accepted; editable source required | Springer Nature general rules | Built with the official template (content 18782940 v12); `latex_source.zip` compiles on its own (template, `.bbl`, figures and tables included) |
| Abstract 150–250 words, 4–6 keywords (Springer's usual rule) | Springer Nature general rules; **to confirm** for IJIRA | 244 words; 6 keywords |
| Reference style | **to confirm** | Numbered, `sn-mathphys-num` (Springer Nature's math-physics numbered style). If the page asks for another Springer style, change the class option in `main.tex` (e.g. `sn-basic`) and rebuild |
| Peer review: single- or double-anonymised | **to confirm** (only a non-Springer site claims double-blind) | Both versions ready: `single_anonymized/` (identified manuscript and source) and `double_anonymized/` (anonymised manuscript and supplement, separate title page) |
| Statements and Declarations (funding, competing interests, ethics, consent, data, materials, code, author contributions) | Springer Nature general rules | Present at the end of the manuscript; withheld items of the anonymised copy are on the title page |
| Author contributions statement; all authors approve the final manuscript | Springer guidelines page | CRediT-style statement (sole author) |
| Cite publicly available data the conclusions rely on | Springer guidelines page | EGAD, Google Scanned Objects and YCB cited with licences; results in a public repository |
| Plagiarism screening | Springer guidelines page | No reused text from the thesis; previous submission declared in the cover letter (optional sentence) |
| Generative AI: no AI author; use documented in the Methods; no generative-AI images | Springer Nature AI policy | Methods paragraph and declaration; Fig. 3 is a MuJoCo render of the experiment, not generated imagery |
| Electronic Supplementary Material named ESM_1 | Springer Nature general rules | `ESM_1.pdf` |
| Preprints allowed | Springer Nature general rules | Declared in the cover letter (public repository since November 2026) |
| Figures: vector or high resolution, readable at print size | Springer Nature general rules | Vector PDFs; Fig. 3 combines 640×520-pixel renders (≈400 dpi at print width) with vector labels |

## Files

`make_package.sh TEMPLATE_DIR OUT_DIR` builds:

- `single_anonymized/`: `manuscript.pdf`, `ESM_1.pdf`, `latex_source.zip`. Use if the review is single-anonymised
  (or not stated).
- `double_anonymized/`: `manuscript_anonymous.pdf`, `ESM_1_anonymous.pdf`, `title_page.pdf`. Use if the review is
  double-anonymised; the LaTeX source contains the author block and is sent only after acceptance or on request.
- `ethics_statement.pdf`, `cover_letter.md`, `SHA256SUMS`.

## Before uploading (author)

1. Open the journal's submission-guidelines page and confirm the three items marked "to confirm".
2. Date and finish `cover_letter.md` (keep or delete the sentence on the previous submission; confirm exclusive
   submission).
3. Set the commit (or a tagged release) of the submitted version in the Code availability statement.
4. In the submission system, choose the subscription route; open access is offered only after acceptance.
5. Alternatively, accept the Springer Nature Transfer Desk offer from the previous journal: IJIRA is a Springer
   journal, and a transfer can carry the files over.
