# Revision after the desk rejection (December 2026)

## What the editor objected to

The editor of *Intelligent Service Robotics* declined the manuscript without sending it to review, on
presentation grounds only (no comment on the science):

1. The abstract contained mathematical expressions and numbers that were not explained there: the bound
   `min(2N_L - 1, 2N_D)` (the symbols `N_L`, `N_D` appear nowhere else in the abstract) and effects written
   as "0.449 [0.356, 0.567] times", with no statement of what the ratio or the bracket is.
2. The equations used unusual notation, such as the word `makeable_i` inside an indicator function in
   Eq. (1).
3. As a result, the manuscript did not meet the basic standard of clarity expected for peer review.

## What was changed

**Abstract** (`main.tex`). Rewritten without formulas or undefined terms: the fallback bound is stated in words
("at most twice as many candidates as the better of the two orders"); effects are given as percentage
reductions in examined candidates (39% and 55%) with the confidence interval named; the time result as a ratio
with its 95% confidence interval named; "viable objects" replaced by "objects with a feasible grasp".
248 words (the usual Springer limit is 250).

**Notation and equations** (`main.tex`, `confirmation.tex`).

- Eq. (1) is now `s_i = q_i + w pi_i + 10 m_i`, with every symbol defined: `q_i` the preliminary score
  (replaces `pre_i`), `m_i` a 0/1 variable for "the width fits the stroke" (replaces
  `1[makeable_i]`). The text explains the constant 10 (it exceeds `q_i + w pi_i <= 6`, so it puts every
  candidate that fits the stroke first) and defines the "stroke gate", which was used before without definition.
- The learned quantities have per-candidate symbols used consistently: `p_i`, its normalisation `p~_i`,
  `h_i` (robustness), `c_i` (centring; replaces `Q_{cen}`, whose subscript was set in italics). The fused
  score of the confirmed method is a numbered equation (Eq. 2), and the floor `10^-3` is explained.
- The fallback bound defines `N_L`, `N_D` and `N_H` before using them, gives the one-line argument, is
  numbered (Eq. 3) and is restated in words. `N_{\text{hybrid}}` replaced by `N_H`.
- The development table labels M1, M4 and M9 with the same symbols (`tools/research/phase7/make_tables.py`).

**Reporting of effects** (`main.tex`, `confirmation*.tex`, `discussion.tex`, `conclusion.tex`,
`supplementary.tex`). The Metrics paragraph now says what an `N_F` ratio is ("0.6 means 40% fewer
candidates") and that bracketed intervals are 95% CIs and differences are in percentage points. Every
"examined X times as many candidates" was rewritten as "examined N% fewer candidates (ratio X, 95% CI ...)".
The percentages are new macros generated from the stored results (`confPoneReduction`, `nxConeReduction`,
`nxCfourShort`, ...), so no number is typed by hand. No result changed: the regenerated tables differ from
the submitted ones only by the new macros and the M4/M9 labels.

**Other.** The secondary hypotheses H1, H2 and H5 are defined where they are first named. The repository
address is the current one (`untiojovial/AXISFORGE3D`; the old address redirects).

## Before submitting again

- Rebuild the PDFs with the official Springer Nature template (see `README.md`); the committed PDFs are the
  submitted version. A local build with an older public copy of `sn-jnl.cls` compiled without errors in the
  manuscript text.
- Update the commit of the "submitted version" in the Code availability statement and in `title_page.tex`.
- Rewrite `cover_letter.md` for the new journal (it still names *Intelligent Service Robotics*).
- Consider a full read-through for density: the Results sections still carry many statistics per sentence.
