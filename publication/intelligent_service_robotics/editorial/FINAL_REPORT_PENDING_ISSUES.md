# Final report: open issues

The revision addresses every point of the editor's decision (abstract, numerical presentation, notation) and the
broader presentation problems found in the audit. All scientific artifacts are unchanged
(`SCIENTIFIC_INVARIANCE_REPORT.md`). Second pass: the official template (former P1) and a figure with real EGAD objects (former P5) are done. These items remain and need the author:

| ID | Issue | Why it is open | What to do |
|---|---|---|---|
| P2 (E28) | Target journal not chosen; cover letter still addressed to *Intelligent Service Robotics* | Author's decision | Pick the journal, adapt to its guidelines, rewrite the cover letter |
| P3 (E29) | Code availability cites the submitted commit | The revision commit is final only after the author's approval | Insert the final commit |
| P4 (E22) | The anonymous copy cites the author's master's thesis in the third person | Some journals ask authors to anonymise self-citations entirely | Follow the target journal's rule |
| P6 (E25) | Preprints and proceedings without Crossref records (arXiv, PMLR, JMLR, NeurIPS) were not re-checked live | arXiv is not reachable from this environment | Check those entries on arXiv/publisher pages before submission; check whether any preprint has since been published |
| P7 | Near-ties in the fused-order encoding were not quantified | Per-candidate scores are not stored | Optional: re-run the replay on stored catalogues to count pairs closer than 3×10^-6 (does not affect any result, which refers to the implemented order) |
| P8 | Length: 19 pages (official template, two columns) plus 13 of Online Resource 1 | Depends on the target journal's limit | Check against the target journal; Online Resource 1 can take more development detail |

Nothing in this list requires changing a result, a model, a protocol or the analysis.
