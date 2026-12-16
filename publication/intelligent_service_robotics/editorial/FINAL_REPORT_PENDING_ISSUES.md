# Final report: open issues

The revision addresses every point of the editor's decision (abstract, numerical presentation, notation) and the
broader presentation problems found in the audit. All scientific artifacts are unchanged
(`SCIENTIFIC_INVARIANCE_REPORT.md`). These items remain and need the author:

| ID | Issue | Why it is open | What to do |
|---|---|---|---|
| P1 (E27) | The PDFs were built with an older public copy of `sn-jnl.cls` (2019, v0.1) | The official class (v12) is not reachable from the build environment | Copy the official `sn-jnl.cls` and `sn-mathphys-num.bst` next to `main.tex`, rebuild in the order of `README.md`, inspect every page |
| P2 (E28) | Target journal not chosen; cover letter still addressed to *Intelligent Service Robotics* | Author's decision | Pick the journal, adapt to its guidelines, rewrite the cover letter |
| P3 (E29) | Code availability cites the submitted commit | The revision commit is final only after the author's approval | Insert the final commit |
| P4 (E22) | The anonymous copy cites the author's master's thesis in the third person | Some journals ask authors to anonymise self-citations entirely | Follow the target journal's rule |
| P5 (E20) | No figure with rendered EGAD objects, catalogue and simulated scene | Meshes are not in the repository; producing renders means downloading and rendering assets, which this revision did not do | Optional: render real EGAD meshes with their catalogue and the MuJoCo scene from the experiment's scripts; do not use generated imagery |
| P6 (E25) | Preprints and proceedings without Crossref records (arXiv, PMLR, JMLR, NeurIPS) were not re-checked live | arXiv is not reachable from this environment | Check those entries on arXiv/publisher pages before submission; check whether any preprint has since been published |
| P7 | Near-ties in the fused-order encoding were not quantified | Per-candidate scores are not stored | Optional: re-run the replay on stored catalogues to count pairs closer than 3×10^-6 (does not affect any result, which refers to the implemented order) |
| P8 | Length: 18 pages in the older template | Depends on the target journal's limit | Check after rebuilding with the official template; Online Resource 1 can take more development detail |

Nothing in this list requires changing a result, a model, a protocol or the analysis.
