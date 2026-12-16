# Cover letter: International Journal of Intelligent Robotics and Applications

Text to paste or upload in the journal's submission system. Fill in the date; confirm the two sentences marked
*(author)* before sending.

---

[date]

To the Editor-in-Chief, *International Journal of Intelligent Robotics and Applications*

Dear Professor Yin,

Please consider the manuscript *"Learned Grasp Candidate Ordering with Feasibility Priors and Bounded Fallback: Two
Prospective Confirmations in Simulation"* for publication as an original research article, through the
subscription (non-open-access) route.

**Question.** Sampling-based grasp planners examine candidate grasps one at a time and return the first one that
passes kinematic, collision and stability checks. A learned model can reorder the candidates so that fewer are
examined, but the order also decides which grasp is executed. The manuscript asks whether such an order reduces the
search on objects not used to design it, whether that changes the robustness of the returned grasp, and whether
fewer examined candidates mean less planning time once the models run inside the planner.

**Design.** All experiments are in simulation. Two confirmatory studies used 500 procedurally generated EGAD objects
that played no part in development; for each, the method, hypotheses and analysis were committed in Git, with
SHA-256 digests, before any object was planned. The learned models are evaluated bit-exactly inside the planner.

**Main findings.**

1. The learned orders examined 39.1% fewer candidates than the original order in the first study (95% confidence
   interval 28.9–48.4%) and 55.1% fewer in the second (43.3–64.4%).
2. The robustness of the returned grasps was non-inferior to the original order's within a 5-percentage-point
   margin, only narrowly in the first study; the robustness gains seen during development did not replicate.
3. Total planning time did not decrease (ratio 0.998, 95% confidence interval 0.978–1.019), because generating the
   candidate catalogue dominates the cost.
4. Interleaving the learned order with the original one bounds the number of examined candidates by twice that of
   the better order; this is a known property, stated with its conditions and checked on every object.

**Why it fits the journal.** The study concerns intelligent manipulation for service and industrial robots: what a
learned component changes inside a complete grasp planner. We report negative and mixed results deliberately,
because they tell practitioners where learned candidate ordering helps (search effort) and where it does not
(planning time in a generation-dominated planner, and robustness on a new object population). Code, protocols,
frozen models and per-object results are public (repository and commit in the Data and Code availability
statements; withheld from the anonymised copy if the review is double-anonymised).

**Previous submission** *(author: keep or delete)*. An earlier version was declined without review by another
Springer journal on presentation grounds (notation and the presentation of numerical results in the abstract). The
manuscript has since been revised throughout; no result changed.

**Preprint.** Versions of the manuscript have been publicly available in the project repository since November 2026.

**Relation to the author's master's thesis.** E. Pérez González, *Robot grasping with Bayesian optimization informed
with foundational models*, Universidad de Zaragoza, 2025 (degree work, not peer reviewed). It studied sequential
Bayesian optimisation of grasps for a humanoid hand. The present study is independent, later work on a different
problem and reuses no text, figure or result of the thesis.

**Use of AI.** Claude Code (Anthropic) was used substantially, under the author's direction, to implement the
software, run the experiments, assist with the statistical analysis, draft the text and revise its presentation;
ChatGPT (OpenAI) for methodological, literature and editorial consultation and critical review. No AI system is an
author, and no figure was produced by a generative image model (Fig. 3 shows renders of the MuJoCo simulation used in
the experiments). The use is described in the Methods and in the Statements and Declarations.

**Files.** Manuscript (PDF and LaTeX source, Springer Nature template), Online Resource 1 (ESM_1.pdf), title page,
and an ethics statement.

**Exclusive submission** *(author: confirm)*. The manuscript has not been published and is not under consideration
elsewhere.

Suggested reviewers: none.

Sincerely,

Eduardo Pérez González
Independent Researcher, Zaragoza, Spain
eduperez2000g@gmail.com · ORCID https://orcid.org/0009-0007-0303-8839
