# Analysis and Evidence Notes

This document separates historical observations, implementation facts, and conclusions supported by the saved experiments. It consolidates the earlier pitfalls notes without treating every historical explanation as a verified diagnosis. The original notebooks, run artifacts, and PDFs remain unchanged.

The current result selection and execution instructions are in the [README](README.md). The [December 6 validation report](Records/final_validation_20261206/validation.json) identifies the formal runs and the scope of their checks.

## 1. Update schedules are part of the experiment

**Current implementation.** Figure 3 freezes weights across an entire training set, sums TD(λ) increments over its 10 episodes, and applies one update per epoch. It repeats the same set until convergence. Figures 4 and 5 freeze weights within each episode and update after the episode; each set is presented once. Figure 5 selects α from the resulting error surface.

The shared implementation uses accumulating traces. Terminal predictions are fixed at 0 for A and 1 for G, while RMS is evaluated only over B–F. Each training set starts from a separate weight vector filled with 0.5.

**Verified.** The tests include hand-computed episodes, repeated-state traces, terminal transitions, and independent forward-return comparisons. The formal Figure 4 audit replayed all 100 × 11 × 13 grid values using forward-return calculations, with a maximum absolute RMS difference of approximately 2.3e-13.

**Historical limitation.** Early notes attributed several curve changes to terminal handling, replacing traces, online updates, or initialization. Some entries have no saved implementation. The notebook cited for trace variants does not by itself establish a controlled comparison of historical implementations. Those explanations are not evidence that a particular variant caused the Figure 3 discrepancy.

Relevant code and tests: [Figure 3](src/Figure_3/experiment.py), [shared TD updates](src/rltd/td_lambda.py), [Figure 3 tests](tests/test_figure3.py), and [Figure 4 tests](tests/test_figure4_workflow.py).

## 2. A small update is not sufficient evidence of convergence

**Observed defect.** The former stopping condition used the magnitude of the α-scaled weight update. A sufficiently small α can make that update small even when the unscaled update residual remains large.

**Current rule.** Figure 3 evaluates the infinity norm of the unscaled training-set update at the returned weights:

$$
g(w)=\sum_{\text{episodes}}\sum_t \delta_t(w)e_t,\qquad
\lVert g(w)\rVert_\infty < 10^{-6}.
$$

This is a sum, not an average over episodes or transitions. Traces reset at each episode. The numerical tolerance therefore belongs to this specific residual definition.

The implementation records convergence status, epochs, final α, backoffs, residuals, and the last attempted update. An epoch limit, numerical failure, or step-size underflow is not silently reported as convergence. Failed samples remain in diagnostics rather than being removed to improve an average.

**Verified effects.** The [paired convergence audit](src/Figure_3/results/diagnostics/convergence_audit_20261130/summary.json) covered 96 cases: seeds 2 and 7, 12 training sets per seed, and λ in {0, 0.3, 0.8, 1}. All new runs converged. The largest old/new RMS difference was about 1.96e-5, and the largest new/direct fixed-point weight difference was about 4.66e-7. A deliberately tiny-α example demonstrated false early stopping under the old criterion.

The later formal 100-seed audit checked all 110,000 saved residuals independently. Its largest residual was about 9.99997e-7, below the configured threshold.

**Limit.** These results establish a real stopping-rule defect and the behavior of the corrected implementation on the tested data. They do not show that this defect caused the gap to Sutton's Figure 3, or that incomplete training must always increase RMS.

## 3. Training sets, episodes, and repeated presentations

The formal configuration is 100 training sets per seed and 10 episodes per set. Increasing `n_sets` increases the number of separately fitted weight vectors included in the mean. Increasing `sequences_per_set` changes the data available to each fit. Repeating a fixed Figure 3 set to convergence generates no additional episodes.

The old report stated `n_sets=2100` for Figure 3. The located evidence instead records 100:

- [April 21 archived configuration](Records/Figure_3/exp1/run_20260421_211835/config.json).
- [April 22 archived configuration](Records/Figure_3/exp2/run_20260422_150541/config.json).
- The original tracked `src/Figure_3/config.json`, introduced in commit `edae95a`.
- The formal single-seed and multi-seed configuration snapshots.

The later configuration change in commit `8778c09` replaced `tol` with `residual_tol`; it did not reduce `n_sets`. No located run artifact establishes a completed 2,100-set experiment. This is a documentation discrepancy, not evidence of a deliberate reduction in experimental scale.

The current multi-seed mean aggregates 10,000 training sets. A 2,100-set sensitivity study was discussed but has not been run. It is not part of the selected results.

## 4. Large errors and uncertainty bands

**Observed.** The formal Figure 4 multi-seed arrays contain large errors and variability at high α. The largest mean RMS on the base grid is approximately 13.01557, and the largest standard deviation is approximately 30.26142. The recomputed per-seed base-grid values match the historical saved array exactly; the [comparison record](Records/final_validation_20261206/figure4_precheck.json) also records agreement of the full-grid means.

**Interpretation.** Large errors can arise under unstable update settings. Long trajectories may contribute, but the recorded checks do not isolate trajectory length as the cause of a particular outlier. No causal attribution to PRNG or hardware differences has been established.

The earlier notes described episode lengths as “heavy-tailed (geometric).” A geometric tail is not heavy-tailed, and an unbounded episode length alone does not establish a heavy-tailed distribution. The earlier terminology should not be used to explain the observed errors.

**Plotting convention.** Raw RMS values are nonnegative. A mean-minus-standard-deviation band can nevertheless extend below zero; the displayed lower band is clipped at zero. This does not modify the saved RMS values. Limited-axis plots are accompanied by full-range plots, and the bands represent standard deviations across seed-level averages, not confidence intervals.

Historical notes also described nonmonotonic behavior at high α. Their proposed outlier and clipping explanations were not established by controlled comparisons. The current workflow retains the numerical values and rejects non-finite formal results.

## 5. Figure 5 depends on both the grid and the selection order

For multiple seeds, the implemented quantity is

$$
E_{\mathrm{best}}(\lambda)
=\min_{\alpha\in A}\frac{1}{S}\sum_{s=1}^{S}E_s(\lambda,\alpha).
$$

This generally differs from choosing a separate best α for each seed and then averaging. Exact ties select the smallest α after sorting the grid.

**Verified.** The selected 100-seed curve has its minimum at λ=0.2 and α=0.2, with mean RMS approximately 0.087461. The single-seed minimum is approximately 0.088439 at the same coordinates. The derivation, coordinate alignment, source identity, and seed-level aggregates are checked by the [Figure 5 tests](tests/test_figure5_workflow.py) and formal validation.

**Limit.** α is selected and evaluated on the same data. The curve is a descriptive minimum over the tested grid, not an independent test-set estimate or a continuous-parameter optimum. Selection effects are a possible statistical consideration, not a demonstrated explanation of the discrepancy with the paper.

The rapid entrypoint requires an explicit run directory, final index, or legacy NPZ. A standard Figure 5 run requires the full 11-λ grid; an eight-λ Figure 4 run is insufficient. Missing rows are not silently retrained. Legacy mean-only caches cannot establish individual seed identities and cannot be promoted as formal runs.

## 6. Similar trends do not establish numerical replication

The relevant reference for Figure 3 is the corrected figure included with the paper, not the original uncorrected U-shaped plot. The selected project curve increases with λ, with a steeper rise near the upper end. Its 100-seed mean RMS is approximately 0.121425 at λ=0 and 0.174967 at λ=1.

The absolute difference from the paper remains unresolved. Source audits, fixed-point checks, and multi-seed experiments support the current implementation within their stated scope. They do not establish why the original numerical values differ.

Finite-sample variation, unknown original data, PRNG choices, and environment differences were discussed as hypotheses. The project does not claim that any one of them explains the gap. Further full sweeps were not adopted solely to pursue a visual or numerical match without a specific testable hypothesis.

## 7. Saved evidence and historical provenance

Current runs preserve trajectories, configuration, numerical arrays, source snapshots, and validation metadata. Final selection is explicit. A successful artifact check establishes internal consistency; scientific interpretation remains a separate step.

The table below preserves the subjects and provenance limits of the original numbered notes. It does not certify that each historical bug or proposed fix occurred as described.

| Original note | Historical reference or claim | Current evidence status |
|---|---|---|
| 1: update schedules | Early setup; no run path recorded | Current schedules are documented and tested; the historical symptom-to-fix attribution is not recoverable |
| 2: terminal handling | Early setup; no run path recorded | Current boundary handling is tested; the claimed historical improvement is unverified |
| 3: replacing versus accumulating traces | `Records/Figure_4/exp5/Figure_4.ipynb` | The reference alone does not establish a controlled trace comparison |
| 4: online versus per-sequence updates | The same exp5 notebook | Current per-sequence behavior is verified; historical claims of lower error under online updates remain unverified |
| 5: negative plotted RMS | Original source reported as deleted | Current raw RMS is nonnegative; lower-band clipping is a display convention |
| 6: larger `n_sets` and spikes | `Records/Figure_4/exp8/Figure_4.ipynb` | Historical settings exist; a causal trajectory-length explanation has not been isolated |
| 7: best-α extraction | Early setup; no run path recorded | Current mean-before-minimum selection is verified; the paper's exact search grid has not been recovered |
| 8: initialization | Early setup; no run path recorded | Current initialization is 0.5; the historical effect of a zero initialization is unverified |
| 9: convergence runtime | Snapshot reportedly not saved | Current stopping diagnostics and formal execution times are recorded; no historical speedup is certified |
| 10: overflow | Snapshot reportedly not saved | Current failure states and backoff behavior are tested; backoff alone does not prove convergence |
| 11: large seed variation | `Records/Figure_4/Figure_4_seed.ipynb` | The historical notebook exists; current variation is measured, but the reference alone does not establish its cause |
| 12: high-α nonmonotonicity | The same historical sweep reference | The old explanation remains a hypothesis |
| 13: mismatch with the paper | General comparison | Qualitative agreement and numerical disagreement are reported separately; causal attribution remains open |

