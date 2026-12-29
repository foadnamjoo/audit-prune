# Changes from the lab repository

Every file below is a verbatim copy of its lab-repo source except for the edits listed.

* `scripts/table3_v11.py`: moved from results/v1_1_rescore/scripts/; repository root resolved relative to the file; f02 loaded from scripts/; no longer reads two result files that are not in this repository, so `results/v1_1_rescore/table3_v1_1.json` has no comparison with the earlier cohort version
* `scripts/encode_splice_v11.py`: moved from results/v1_1_rescore/scripts/; repository root resolved relative to the file
* `scripts/f02_clustered_table4.py`: moved from audits/iclr_new_checks/scripts/; repository root resolved relative to the file
* `scripts/a8_numbers.py`: moved from audits/iclr_repair_results/scripts/; repository root resolved relative to the file; output written to results/
* `scripts/audit_halubench_contamination.py`: moved from rebuttal_2026/; repository root resolved relative to the file; output written to results/halubench_contamination_results.json
* `scripts/render_theta_sweep_figure.py`: removed a preview PNG written to the author's Desktop
* `scripts/render_cross_dataset_figure_v8.py`: MEDHALLU_AUDIT_ONLY=1 renders the paper's Figure 3; the superseded layout script was removed
* `scripts/medhallu/medhallu_perm2000.py`: audits only the full 10k MedHallu pool (the paper's row); the MedHallu-3101 subset arm was removed with that release
* `scripts/medhallu/build_medhallu_figure_rows.py`: writes only the full-MedHallu row (the paper's); MedHallu-3101 row and a fallback path removed
* `scripts/run_aflite_baseline.py`: docstring run line uses `python` instead of a local interpreter path
* `scripts/run_random_subset_fidelity.py`: docstring run line uses `python` instead of a local interpreter path
* `CITATION.cff`: software title and paper title updated to the current manuscript
* `results/table2_random_rows.json`: the Table 2 random-subset and Audit-Prune rows extracted from a larger internal results file; only the fields the paper prints are kept
* `results/medhallu_perm2000.json`: only the `MedHallu full` block (the paper's row) is kept
* new scripts: `scripts/run_audit_prune_surface6.py`, `scripts/make_table5_category_retention.py`, `scripts/make_table9_cohort_funnel.py`, `scripts/make_table2_random_rows.py`
* `README.md` and `hf_release/README.md` (dataset card) are new; the dataset card drops the withdrawn HaluEval-645 and MedHallu-3101 releases
* Grouped folds: the scripts with unshuffled grouped folds import `GroupKFold` from the new `scripts/fixed_folds.py`. The folds of
  scikit-learn depend, for paired data, on the processor and on the version; the new file repeats the order used for the paper. The
  results we checked agree with the paper.
* `scripts/reproduce_truthfulqa476.py`, `scripts/repair_permutation_b10000.py`: `penalty="l2"` (the default) is not written out any more,
  because scikit-learn 1.10 does not know this option.
* added: `scripts/run_aflite_robustness.py` with `results/aflite_robustness_surface6.json` (Appendix B; newly implemented and
  checked against the recorded results), `scripts/build_other_answer_embeddings.py` (the three embeddings that only this check uses),
  prompts and raw generations of batches 2 and 3
* `scripts/medhallu/medhallu_pool.py`: compares the rebuilt pool with a recorded checksum of the pool used for the paper and writes the
  file that `medhallu_perm2000.py` reads. Before, it stopped on its first run, because it looked for this file, which is not included.
* added: `scripts/make_table6_ablation.py` (ablation at theta = 0.53; newly written, gives the recorded values)
