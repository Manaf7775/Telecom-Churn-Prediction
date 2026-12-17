# Classroom checklist

This package is an AI-generated worked reference. Your assignment requires your own code and analysis; do not submit unchanged or misrepresent authorship. Confirm permitted AI use and independently reproduce and explain the workflow.

1. Run the CLI and inspect the notebooks in order; reproduce your own code and results in accordance with the course rules.
2. Review the README findings and verify the figures against your experiment.
3. Adapt the seven-slide deck and rehearse using SPEAKER_NOTES.md (10 minutes total).
4. Check whether the instructor rescheduled the 3 December 2026 presentation and how to send the GitHub link.
5. Create your own repository, keep the course CSV private unless redistribution is allowed, and ensure the instructor has access.
6. Only publish work you are permitted to share; disclose AI assistance where required.

## Questions to practice

- Why remove ID and exported index? They identify rows rather than meaningful patterns.
- Why stratify? Keep positive/negative proportions consistent.
- Why use a pipeline? Fit transformations on training folds, not evaluation data.
- Why average precision? It summarizes precision–recall ranking quality and accounts for minority-class prevalence.
- Why not rely on accuracy? Predicting everyone stays yields about 73.5% accuracy but zero recall.
- Why random forest? Highest mean AP under the predeclared rule, with only a small margin over logistic regression.
- What is recall? The fraction of actual churners caught: 155/318.
- What is precision? The fraction of churn alerts that are true churners: 155/236.
- What is ROC-AUC? Ranking discrimination across thresholds, not accuracy.
- Is feature importance causal? No, it measures predictive contribution and correlated features can share importance.
- How to improve? Choose threshold on validation data using real costs, test temporal generalization, calibration and fairness.
