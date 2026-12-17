# Ten-minute presentation — study guide

AI-generated reference: independently reproduce the analysis and adapt the explanation to your own work.

## Slide 1
45 seconds. Explain what churn means. The customer snapshot contains 5,986 records; 1,587 churn and 4,399 stay. The aim is early risk ranking for targeted retention, not certainty or causation. The experiment is retrospective; a real prediction horizon is unknown.

## Slide 2
90 seconds. Show the contract chart and explain the 43.37%, 10.72% and 2.91% observed churn rates. Churners are newer and pay more at the median. No technical support is associated with higher churn. Do not claim that changing contract type causes lower churn. Full-file quality audit: no duplicate customer IDs; 10 blank total charges at zero tenure.

## Slide 3
75 seconds. Deterministic cleaning: customerID and exported index removed; 19 predictors; SeniorCitizen categorical; blank TotalCharges at zero tenure filled with zero as a stated assumption. All learned preprocessing is fitted within each CV fold, preventing leakage. Five stratified folds, fixed seed 42 and settings. AP chosen to rank churners; no threshold or hyperparameter tuning. Logistic regression is interpretable; forest captures nonlinear interactions; baseline sets context.

## Slide 4
120 seconds. CV: AP 0.664 for random forest vs 0.656 for LR; fold variation exceeds the margin, so do not claim a decisive win. LR has better F1 and nearly identical AUC. The selected forest was refit on all training data. On holdout: 799 TN, 81 FP, 163 FN, 155 TP. Recall is 155/318 = 48.74%, precision 155/236 = 65.68%. AUC describes discrimination, not accuracy. AP exceeds prevalence of 26.54%. A lower cutoff might help, but tune using validation data and business costs, not the test set.

## Slide 5
90 seconds. Permutation importance on the fixed holdout: tenure 0.075, contract 0.065, total charges 0.042, internet service 0.036. Bars show mean decrease in AP; error bars are shuffle SD, not confidence intervals. Importance does not show direction by itself; use EDA for descriptive patterns. Correlated variables complicate attribution. No model selection or refitting after this analysis.

## Slide 6
105 seconds. Recommendations are testable hypotheses, not proven interventions. First, offer flexible opt-in retention options, avoiding lock-ins. Second, improve onboarding for early-tenure users. Third, investigate fiber service and support quality, plus billing convenience. Finally, use risk scores to prioritize outreach while controlling contact costs, fairness and incentives. Measure incremental retention, net margin and customer satisfaction using a randomized or controlled pilot.

## Slide 7
75 seconds. The dataset is a single snapshot, so no known future prediction window. TotalCharges might be unavailable at prediction time, so validate timestamps. The forest misses 163 of 318 churners, and probability calibration/fairness/external validation are missing. Revalidate on a later period and choose a threshold with business costs and fairness constraints. Conclude that the prototype can inform research but is not production-ready.