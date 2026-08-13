# Kolmogorov-Arnold Networks for Atherosclerotic Cardiovascular Risk Prediction

Assessing the risk of future atherosclerotic cardiovascular disease (ASCVD) is crucial in clinical practice but continues to pose significant challenges. The Kolmogorov–Arnold Network (KAN) has recently emerged as an alternative to traditional multi-layer perceptrons (MLPs). This study aimed to develop a 10-year ASCVD risk prediction model using KAN and compare its performance with existing conventional and other machine-learning-based models. We utilized data from 2,116,621 individuals in the Korean National Health Insurance Service cohort to train and validate the models. We developed models using MLP, logistic regression, and random forest models, in addition to KAN. Conventional risk prediction equations included PREVENT, Pooled Cohort Equations, the Korean Risk Prediction Model, and SCORE2. We evaluated the models using the area under the receiver operating characteristic curve (AUROC) and area under the precision-recall curve (AUPRC). The KAN-based model achieved an AUROC of 0.7765 (95% confidence intervals, 0.7731–0.7799) and an AUPRC of 0.1550 (95% bootstrap CI, 0.1511–0.1593) showing statistically significant but numerically modest improvement in discrimination compared with comparator models. KAN provided interpretability by enabling extraction of symbolic formulas and visualization of individual risk factor contributions through pruned network graphs. We further assessed the influence of risk factors on ASCVD prediction using Shapley Additive Explanations analysis, ablation studies, and model output visualizations. The KAN-based model demonstrated competitive discrimination and greater model interpretability in predicting ASCVD risk compared with comparator models. These findings suggest that KAN is a promising alternative to other machine-learning models in cardiovascular medicine.

> This code is intended for research use only. It is not a validated clinical decision-support tool.

## Repository structure

- `launcher.py`: model-training and evaluation entry point
- `cfg/`: predictor definitions and hyperparameter grids
- `trainer/`: KAN, MLP, and conventional machine-learning trainers
- `models/`: neural-network and risk-equation implementations
- `new_kan/`: KAN implementation used in the training pipeline
- `utils/`: data splitting, preprocessing, and evaluation utilities

## Data

Individual-level study data are not distributed with this repository. Access is governed by the respective data providers and applicable institutional approvals.
