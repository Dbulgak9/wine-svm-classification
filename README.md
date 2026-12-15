# Wine Quality Classification Using SVM

## Project Overview

This machine learning project focuses on predicting red wine quality based on its physicochemical properties using Support Vector Machines (SVM).

The main objective is to build a binary classification model, compare different kernel functions, and identify the optimal hyperparameters using cross-validation.

## Dataset

The dataset contains physicochemical characteristics of red wine.

- Original dataset: 1,599 observations
- Duplicate records removed: 240
- Final dataset: 1,359 observations
- Number of input features: 11
- Target variable: `quality`

The target variable was transformed into two classes:

- **Bad wine (0):** quality score from 3 to 6.
- **Good wine (1):** quality score from 7 to 8.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code

## Project Workflow

1. Data loading and preliminary analysis.
2. Data cleaning and duplicate removal.
3. Exploratory data analysis (EDA).
4. Feature distribution and correlation analysis.
5. Target variable transformation and encoding.
6. Train-test split (80/20) with stratification.
7. Feature standardization using StandardScaler.
8. SVM model development using Pipeline.
9. Hyperparameter optimization using GridSearchCV.
10. Model evaluation using 5-fold cross-validation.
11. Confusion matrix and classification report.
12. Comparison with a baseline model.

## Kernel Comparison

Four SVM kernel functions were evaluated:

| Kernel | Cross-validation Accuracy |
|---|---:|
| RBF | **88.13%** |
| Polynomial | 87.31% |
| Linear | 86.48% |
| Sigmoid | 86.48% |

## Best Model Parameters

| Parameter | Value |
|---|---|
| Algorithm | SVC |
| Kernel | RBF |
| C | 1 |
| Gamma | 1 |
| Cross-validation folds | 5 |
| Random state (data split) | 42 |

## Model Performance

| Metric | Result |
|---|---:|
| Cross-validation accuracy | 88.13% |
| Test accuracy | 87.50% |
| Baseline accuracy | 86.40% |
| Accuracy improvement | +1.10 pp |
| Weighted F1-score | 0.84 |

## Confusion Matrix

| Actual / Predicted | Bad wine | Good wine |
|---|---:|---:|
| Bad wine | 233 | 2 |
| Good wine | 32 | 5 |

## Key Findings

- Alcohol has the strongest positive correlation with wine quality (0.48).
- Volatile acidity has the strongest negative correlation with wine quality (-0.40).
- The RBF kernel achieved the highest cross-validation accuracy among the tested kernels.
- The optimized SVM model outperformed the baseline classifier.
- Class imbalance remains a significant challenge, with a recall of approximately 0.14 for the Good wine class.

## Potential Improvements

- Class weight optimization.
- Oversampling and undersampling techniques.
- Additional hyperparameter tuning.
- Optimization using F1-score and balanced accuracy.

## Repository Structure

- `wine_svm_classification.ipynb` — complete machine learning project.
- `winequality-red.csv` — original dataset.
- `README.md` — project documentation.

## Conclusion

The project demonstrates the application of Support Vector Machines to a binary classification problem, including data preprocessing, exploratory data analysis, kernel selection, hyperparameter optimization, and model evaluation.

The RBF kernel achieved the best accuracy among the tested configurations. However, further optimization is required to improve the detection of high-quality wines.

## Author

Dmitry Bulgakov

Machine Learning and Data Science Portfolio Project.
