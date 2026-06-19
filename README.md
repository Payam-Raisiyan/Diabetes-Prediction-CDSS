# Diabetes Prediction Clinical Decision Support System (CDSS)

## Project Overview
This repository contains an end-to-end data analysis and machine learning pipeline developed to predict the onset of diabetes. The project upgrades an isolated statistical model into a fully operational Clinical Decision Support System (CDSS).

## System Architecture
1. **Data Imputation:** Handled structural missing values using the Multiple Imputation by Chained Equations (MICE) algorithm.
2. **Feature Engineering:** Addressed dataset skewness via logarithmic transformations and mitigated multicollinearity by neutralizing highly correlated variables.
3. **Machine Learning Model:** Deployed a linear Logistic Regression algorithm optimized with balanced class weights to strictly control Type I and Type II errors.
4. **Explainable AI (XAI):** Integrated SHAP (Shapley Additive exPlanations) to mathematically decompose the model's logic and provide feature impact transparency.

## Visual Assets & Business Intelligence
The analytical outputs are visualized through an interactive Power BI dashboard, structured in two layers:
* **Micro-Level:** Individual screening capabilities with a dynamic Decision Threshold.
* **Macro-Level:** Global model stability evaluation and confusion matrix monitoring.
### Dashboard Previews

#### Micro-Level: Individual Patient Screening
*Demonstrating the dynamic SHAP waterfall chart across different diagnostic states.*

**1. Healthy State Prediction**
![Micro Level - Healthy](Dashboards/Screenshots/Micro%20level%20-Healthy.png)

**2. Borderline State Prediction**
![Micro Level - Borderline](Dashboards/Screenshots/Micro%20level%20-Borderline.png)

**3. Diabetic State Prediction**
![Micro Level - Diabetic](Dashboards/Screenshots/Micro%20level%20-Diabetic.png)

---

#### Macro-Level: Global Model Analytics
*Monitoring confusion matrix and evaluation metrics fluctuations across varying decision thresholds.*

**1. Decision Threshold: 0.40**
![Macro Level - Threshold 40](Dashboards/Screenshots/Macro%20level%20-Threshold%2040.png)

**2. Decision Threshold: 0.50 (Baseline)**
![Macro Level - Threshold 50](Dashboards/Screenshots/Macro%20level%20-Threshold%2050.png)

**3. Decision Threshold: 0.60**
![Macro Level - Threshold 60](Dashboards/Screenshots/Macro%20level%20-Threshold%2060.png)


## Tech Stack
* **Core Programming & Path Routing:** Python, OS Module
* **Data Manipulation & Linear Algebra:** Pandas, NumPy
* **Statistical Analysis:** SciPy (Shapiro-Wilk, Point-Biserial, Skewness, Kurtosis)
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning & Preprocessing:** Scikit-Learn (MICE, StandardScaler, Logistic Regression, Random Forest, Metrics)
* **Explainable AI (XAI):** SHAP
* **Business Intelligence:** Microsoft Power BI