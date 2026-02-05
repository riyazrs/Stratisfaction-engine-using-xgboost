# Proactive Resource Allocation: Optimizing Social Care Resource Allocation using Predictive Analytics on Social Determinants of Health

This repository contains the code and notebooks for a data analytics project that aims to shift social care from a reactive to a proactive model.

## Abstract

This project addresses the critical inefficiency in social care resource allocation systems, which typically follow a reactive approach where interventions happen only after a crisis has occurred. The research proposes a switch to a "proactive" approach model by leveraging predictive analytics on Social Determinants of Health (SDOH) to identify vulnerable populations before they require emergency care or support, ultimately reducing costs.

Utilising the 2023 Behavioural Risk Factor Surveillance System (BRFSS) dataset, a custom Python ETL pipeline was developed to process and clean the raw data. The methodology involved extensive data auditing, logic-based cleaning, and Exploratory Data Analysis (EDA). The final model, an XGBoost classifier, is a robust mechanism for population-level risk screening.

## Problem Statement

The core issue lies in the operational invisibility of the vulnerable population. Current legacy models depend heavily on clinical history but fail to identify the population that is medically stable but socially at risk. Without a proper predictive analysis of non-clinical factors that could lead to health issues, social care agencies cannot shift to a proactive model.

The objective of this research is to develop a Predictive Risk Stratification Model using the 2023 CDC BRFSS dataset. By correlating socioeconomic variables (Income, Education) with chronic disease (Diabetes), the project aims to enable proactive resource allocation.

## Research Questions

*   **Predictive Efficacy:** Can the risk of chronic illness be reliably predicted by non-clinical SDOH variables?
*   **Financial Impact:** What is the relationship between reported health decline and the "Cost Barrier" variable?
*   **Post-Pandemic Risks:** Will "Frequent Mental Distress" and physical comorbidity be significantly correlated in 2023?

## Methodology

1.  **Data Source:** The 2023 Behavioral Risk Factor Surveillance System (BRFSS) dataset was used.
2.  **ETL Pipeline:** A custom Python ETL pipeline was built to extract, transform, and load the data. This involved a rigorous data audit and cleaning process, reducing 433,323 records to a clean, analysis-ready dataset of 261,611.
3.  **Modeling:** The problem was framed as a supervised binary classification task. An XGBoost model was trained to predict the probability of an individual having chronic diabetes based on SDOH factors.
4.  **Imbalance Handling:** The Synthetic Minority Over-sampling Technique (SMOTE) was applied to the training data to address severe class imbalance.
5.  **Evaluation:** The model was evaluated using a multi-dimensional framework, focusing on ROC-AUC and Recall. The final model achieved a ROC-AUC score of 0.81.

## Key Findings

*   **Poverty Gradient:** A strong inverse relationship was found between income and mental health. Respondents in the lowest income bracket reported a 300% higher frequency of poor mental health days compared to high-income earners.
*   **Healthcare Barriers:** 7.3% of the population faces immediate financial barriers to healthcare access.
*   **Demographic Fairness:** The model is most effective at identifying risk in the most vulnerable groups, achieving its highest Recall (72.15%) on the low-income population.

## Business Value and Recommendations

This project enables a shift from a reactive to a proactive social care model, offering significant business value:

*   **Early Warning System:** The model can identify high-risk individuals before a clinical crisis occurs, allowing for preventative care.
*   **Precision Targeting:** Instead of blanket funding, resources can be precisely targeted to the individuals who represent the highest future cost.
*   **Resource Allocation Engine:** A tiered allocation logic is proposed based on the model's risk scores, ranging from immediate home visits for acute social risk to digital health coaching for low-risk individuals.
*   **Actionable Recommendations:**
    *   Integrate model-driven risk heatmaps into social care workforce planning.
    *   Use the model to auto-qualify individuals facing cost barriers for Health Access Vouchers.
    *   Establish an MLOps practice for annual model recalibration to maintain fairness and sensitivity.

## Artefact

The primary artefact is a functional **Risk Stratification Engine** architected in Python using XGBoost. This MVP transforms raw 2023 BRFSS data into a deployable resource allocation tool for government social care.

## Conclusion

This research validates that Social Determinants of Health are robust, non-clinical predictors of chronic disease risk in the 2023 post-pandemic landscape. By adopting this Proactive Risk Stratification Engine, the state can shift from a crisis-only model to a preventative investment model, promising significant gains in resource efficiency and improved health equity.
