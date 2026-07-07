# Ensemble_Models
## Project Overview
This project focuses on predicting loan default probabilities using various machine learning ensemble models. The goal is to identify the most effective model for forecasting loan defaults and to understand the key factors contributing to such events, providing valuable insights and valuable tools to firms for effective financial and managerial control.
### Dataset used for the project
The dataset used was the bank.csv downloaded into computer which contains information about loan applicants, including demographic details, financial history, and a target variable indicating loan default.
### How the data was processsed
the following steps ware taken to process the data to ensure error free analysis
* Categorical data; The education column was one-hot encoded into boolean dummy variables.
* Feature Selection: The loan_applicant_id column was dropped as it's not relevant for prediction.
* Missing data: Analysis shows that there were no missing data
* Renaming of columns: several columns were rename to provide clarity
* Splitting of dataset: the data was splitted into training and testing datasets
## Model Training and Evaluation
A number of ensemble models were trained and evaluated using the GridSearchCV as for hyperparameter tuning. The models include the following;
1. RandomForestClassifier
2. AdaBoostClassifier
3. GradientBoostingClassifier
4. XGBClassifier
5. StackingClassifier (composed of DecisionTreeClassifier, SVC, GaussianNB, with LogisticRegression as the final estimator)
### The Metrics used
* F1 Score: Used for cross-validation evaluation.
* Accuracy: Measured on both training and test sets.
* Classification Report: Provides precision, recall, and F1-score for each class.
* Confusion Matrix: Visualizes true positives, true negatives, false positives, and false negatives.
* ROC Curve and AUC: Compares the performance of different models in distinguishing between default and non-default cases.
## key Findings
1. RandomForestClassifier: Achieved an accuracy of 0.9586 on the training set and 0.9602 on the test set. Its cross-validation F1 score was approximately 0.775.
2. GradientBoostingClassifier and XGBoostClassifier: Outperformed other ensemble models in predicting loan default, sharing almost the same high performance. This is attributed to their similar parameters and use of decision trees to handle non-linearity.
3. AdaBoostClassifier: Was the least performing among the ensemble models, though still performing reasonably well
4. StackingClassifier: Performed well, falling between the upper and lower performance ranges of the individual boosting models.
## Feature Importance of the RandomForestClassifier
Feature importance raking of variables from the analysis of the RandomForestClassifier is as follows;
* household_income: 0.520306
* debt_to_income_ratio: 0.279253
* credit_card_debt: 0.106143
* years_with_current_employer: 0.050319
* other_debt: 0.038383
* years_at_current_address: 0.004375
* age: 0.001106
* edu_prof_course: 0.000049
* edu_high_schl: 0.000020
* edu_univ_degree: 0.000019
* edu_basic: 0.000016
* edu_Illiterate: 0.000011
This suggests that household_income and debt_to_income_ratio are the most significant predictors, while age and education level have minimal impact.
### Confusion Matrix Interpretation (RandomForestClassifier)
For the test set (8238 data points), the RandomForestClassifier yielded the following
1. True Negatives: 7317 (correctly classified as non-defaulters)
2. True Positives: 593 (correctly classified as loan defaulters)
3. False Negatives: 328 (misclassified as non-defaulters when they actually defaulted)
4. False Positives: 0 (no instances of non-defaulters misclassified as defaulters)
This results in an overall accuracy of 96% for the RandomForestClassifier.
### Model Application and Business Context
This model is highly valuable for financial institutions, government agencies, NGOs, and policymakers. It provides crucial insights into factors driving loan defaults, enabling strategic and sustainable financial decisions. By understanding these drivers, firms can make informed choices in developing technology-based services to automatically select creditworthy customers and structure financial instruments to enhance profitability. The project emphasizes the importance of model selection, as even a 7% difference in predictive power can translate to millions in revenue.
### Recommendations for Improvement
To further enhance model performance, the following recommendations are suggested:
* Regularization: Incorporating L1 and L2 regularization (with alpha and gamma parameters) in XGBoost.
* Hyperparameter Tuning: Fine-tuning learning rates and increasing n_estimators for boosting models (RandomForest does not use learning rate).
* Data Balancing: Using a more balanced dataset or techniques like SMOTE, especially for models like StackingClassifier that include SVC, LogisticRegression, DecisionTree, and GaussianNB.
* Data Quality: Combining data from diverse sources and using real-time datasets to capture short-term changes
* Comprehensive Hyperparameter Search: Employing GridSearchCV with a wider range of hyperparameters for optimal model performance.
### Technologies used
Python, Pandas, Numpy, Seaborn, Matplotlib, Scikit-learn (sklearn) which the following; [
    RandomForestClassifier
    AdaBoostClassifier
    GradientBoostingClassifier
    StackingClassifier
    StandardScaler
    confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
    train_test_split, cross_val_score, GridSearchCV
    DecisionTreeClassifier, SVC, GaussianNB, LogisticRegression
xgboost (XGBClassifier)]
