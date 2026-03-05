# Hyperparameter Tuning: RandomizedSearchCV vs GridSearchCV

This notebook demonstrates hyperparameter tuning on the Diabetes dataset from scikit-learn, comparing the performance and efficiency of RandomizedSearchCV and GridSearchCV for a Gradient Boosting Regressor.

## Overview

Machine learning models often have parameters (hyperparameters) that are not learned during training but can affect model performance. Hyperparameter tuning helps find the best combination of these parameters.
This notebook:
- Uses GradientBoostingRegressor to predict diabetes progression.
- Implements both GridSearchCV and RandomizedSearchCV.
- Compares model performance, computation time, and best hyperparameters.

## Technologies Used

- Python 3.13
- scikit-learn for dataset, model, and hyperparameter tuning
- pandas, numpy for data handling

## Dataset

- Diabetes Dataset from sklearn.datasets
- 442 instances, 10 numerical features
- quantitative measure of disease progression one year after baseline
- Features include age, sex, BMI, blood pressure, and six blood serum measurements

## Hyperparameter Tuning Approach

### 1. GridSearchCV
Exhaustively searches all combinations of specified hyperparameters.
Pros: Finds the true best combination within the grid.
Cons: Can be very slow if grid is large.
Example hyperparameter grid:
```python
set1 = {
    "learning_rate":[0.15,0.1,0.01,0.05],
    "n_estimators":[100,150,200,250]
}
```
### 2. RandomizedSearchCV
Randomly samples a fixed number of hyperparameter combinations from the grid.
Pros: Faster, especially with large hyperparameter spaces.
Cons: Might miss the optimal combination if the sample size is small.
Example hyperparameter distribution:
```python
set2 = {
    "learning_rate":[0.15,0.1,0.01,0.05],
    "n_estimators":[100,150,200,250],
    "max_depth" :[3,4,5,6,8,10,12,15],
    "min_samples_split":[100,200,300,400,500],
    "min_samples_leaf":[25,50,75,100,],
    "subsample":[0.4,0.6,0.8]
}
```

## Workflow
- Load the Diabetes dataset.
- Split data into training and testing sets.
- Initialize GradientBoostingRegressor.
- Perform GridSearchCV and RandomizedSearchCV with 5-fold cross-validation.
- Evaluate the best parameters and model performance .
- Compare computation time and accuracy between the two search methods.

## Results
GridSearchCV takes longer but guarantees the best combination within the specified grid.
RandomizedSearchCV is faster and often finds a combination close to optimal.
Both methods improve the model’s predictive performance over default hyperparameters.

## How to Run
- Clone or download the repository.
- Install dependencies:
```Bash
pip install scikit-learn pandas numpy
```
## Files
- `hyperparameter.ipynb` -main notebook
- `readme.md` - This documentation

## Resources
- [Scikit-learn GridSearchCV Documentation](https://scikit-learn.org/stable/modules/genearated/sklearn.model_selection.Grid_searchCV.html)
- [Scikit-learn RandomizedSearchCV Documentation](https://scikit-learn.org/stable/modules/genearated/sklearn.model_selection.Randomized_searchCV.html)
- [Diabetes Dataset Documentation](https://scikit-learn.org/stable/modeules/generated/sklearn.datasets.load_diabetes.html)

## Key Takeaways
- Hyperparameter tuning significantly improves model performance.
- GridSearchCV is ideal for small parameter spaces.
- RandomizedSearchCV is suitable for large hyperparameter spaces and faster experimentation.
- Understanding the trade-off between accuracy and computation time .