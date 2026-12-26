# Linear Regression: Assumptions, Diagnostics and Model Inference

## 1. What are Linear Regression Assumptions?

### What?
Assumptions are conditions that help us understand whether the regression model and its statistical conclusions are reliable.

### Why?
If important assumptions are violated, statistical tests, confidence intervals and conclusions may become unreliable.

### Main assumptions

1. Linearity.
2. Independence of errors.
3. Zero conditional mean.
4. Homoscedasticity.
5. No perfect multicollinearity.
6. Normality of errors for classical statistical inference.

---

## 2. Linearity

### What?
The relationship between the predictors and the expected target should be linear in the model parameters.

### Why?
A standard Linear Regression model assumes that changes in predictors can be represented through a linear combination of coefficients.

### Formula

\[
Y=b_0+b_1X_1+b_2X_2+\epsilon
\]

### Example

Suppose house price increases approximately by ₹5 lakh for every additional 100 sq. ft.

That is a linear relationship.

### How to check?
Plot actual values against predictors and examine residual plots.

### What if violated?
Consider transformations, polynomial terms or a more suitable model.

---

## 3. Independence of Errors

### What?
The error for one observation should not depend on the error of another observation.

### Why?
Correlated errors can make standard errors and statistical tests unreliable.

### Example

Suppose we predict daily sales.

Today's sales may be related to yesterday's sales. Errors from consecutive days may also be related.

This is called autocorrelation.

### How to check?
- Residuals plotted over time.
- Durbin-Watson test for suitable time-ordered regression data.

### Important
Randomly splitting time-series data can cause leakage. Time-based splitting is often more appropriate.

---

## 4. Zero Conditional Mean

### What?
The expected error should be zero for every combination of predictor values.

### Formula

\[
E(\epsilon|X)=0
\]

### Simple meaning
The model's errors should not systematically depend on the input features.

### Why?
If an important factor is missing and is related to both the predictors and the target, coefficient estimates can become biased.

### Example

Predicting salaries using years of experience but ignoring job level.

If job level is related to experience and salary, leaving it out may distort the estimated relationship between experience and salary.

---

## 5. Homoscedasticity

### What?
Homoscedasticity means the residuals have approximately constant variance across predictor or fitted values.

### Formula

\[
Var(\epsilon|X)=\sigma^2
\]

### Example

Suppose prediction errors are:

| Predicted price range | Residual spread |
|---|---|
| Low | Small |
| Medium | Small |
| High | Small |

This suggests approximately constant variance.

### How to check?
Plot residuals against predicted values.

A roughly consistent vertical spread is a good sign.

---

## 6. Heteroscedasticity

### What?
Heteroscedasticity means residual variance changes across predictor or fitted values.

### Example

| Predicted price range | Residual spread |
|---|---|
| Low | Small |
| Medium | Medium |
| High | Large |

The errors become more spread out as predicted price increases.

### Why is it a problem?
- Ordinary least squares coefficients may still be unbiased under the other relevant assumptions.
- Standard errors may be incorrect.
- P-values and confidence intervals may become unreliable.

### How to handle it?
- Use heteroscedasticity-robust standard errors.
- Transform variables when appropriate.
- Consider a more suitable model.

---

## 7. Normality of Residuals

### What?
For classical small-sample statistical inference, regression errors are often assumed to be normally distributed conditional on the predictors.

### Formula

\[
\epsilon|X\sim N(0,\sigma^2)
\]

### Simple meaning
The errors should approximately follow a bell-shaped distribution around zero.

### Why?
This supports classical t-tests, F-tests and confidence intervals under the usual regression assumptions.

### How to check?
- Histogram of residuals.
- Q-Q plot.
- Statistical normality tests.

### Important
Normality is not required to calculate ordinary least squares coefficients. It is also not a requirement for making predictions.

---

## 8. What is Multicollinearity?

### What?
Multicollinearity happens when two or more independent variables are strongly related to each other.

### Why?
The model may struggle to separate the individual contribution of each feature.

### Example

Predicting house prices using:

- House size.
- Number of bedrooms.
- Number of bathrooms.

Larger houses generally have more bedrooms and bathrooms.

These features may contain overlapping information.

### Possible problems
- Unstable coefficients.
- Larger standard errors.
- Difficult interpretation of individual feature effects.
- Coefficients may change significantly when data changes.

### How to identify?
1. Correlation matrix.
2. Variance Inflation Factor (VIF).

---

## 9. What is Variance Inflation Factor (VIF)?

### What?
VIF measures how much a predictor is explained by all the other independent variables.

It is used to diagnose multicollinearity.

### Why?
A correlation matrix checks two variables at a time. VIF checks one predictor against all the remaining predictors together.

### Formula

\[
VIF_i=\frac{1}{1-R_i^2}
\]

Where:

- \(VIF_i\): VIF of predictor \(i\).
- \(R_i^2\): R-squared from a regression where predictor \(i\) is the target and all other predictors are the inputs.

### How to calculate VIF?

Suppose we want to calculate VIF for house size.

1. Create another regression model.
2. Target = House size.
3. Inputs = Bedrooms and bathrooms.
4. Train the model.
5. Calculate its R-squared.
6. Use that R-squared in the VIF formula.

### Mathematical example

Suppose the auxiliary regression gives:

\[
R^2=0.90
\]

Then:

\[
VIF=\frac{1}{1-0.90}
\]

\[
VIF=\frac{1}{0.10}=10
\]

This means 90% of the variation in house size can be explained by bedrooms and bathrooms together.

### Common interpretation guidelines

| VIF | Interpretation |
|---:|---|
| 1 | No linear relationship with the other predictors |
| 1 to 5 | Often acceptable |
| 5 to 10 | Potential concern |
| Above 10 | High multicollinearity concern |

These are guidelines, not strict universal thresholds.

### Correlation matrix vs VIF

| Correlation matrix | VIF |
|---|---|
| Checks pairs of variables | Checks one predictor against all other predictors |
| Useful for initial exploration | Useful for deeper multicollinearity diagnosis |
| May miss combined relationships | Can detect combined linear relationships |

### Python example

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd

X_with_constant = sm.add_constant(X)

vif = pd.DataFrame()
vif["Feature"] = X_with_constant.columns
vif["VIF"] = [
    variance_inflation_factor(
        X_with_constant.values, i
    )
    for i in range(X_with_constant.shape[1])
]

print(vif)
```

The constant/intercept is generally not interpreted as a predictor VIF.

---

## 10. What is Model Inference?

### What?
Model inference means understanding what a trained model has learned and drawing conclusions from its estimated relationships.

### Why?
Prediction alone does not tell us why the model produces a particular result.

We also want to understand:
- Which features matter?
- What direction is their relationship?
- Are the relationships statistically significant?
- Are the model assumptions reasonable?

### What should we check?

| Check | What does it tell us? |
|---|---|
| R² | How much variation does the model explain? |
| Adjusted R² | Does model fit remain good after accounting for predictors? |
| Coefficients | What is the estimated effect of each feature? |
| P-values | Is there statistical evidence of a non-zero coefficient? |
| VIF | Is multicollinearity a concern? |
| Residual analysis | Are errors showing patterns? |
| Homoscedasticity | Is residual variance approximately constant? |
| Normality | Are residuals approximately normal for classical inference? |
| Train-test performance | Does the model generalize to unseen data? |

---

## 11. What is a P-value?

### What?
A p-value measures how surprising the observed test statistic would be if the null hypothesis were true.

In regression, we commonly test whether a coefficient is zero.

### Hypotheses

\[
H_0:\beta_i=0
\]

\[
H_1:\beta_i\neq0
\]

### Common interpretation

| P-value | Typical interpretation |
|---:|---|
| Below 0.05 | Evidence against the null hypothesis |
| Above 0.05 | Insufficient evidence to reject the null hypothesis |

### Example

Suppose the coefficient for house size has:

\[
p=0.001
\]

Since:

\[
0.001<0.05
\]

We reject the null hypothesis at the 5% significance level.

There is statistical evidence that the coefficient is different from zero.

### Important
A small p-value does not prove that a feature causes the target to change. It also does not measure the size or business importance of the effect.

---

## 12. What is a t-statistic?

### What?
The t-statistic measures how many standard errors an estimated coefficient is away from the hypothesized value, usually zero.

### Formula

\[
t=\frac{\hat{\beta}_i-0}{SE(\hat{\beta}_i)}
\]

Where:

- \(\hat{\beta}_i\): Estimated coefficient.
- \(SE\): Standard error of the coefficient.

### Example

Suppose:

\[
\hat{\beta}=5
\]

\[
SE=1
\]

Then:

\[
t=\frac{5}{1}=5
\]

A t-statistic of 5 is far from zero and may provide strong evidence against the null hypothesis, depending on the degrees of freedom.

---

## 13. What is a Confidence Interval?

### What?
A confidence interval gives a range of plausible values for a population coefficient under the statistical model.

### Formula

A common 95% confidence interval is:

\[
\hat{\beta}\pm t_{critical}\times SE(\hat{\beta})
\]

### Example

Suppose:

\[
\hat{\beta}=5,\quad SE=1
\]

For a simplified large-sample illustration, use 1.96:

\[
5\pm1.96(1)
\]

\[
[3.04,6.96]
\]

The estimated coefficient is 5, with a 95% confidence interval of approximately 3.04 to 6.96.

### Interpretation
The interval does not contain zero, which is consistent with evidence of a non-zero coefficient at the corresponding two-sided significance level.

---

## 14. How to Perform Linear Regression in Python

### Example: College Graduation Rate Dataset

The goal is to predict `Grad.Rate` using the other available columns.

### Step 1: Import libraries

```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
```

### Step 2: Load data

```python
df = pd.read_excel("College.xlsx")

df.head()
```

### Step 3: Remove university name

```python
df = df.drop(columns=["Unnamed: 0"])
```

### Step 4: Understand numerical columns

```python
df.describe().round(2)
```

### Step 5: Convert categorical data

```python
df = pd.get_dummies(
    df,
    columns=["Private"],
    drop_first=True,
    dtype=int
)
```

`drop_first=True` removes one category to avoid redundant dummy variables.

### Step 6: Separate features and target

```python
X = df.drop(columns=["Grad.Rate"])
y = df["Grad.Rate"]
```

### Step 7: Split data

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)
```

### Step 8: Train model

```python
model = LinearRegression()

model.fit(X_train, y_train)
```

### Step 9: Check coefficients

```python
coefficients = pd.Series(
    model.coef_,
    index=X.columns
)

coefficients.round(2)
```

### Step 10: Check intercept

```python
round(model.intercept_, 2)
```

### Step 11: Make predictions

```python
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
```

### Step 12: Evaluate model

```python
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
```

### Step 13: Display results

```python
results = pd.DataFrame({
    "Metric": ["R2", "MSE", "MAE"],
    "Training": [
        round(train_r2, 2),
        round(train_mse, 2),
        round(train_mae, 2)
    ],
    "Testing": [
        round(test_r2, 2),
        round(test_mse, 2),
        round(test_mae, 2)
    ]
})

results
```

### Results from our College dataset

| Metric | Training | Testing |
|---|---:|---:|
| R² | 0.46 | 0.44 |
| MSE | 160.59 | 160.48 |
| MAE | 9.37 | 9.60 |

Intercept:

\[
34.94
\]

Selected coefficients:

| Feature | Coefficient |
|---|---:|
| Top10perc | 0.03 |
| Top25perc | 0.14 |
| PhD | 0.14 |
| Terminal | -0.11 |
| perc.alumni | 0.34 |
| Private_Yes | 5.05 |

### Interpretation

- Training R² = 0.46: The model explains approximately 46% of training variation.
- Testing R² = 0.44: The model explains approximately 44% of testing variation.
- Training and testing R² are close, so there is no obvious large generalization gap.
- Testing MAE = 9.60: Predictions are off by about 9.6 graduation-rate points on average.

The coefficient for `Private_Yes` means that, holding the other predictors constant, private colleges have an estimated graduation rate 5.05 points higher than public colleges in this fitted model.

This is an association, not proof of causation.

---

## 15. Linear Regression Interview Checklist

### Fundamental questions

1. What is Linear Regression?
2. What is the difference between simple and multiple regression?
3. What are independent and dependent variables?
4. What is the difference between correlation and regression?
5. What is OLS?
6. What is a residual?
7. What are SST, SSR and SSE?
8. What is an intercept?
9. How do you interpret a coefficient?

### Model evaluation questions

10. What is R²?
11. What is Adjusted R²?
12. What is the difference between MSE, RMSE and MAE?
13. What is overfitting?
14. What is underfitting?
15. Why do we split training and testing data?

### Optimization questions

16. What is Gradient Descent?
17. What is a learning rate?
18. What is a cost function?
19. What is regularisation?
20. What is the difference between Ridge and Lasso?

### Diagnostics and inference questions

21. What are Linear Regression assumptions?
22. What is homoscedasticity?
23. What is heteroscedasticity?
24. Why do we check residual normality?
25. What is multicollinearity?
26. What is VIF?
27. What is a p-value?
28. What is a t-statistic?
29. What is a confidence interval?
30. What is model inference?

---

## 16. Quick Revision Sheet

| Concept | Remember this |
|---|---|
| Linear Regression | Predicts a numerical value |
| OLS | Minimizes squared errors |
| Residual | Actual minus predicted |
| SST | Total variation |
| SSE | Unexplained variation |
| SSR | Explained variation |
| R² | Fraction of variation explained |
| Adjusted R² | R² adjusted for number of predictors |
| MSE | Average squared error |
| RMSE | Square root of MSE |
| MAE | Average absolute error |
| Gradient Descent | Iteratively reduces cost |
| Learning Rate | Controls update size |
| Standardization | Uses mean and standard deviation |
| Min-Max Scaling | Uses minimum and maximum |
| Robust Scaling | Uses median and IQR |
| Ridge | L2 penalty |
| Lasso | L1 penalty |
| Overfitting | Learns training data too closely |
| Underfitting | Fails to learn important patterns |
| Correlation | Pairwise relationship |
| VIF | Multicollinearity diagnostic |
| P-value | Evidence against a null hypothesis |
| Homoscedasticity | Constant residual variance |
| Heteroscedasticity | Changing residual variance |
| Model inference | Understands model relationships and reliability |

---

## 17. Important Notes and Common Mistakes

1. High R² does not automatically mean a model is good.
2. Correlation does not imply causation.
3. Normality is an assumption for classical statistical inference, not a requirement for calculating OLS coefficients.
4. VIF is not the same as correlation.
5. Adjusted R² is not a direct multicollinearity measure.
6. A small p-value does not mean a feature has a large business impact.
7. A coefficient describes the estimated change in the target, holding other features constant.
8. Always evaluate performance on unseen data.
9. Do not fit preprocessing transformations on the complete dataset before splitting.
10. Do not remove features solely because their VIF is high. Understand their business meaning first.

---

## 18. Recommended Learning Sequence

Follow this order when revising:

1. Understand the dataset and its variables.
2. Learn correlation and correlation matrices.
3. Understand Linear Regression and its equation.
4. Learn coefficients and intercepts.
5. Understand residuals, SSE, SSR and SST.
6. Learn OLS and cost functions.
7. Understand Gradient Descent.
8. Learn R², Adjusted R², MSE, RMSE and MAE.
9. Learn train-test splitting, overfitting and underfitting.
10. Understand feature scaling and regularisation.
11. Learn regression assumptions and residual diagnostics.
12. Understand multicollinearity and VIF.
13. Learn p-values, t-statistics and confidence intervals.
14. Practise the complete Python workflow.

**Final goal:** Be able to build a Linear Regression model, explain its coefficients, evaluate its predictions, diagnose its problems and defend your decisions in a senior developer or ML engineer interview.
