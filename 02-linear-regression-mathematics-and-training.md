# Linear Regression: Mathematics, Training and Evaluation

## 1. What is a Cost Function?

### What?
A cost function measures how wrong the model's predictions are.

### Why?
The model needs a numerical measure to understand whether its predictions are improving or getting worse.

### Common cost function: Mean Squared Error (MSE)

\[
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

### Interpretation
- Lower MSE means smaller average squared errors.
- Higher MSE means larger average squared errors.
- MSE heavily penalizes large errors because errors are squared.

### Example

Actual values:

\[
y=[10,20,30]
\]

Predicted values:

\[
\hat{y}=[12,20,28]
\]

Errors:

\[
[-2,0,2]
\]

Squared errors:

\[
[4,0,4]
\]

\[
MSE=\frac{4+0+4}{3}
\]

\[
MSE=2.67
\]

The average squared error is 2.67.

---

## 2. What is Gradient Descent?

### What?
Gradient Descent is an optimization algorithm that repeatedly adjusts model parameters to reduce the cost function.

### Why?
For complex models, finding the best parameters directly may be difficult. Gradient Descent provides an iterative way to improve them.

### When?
Used in many machine learning algorithms, especially when the optimization problem is too large or complex for a direct solution.

### How?
1. Start with initial parameter values.
2. Calculate the cost.
3. Calculate the gradient.
4. Update the parameters.
5. Repeat until the cost stops improving sufficiently.

### Mathematical formula

\[
\theta_{new}=\theta_{old}-\alpha\frac{\partial J}{\partial\theta}
\]

Where:

- \(\theta\): Model parameter.
- \(\alpha\): Learning rate.
- \(J\): Cost function.
- \(\frac{\partial J}{\partial\theta}\): Gradient of the cost.

### Interpretation
The gradient tells us which direction increases the cost. We move in the opposite direction to reduce it.

### Simple numerical example

Suppose:

\[
J(w)=(w-5)^2
\]

The derivative is:

\[
\frac{dJ}{dw}=2(w-5)
\]

Assume:

\[
w=1,\quad \alpha=0.1
\]

Gradient:

\[
2(1-5)=-8
\]

Update:

\[
w_{new}=1-0.1(-8)
\]

\[
w_{new}=1.8
\]

The parameter moved from 1 to 1.8, closer to the optimal value 5.

### What is Learning Rate?

Learning rate controls the size of each parameter update.

| Learning rate | Result |
|---|---|
| Too small | Training is slow |
| Too large | May overshoot or fail to converge |
| Appropriate | Usually converges efficiently |

---

## 3. What is R-squared (R²)?

### What?
R² measures how much of the variation in the target variable is explained by the regression model.

### Why?
To understand how well the model explains the data.

### Formula

\[
R^2=1-\frac{SSE}{SST}
\]

Where:

- SSE: Unexplained variation.
- SST: Total variation.

### Interpretation

| R² | Meaning |
|---:|---|
| 1.0 | Perfect fit |
| 0.8 | 80% of variation explained |
| 0.5 | 50% of variation explained |
| 0 | No improvement over predicting the mean, under the usual evaluation setup |
| Negative | Worse than predicting the mean |

### Mathematical example

Suppose:

\[
SST=200
\]

\[
SSE=40
\]

Then:

\[
R^2=1-\frac{40}{200}
\]

\[
R^2=1-0.2=0.8
\]

The model explains 80% of the variation in the target.

### Important
R² does not prove causation and does not directly tell us the average prediction error.

---

## 4. What is Adjusted R-squared?

### What?
Adjusted R² is a modified version of R² that accounts for the number of predictors used in the model.

### Why?
Ordinary R² usually stays the same or increases when we add more predictors, even if those predictors are not useful.

Adjusted R² penalizes unnecessary predictors.

### Formula

\[
Adjusted\ R^2 =
1-\left(\frac{(1-R^2)(n-1)}{n-k-1}\right)
\]

Where:

- \(n\): Number of observations.
- \(k\): Number of independent variables.
- \(R^2\): Ordinary R-squared.

### Mathematical example

Suppose:

\[
R^2=0.80,\quad n=100,\quad k=3
\]

\[
Adjusted\ R^2 =
1-\frac{(1-0.80)(100-1)}{100-3-1}
\]

\[
=1-\frac{0.20\times99}{96}
\]

\[
=1-0.20625
\]

\[
Adjusted\ R^2=0.79375
\]

### Interpretation
R² is 0.80, but after accounting for the number of predictors, Adjusted R² is approximately 0.794.

### Important
Adjusted R² is not a direct multicollinearity measure. Use VIF to investigate multicollinearity.

---

## 5. What are MSE, RMSE and MAE?

These metrics measure prediction errors.

### A. Mean Squared Error (MSE)

\[
MSE=\frac{1}{n}\sum(y_i-\hat{y}_i)^2
\]

Measures the average squared error.

Example:

Actual: [10, 20, 30]

Predicted: [12, 20, 28]

\[
MSE=\frac{4+0+4}{3}=2.67
\]

### B. Root Mean Squared Error (RMSE)

\[
RMSE=\sqrt{MSE}
\]

\[
RMSE=\sqrt{2.67}=1.63
\]

RMSE is in the same unit as the target.

### C. Mean Absolute Error (MAE)

\[
MAE=\frac{1}{n}\sum|y_i-\hat{y}_i|
\]

\[
MAE=\frac{2+0+2}{3}=1.33
\]

MAE represents the average absolute prediction error.

### Comparison

| Metric | Meaning | Sensitive to large errors? |
|---|---|---|
| MSE | Average squared error | Yes, strongly |
| RMSE | Square root of MSE | Yes |
| MAE | Average absolute error | Less sensitive |

### When to use?
- MSE: When large errors should be penalized strongly.
- RMSE: When you want error in the original unit but still penalize large errors.
- MAE: When you want a straightforward average error.

---

## 6. Training and Testing Data

### What?
We divide the dataset into two parts:

- Training data: Used to teach the model.
- Testing data: Used to evaluate the model on unseen observations.

### Why?
A model may perform very well on training data but poorly on new data.

We want to know whether it can generalize.

### Common split

- 70% training.
- 30% testing.

### Example

Suppose we have 1,000 records.

\[
Training=1000\times0.70=700
\]

\[
Testing=1000\times0.30=300
\]

### Interpretation

| Result | Possible meaning |
|---|---|
| Train performance good, test performance good | Good generalization |
| Train good, test poor | Possible overfitting |
| Train poor, test poor | Possible underfitting |

### Python example

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)
```

`random_state=42` makes the random split reproducible.

---

## 7. What is Overfitting?

### What?
Overfitting happens when a model learns the training data too closely, including noise and random patterns.

### Why?
The model may fail to perform well on new data.

### Example

| Metric | Training | Testing |
|---|---:|---:|
| R² | 0.98 | 0.55 |

The model explains 98% of training variation but only 55% of testing variation.

This is a warning sign of overfitting.

### How to reduce it?
- Reduce unnecessary features.
- Use regularisation.
- Collect more training data.
- Use cross-validation.
- Simplify the model.

---

## 8. What is Underfitting?

### What?
Underfitting happens when the model is too simple to learn the important patterns in the data.

### Example

| Metric | Training | Testing |
|---|---:|---:|
| R² | 0.30 | 0.25 |

Both results are poor.

### How to reduce it?
- Add useful features.
- Use a more suitable model.
- Capture important nonlinear relationships.
- Reduce excessive regularisation.

---

## 9. What is Feature Scaling?

### What?
Feature scaling brings numerical features onto comparable scales.

### Why?
Features can have very different ranges.

Example:

| Feature | Range |
|---|---:|
| House size | 500 to 5000 |
| Bedrooms | 1 to 5 |
| House age | 1 to 100 |

Some algorithms are sensitive to feature scale.

### When?
Especially useful for:
- Gradient Descent.
- Ridge and Lasso.
- K-Nearest Neighbours.
- Support Vector Machines.

Tree-based algorithms generally do not require feature scaling.

### A. Standardization

Transforms values to have approximately zero mean and unit standard deviation.

\[
z=\frac{x-\mu}{\sigma}
\]

Example:

\[
x=80,\quad \mu=50,\quad \sigma=10
\]

\[
z=\frac{80-50}{10}=3
\]

The standardized value is 3.

### B. Min-Max Normalization

Scales values into a specified range, usually 0 to 1.

\[
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
\]

Example:

\[
x=80,\quad x_{min}=20,\quad x_{max}=100
\]

\[
x'=\frac{80-20}{100-20}
\]

\[
x'=0.75
\]

### C. Robust Scaling

Uses the median and interquartile range.

\[
x'=\frac{x-\text{Median}}{IQR}
\]

Where:

\[
IQR=Q3-Q1
\]

Useful when the dataset contains outliers.

### Comparison

| Method | Uses | Best suited for |
|---|---|---|
| Standardization | Mean and standard deviation | General numerical features |
| Min-Max | Minimum and maximum | Fixed-range scaling |
| Robust | Median and IQR | Data with outliers |

### Important
For a fair model evaluation, fit the scaler only on training data and use that fitted scaler to transform testing data. This prevents data leakage.

---

## 10. What is Regularisation?

### What?
Regularisation adds a penalty to the model's cost function to discourage unnecessarily large coefficients.

### Why?
It helps reduce overfitting and coefficient instability.

### A. Ridge Regression (L2)

Adds the squared coefficients as a penalty.

\[
J = SSE+\lambda\sum_{j=1}^{k}b_j^2
\]

### B. Lasso Regression (L1)

Adds the absolute coefficients as a penalty.

\[
J = SSE+\lambda\sum_{j=1}^{k}|b_j|
\]

### Interpretation

| Method | Behaviour |
|---|---|
| Ridge | Shrinks coefficients towards zero |
| Lasso | Can shrink some coefficients exactly to zero |

### What is Lambda?

\(\lambda\) controls the strength of the penalty.

- Small lambda: Less regularisation.
- Large lambda: More regularisation.

### Example

Suppose the original coefficients are:

\[
[10,8,5]
\]

After regularisation:

Ridge might produce:

\[
[7,6,3]
\]

Lasso might produce:

\[
[8,5,0]
\]

Lasso has removed one feature by setting its coefficient to zero.

### When to use?
- Ridge: When many features contribute and coefficients need stabilising.
- Lasso: When feature selection is also useful.

### Important
Feature scaling is generally important before applying Ridge or Lasso because the penalty depends on coefficient sizes.

---

## 11. Champion and Challenger Models

### What?
A champion model is the model currently performing best in production.

A challenger model is a new model being evaluated against the champion.

### Why?
We should not replace a production model just because a new model has been built.

### Example

| Metric | Champion | Challenger |
|---|---:|---:|
| Test R² | 0.82 | 0.87 |
| Test MAE | 12 | 9 |

The challenger looks better based on these metrics.

However, before replacing the champion, we should also check:
- Performance on representative data.
- Stability.
- Latency.
- Business impact.
- Fairness and operational requirements.

### Industry usage
Common in production ML systems where models are regularly retrained and compared.
