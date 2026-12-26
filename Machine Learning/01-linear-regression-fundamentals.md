# Linear Regression: Fundamentals

## 1. What is Machine Learning?

### What?
Machine Learning (ML) is a way of teaching computers to learn patterns from historical data and use those patterns to make predictions.

### Why?
Instead of manually writing rules for every situation, we allow the computer to learn rules from examples.

### When?
When we have historical data and want to predict an outcome or discover patterns.

### Industry example
An e-commerce company uses historical customer data to predict how much a customer might spend next month.

### Types of Machine Learning

| Type | Meaning | Example |
|---|---|---|
| Supervised learning | Learns from labelled data | Predict house prices |
| Unsupervised learning | Finds patterns without labelled answers | Customer segmentation |
| Semi-supervised learning | Uses a small amount of labelled data and a large amount of unlabelled data | Image classification |

Linear Regression is a **supervised learning algorithm**.

---

## 2. What is Linear Regression?

### What?
Linear Regression is a supervised machine learning algorithm used to predict a numerical value by finding a relationship between input variables and an output variable.

### Why?
To understand how different factors influence an outcome and predict future values.

### When?
When the target variable is continuous or numerical.

Examples:
- Predicting house prices.
- Predicting employee salaries.
- Predicting monthly sales.
- Predicting delivery time.

### How?
The model finds the best-fitting straight line through the data points.

### Mathematical formula

For one input variable:

\[
y = b_0 + b_1x
\]

For multiple input variables:

\[
y = b_0+b_1x_1+b_2x_2+\cdots+b_kx_k
\]

Where:

- \(y\): Predicted output.
- \(b_0\): Intercept.
- \(b_1,b_2\): Coefficients.
- \(x_1,x_2\): Input features.

### Example

Suppose we want to predict house prices based on house size.

| House size (sq. ft.) | Price (₹ lakh) |
|---:|---:|
| 500 | 25 |
| 1000 | 50 |
| 1500 | 75 |

The relationship is:

\[
Price = 0 + 0.05 \times Size
\]

For a 1200 sq. ft. house:

\[
Price = 0 + 0.05(1200)
\]

\[
Price = ₹60 \text{ lakh}
\]

The model predicts ₹60 lakh.

---

## 3. Independent and Dependent Variables

### What?

**Independent variable (X):** The input feature used to make a prediction.

**Dependent variable (Y):** The output we want to predict.

### Why?
We need to distinguish what information we use from what we want to predict.

### Example

Predicting house prices:

| Variable | Type |
|---|---|
| House size | Independent |
| Number of bedrooms | Independent |
| Number of bathrooms | Independent |
| House price | Dependent |

### Mathematical representation

\[
Y = f(X)
\]

This means the output Y depends on the input X through a learned relationship.

---

## 4. What is a Dataset?

### What?
A dataset is a collection of records organized into rows and columns.

### Example

| House size | Bedrooms | Price |
|---:|---:|---:|
| 500 | 1 | 25 |
| 1000 | 2 | 50 |
| 1500 | 3 | 75 |

- Rows represent observations.
- Columns represent features or target variables.

### Important terms

| Term | Meaning |
|---|---|
| Observation | One row of data |
| Feature | Input column |
| Target | Output column |
| Training data | Data used to train the model |
| Testing data | Data used to evaluate the model |

---

## 5. What is Correlation?

### What?
Correlation measures the strength and direction of the relationship between two variables.

### Why?
To understand whether two variables move together.

### When?
During exploratory data analysis (EDA), before building a regression model.

### Mathematical formula: Pearson correlation

\[
r =
\frac{\sum (x_i-\bar{x})(y_i-\bar{y})}
{\sqrt{\sum(x_i-\bar{x})^2\sum(y_i-\bar{y})^2}}
\]

Where:

- \(x_i,y_i\): Individual observations.
- \(\bar{x},\bar{y}\): Mean values.
- \(r\): Correlation coefficient.

### Interpretation

| Correlation | Meaning |
|---:|---|
| +1 | Perfect positive linear relationship |
| +0.8 | Strong positive relationship |
| 0 | No linear relationship |
| -0.8 | Strong negative relationship |
| -1 | Perfect negative linear relationship |

### Mathematical example

Suppose:

| Study hours (X) | Marks (Y) |
|---:|---:|
| 1 | 10 |
| 2 | 20 |
| 3 | 30 |

Means:

\[
\bar{x}=2,\quad \bar{y}=20
\]

Calculate the numerator:

\[
(-1)(-10)+(0)(0)+(1)(10)=20
\]

Calculate the denominator:

\[
\sqrt{(1+0+1)(100+0+100)}
\]

\[
=\sqrt{2\times200}=20
\]

Therefore:

\[
r=\frac{20}{20}=1
\]

There is a perfect positive linear relationship.

### Correlation does not mean causation

If ice cream sales and swimming accidents increase together, it does not mean ice cream causes accidents. Hot weather may influence both.

---

## 6. Correlation Matrix

### What?
A correlation matrix shows correlations between multiple numerical variables.

### Why?
To identify relationships and possible redundancy between features.

### Example

| | House size | Bedrooms | Bathrooms |
|---|---:|---:|---:|
| House size | 1.00 | 0.90 | 0.85 |
| Bedrooms | 0.90 | 1.00 | 0.60 |
| Bathrooms | 0.85 | 0.60 | 1.00 |

### Interpretation

- House size and bedrooms have a strong positive correlation.
- House size and bathrooms also have a strong positive correlation.
- Bedrooms and bathrooms have a moderate positive correlation.

### Important
Correlation matrix checks two variables at a time. It is useful for initial exploration, but it may not identify all forms of multicollinearity.

---

## 7. What is Ordinary Least Squares (OLS)?

### What?
Ordinary Least Squares is a method used to find the best-fitting regression line by minimizing the sum of squared prediction errors.

### Why?
We need a systematic way to find the best model coefficients.

### How?
1. Make predictions.
2. Calculate prediction errors.
3. Square the errors.
4. Add all squared errors.
5. Find coefficients that minimize this total.

### Mathematical formula

\[
SSE=\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

Where:

- \(y_i\): Actual value.
- \(\hat{y}_i\): Predicted value.
- \(n\): Number of observations.
- SSE: Sum of Squared Errors.

OLS finds the coefficients that minimize SSE.

### Example

Actual house prices:

| Actual | Predicted | Error | Squared error |
|---:|---:|---:|---:|
| 25 | 24 | 1 | 1 |
| 50 | 48 | 2 | 4 |
| 75 | 72 | 3 | 9 |

\[
SSE=1+4+9=14
\]

The model's total squared error is 14.

OLS tries to find coefficients that make this value as small as possible.

---

## 8. What is a Residual?

### What?
A residual is the difference between the actual value and the predicted value.

### Formula

\[
e_i=y_i-\hat{y}_i
\]

### Interpretation

- Positive residual: Model predicted too low.
- Negative residual: Model predicted too high.
- Zero residual: Prediction was exact.

### Example

Actual price = ₹50 lakh.

Predicted price = ₹45 lakh.

\[
Residual=50-45=5
\]

The model underestimated the price by ₹5 lakh.

### Why are residuals important?
Residuals help us understand how well the model fits the data and whether the model assumptions are reasonable.

---

## 9. Understanding SST, SSR and SSE

These three terms help us understand how much variation exists in the target and how much the model explains.

### A. SST: Total Sum of Squares

Measures the total variation in actual values around their mean.

\[
SST=\sum(y_i-\bar{y})^2
\]

### B. SSE: Sum of Squared Errors

Measures the variation left unexplained by the model.

\[
SSE=\sum(y_i-\hat{y}_i)^2
\]

### C. SSR: Regression Sum of Squares

Measures the variation explained by the model.

\[
SSR=\sum(\hat{y}_i-\bar{y})^2
\]

For ordinary least squares with an intercept:

\[
SST=SSR+SSE
\]

### Mathematical example

Actual values:

\[
y=[10,20,30]
\]

Predicted values:

\[
\hat{y}=[12,20,28]
\]

Mean of actual values:

\[
\bar{y}=\frac{10+20+30}{3}=20
\]

**Step 1: Calculate SST**

\[
SST=(10-20)^2+(20-20)^2+(30-20)^2
\]

\[
SST=100+0+100=200
\]

**Step 2: Calculate SSE**

\[
SSE=(10-12)^2+(20-20)^2+(30-28)^2
\]

\[
SSE=4+0+4=8
\]

**Step 3: Calculate SSR**

\[
SSR=(12-20)^2+(20-20)^2+(28-20)^2
\]

\[
SSR=64+0+64=128
\]

The example predictions above are not an OLS fit with an intercept because they do not satisfy the decomposition. For an OLS-consistent example, use predictions:

\[
\hat{y}=[12,20,28]
\]

These predictions have mean 20, so:

\[
SSR=128,\quad SSE=8,\quad SST=200
\]

However, \(SSR+SSE=136\), not 200. This is because the residuals are not orthogonal to the fitted values, so these predictions are not an OLS fit for this dataset.

**Key takeaway:** The decomposition applies to fitted values from OLS with an intercept, not arbitrary predictions.

---

## 10. What is the Intercept?

### What?
The intercept is the predicted value of the target when all input variables are zero.

### Formula

\[
y=b_0+b_1x
\]

When \(x=0\):

\[
y=b_0
\]

### Example

\[
Price=10+2(Size)
\]

When size is zero:

\[
Price=10+2(0)=10
\]

The intercept is 10.

### Interpretation
The model predicts a price of 10 when size is zero.

In real-world problems, zero may not be meaningful. The intercept is still mathematically necessary in many regression models.

---

## 11. What is a Regression Coefficient?

### What?
A coefficient tells us how much the predicted target changes when an input feature increases by one unit, while other features remain constant.

### Formula

\[
Y=b_0+b_1X_1+b_2X_2
\]

### Example

\[
HousePrice=10+5(Size)+3(Bedrooms)
\]

Interpretation:

- Size coefficient = 5.
- Bedrooms coefficient = 3.

Holding bedrooms constant, one additional unit of size increases predicted price by 5 units.

Holding size constant, one additional bedroom increases predicted price by 3 units.

### Important
A coefficient does not automatically prove causation. It describes the model's estimated relationship.

---

## 12. Simple vs Multiple Linear Regression

| Simple Linear Regression | Multiple Linear Regression |
|---|---|
| One independent variable | Two or more independent variables |
| One coefficient | Multiple coefficients |
| Easy to visualize | Harder to visualize |
| Example: Price from size | Price from size, bedrooms and location |

### Formulas

Simple:

\[
Y=b_0+b_1X
\]

Multiple:

\[
Y=b_0+b_1X_1+b_2X_2+\cdots+b_kX_k
\]

### Industry example
Predicting employee salary using experience, education, location and skills is a multiple linear regression problem.
