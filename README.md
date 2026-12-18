**Product Sales Analysis & Price Prediction**
A Python-based machine learning project that explores a product sales
dataset and builds Multiple Linear Regression models to predict
order-level TotalPrice. The project demonstrates exploratory data
analysis (EDA), correlation analysis, feature standardization, and
Principal Component Analysis (PCA).
Project status: Analysis workflow documented. Model performance
values are intentionally not reported here because no verified
execution results were supplied.

Project Overview
This project uses a sales dataset containing 1,500 records and 19
columns. It examines how selected order attributes relate to the
recorded total price and compares linear regression using:
1. The original numerical features.
2. Standardized numerical features.
3. PCA-transformed features retaining 95% of training-set variance.
4. (Optional experiment) PCA restricted to two components.
Project objectives
- Inspect and understand the sales dataset.
- Explore numerical relationships and distributions using
  visualizations.
- Examine correlations among numeric variables.
- Train a multiple linear regression model.
- Compare model performance before and after feature standardization.
- Apply PCA to reduce feature dimensionality and evaluate its effect
  on prediction.
- Practice a reproducible train/test machine learning workflow.
Dataset
File: Product-Sales-Region.csv

Size: 1,500 rows × 19 columns

The dataset includes order, product, customer, sales, payment,
promotion, shipping, and regional information.

  Column            Description
  knime           Date-like field included in the source file
Region          Sales region
Product         Product category/name
Quantity        Number of units in the order
UnitPrice       Unit price
StoreLocation   Store identifier/location
CustomerType    Customer segment (for example, Retail or Wholesale)
Discount        Discount value recorded for the order
Salesperson     Salesperson associated with the order
TotalPrice      Recorded order total; prediction target
PaymentMethod   Payment method
Promotion       Promotion code, when present
Returned        Return indicator (0/1 in this file)
OrderID         Order identifier
CustomerName    Customer label
ShippingCost    Shipping cost
OrderDate       Order date
DeliveryDate    Delivery date
RegionManager   Regional manager
Variables used in the regression example
The supplied analysis code selects four numerical predictors:
- Quantity
- UnitPrice
- Discount
- ShippingCost
Target: TotalPrice

The other dataset columns are not used as predictors in the supplied
regression workflow.
Data-quality note
The source CSV contains 370 missing values in Promotion; the other 18
columns have no missing values in the inspected file. The supplied model
does not use Promotion, so this missingness does not affect the
four-feature example. If additional columns are used in future models,
missing values and categorical variables should be handled explicitly.
Methods and Workflow
1. Data loading and inspection
Pandas loads the CSV file. head() is used to preview records, and the
dataset can be inspected using shape, info(), and isna().sum().
2. Exploratory Data Analysis
Seaborn's pairplot() is used to visualize pairwise relationships and
distributions. A correlation heatmap can be created from the numeric
columns to inspect linear associations.
3. Train/test split
The data is divided into:
- 80% training data
- 20% testing data
The example uses random_state=0 so the split can be reproduced.
4. Multiple Linear Regression
A LinearRegression model is fitted using the four selected predictors.
The model is evaluated on the held-out test set using the estimator's
.score() method, which returns the coefficient of determination
((R^2)) for regression.

The fitted coefficients and intercept describe the model in the feature
scale used for training.
5. Feature standardization
StandardScaler transforms each predictor using its training-set mean
and standard deviation. Standardization is useful when features have
different scales and is particularly important before applying PCA.
6. Principal Component Analysis
PCA transforms the standardized predictors into principal components.
The 95% variance experiment retains enough components to explain at
least 95% of the variance in the training predictors. A separate
two-component experiment can be used to explore more aggressive
dimensionality reduction.
7. Model comparison
Compare test-set (R^2) values for the original, standardized, and
PCA-based regression models. For a more complete evaluation, also report
metrics such as MAE and RMSE.
Important Methodological Notes
- Prevent data leakage: Split the data before fitting
  StandardScaler or PCA. Fit each transformer on X_train only,
  then use transform() on X_test.
- Use the same split: Compare models on the same held-out test
  observations.
- Scaling and ordinary linear regression: With an intercept and no
  regularization, standardizing predictors generally changes
  coefficient scales but not the model's fitted predictions in exact
  arithmetic. PCA can change predictions because it may discard
  information.
- Interpret PCA carefully: Principal components are combinations
  of the original predictors; their regression coefficients are not
  directly interpretable as the original feature coefficients.
- Check the target definition: In the sample records, TotalPrice
  appears consistent with quantity × unit price after discount.
  Confirm the dataset's business definition before interpreting model
  performance. ShippingCost may not contribute to this target if
  shipping is excluded from TotalPrice.
- Avoid unsupported performance claims: Add actual (R^2), MAE,
  and RMSE values only after running the notebook and validating the
  results.
- Consider a baseline: Compare the model against a simple
  mean-prediction baseline and inspect residuals before drawing
  conclusions.
Getting Started
Requirements
- Python 3.9 or later (a compatible Python 3 environment is
  recommended)
- Jupyter Notebook or JupyterLab
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
Installation
Clone the repository:
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
Create and activate a virtual environment (recommended):
python -m venv .venv
On macOS/Linux:
source .venv/bin/activate
On Windows:
.venv\Scripts\activate
Install dependencies:
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
Add the dataset
Place Product-Sales-Region.csv in the project data directory, for
example:
project/
├── data/
│   └── Product-Sales-Region.csv
├── notebooks/
│   └── product_sales_analysis.ipynb
├── README.md
└── requirements.txt
Update the notebook's CSV path to match your local location. A portable
relative path is preferable to a machine-specific path such as
/Volumes/....
Run the analysis
Start Jupyter:
jupyter notebook
Open notebooks/product_sales_analysis.ipynb and run the cells in
order.
Suggested Repository Structure
product-sales-analysis/
├── data/
│   └── Product-Sales-Region.csv
├── notebooks/
│   └── product_sales_analysis.ipynb
├── README.md
└── requirements.txt
If the dataset is large or contains sensitive customer information,
consider keeping it out of the public repository and documenting how to
obtain it instead.
Future Improvements
- Add robust data validation and date parsing.
- Investigate the relationship between TotalPrice, discounts, and
  shipping costs.
- Compare linear regression with regularized models such as Ridge and
  Lasso.
- Use cross-validation for more reliable model assessment.
- Evaluate residuals and check regression assumptions.
- Explore categorical predictors with suitable encoding.
- Add visual comparisons of actual versus predicted values.
- Record validated model metrics and experiment settings.
Tools & Technologies
- Python --- analysis and model development
- Pandas & NumPy --- data manipulation
- Matplotlib & Seaborn --- visualization
- Scikit-learn --- preprocessing, PCA, train/test splitting, and
  regression
- Jupyter Notebook --- interactive analysis
