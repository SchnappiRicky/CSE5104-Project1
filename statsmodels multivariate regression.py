import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from pathlib import Path

# --------------------
# 1) Load data
# --------------------
df = pd.read_csv("Concrete_Data.csv")

# Identify response and predictors
y_col = "Compressive Strength" if "Compressive Strength" in df.columns else [c for c in df.columns if "compressive" in c.lower()][0]
X_cols = [c for c in df.columns if c != y_col]

# --------------------
# 2) Train/test split
#    Test: rows 501..630 inclusive (130 rows)
#    Train: the remaining 900 rows (0..500 and 631..1030)
# --------------------
test_df = df.iloc[501:631].copy()
train_df = pd.concat([df.iloc[:501], df.iloc[631:]]).copy()

X_train = train_df[X_cols].astype(float)
y_train = train_df[y_col].astype(float)
X_test  = test_df[X_cols].astype(float)
y_test  = test_df[y_col].astype(float)

# Add intercept for OLS
X_train_const = sm.add_constant(X_train, has_constant='add')
X_test_const  = sm.add_constant(X_test, has_constant='add')

# --------------------
# 3) Fit OLS
# --------------------
ols_model = sm.OLS(y_train, X_train_const)
ols_results = ols_model.fit()

# --------------------
# 4) Summaries & diagnostics
# --------------------
# Coefficient table
coef_table = ols_results.summary2().tables[1].reset_index()

# calculate p-values from t-stats
coef_table['p-value'] = 2 * (1 - stats.t.cdf(np.abs(coef_table['t']), df=ols_results.df_resid))
coef_table['p-value'] = coef_table['p-value'].round(6)

# Train metrics
train_pred = ols_results.predict(X_train_const)
train_mse = np.mean((y_train - train_pred)**2)
train_r2  = ols_results.rsquared

# Test metrics
test_pred = ols_results.predict(X_test_const)
test_mse = np.mean((y_test - test_pred)**2)
# Manual R^2 on test set
ss_res = np.sum((y_test - test_pred)**2)
ss_tot = np.sum((y_test - np.mean(y_test))**2)
test_r2 = 1 - ss_res/ss_tot

# Display to user
print("OLS Coefficients, t-stats, p-values, 95% CI")
print(coef_table)
print("-"*40)

# Save full text summary
summary_text = ols_results.summary2().as_text()
summary_path = Path("ols_summary.txt")
with open(summary_path, "w") as f:
    f.write(summary_text)

# Also save metrics in a small dataframe
metrics_df = pd.DataFrame({
    "Train_MSE": [train_mse],
    "Train_R2": [train_r2],
    "Test_MSE": [test_mse],
    "Test_R2": [test_r2]
})
print("OLS Train/Test Metrics")
print(metrics_df)
print("-"*40)

# Save coefficient table and metrics
# coef_path = Path("ols_coefficients.csv")
# metrics_path = Path("ols_metrics.csv")
# coef_table.to_csv(coef_path, index=False)
# metrics_df.to_csv(metrics_path, index=False)

# ------------------------------
# 5) log transform all the features, then refit OLS
# ------------------------------
# Apply log1p to handle zeros
X_train_log = np.log1p(X_train)
X_test_log  = np.log1p(X_test)
X_train_log_const = sm.add_constant(X_train_log, has_constant='add')
X_test_log_const  = sm.add_constant(X_test_log, has_constant='add') 

# Fit OLS on log-transformed data
ols_log_model = sm.OLS(y_train, X_train_log_const)
ols_log_results = ols_log_model.fit()

# Display new p-values for each input feature
print("OLS Log-Transformed Data Coefficients, t-stats, p-values, 95% CI")

coef_table_log = ols_log_results.summary2().tables[1].reset_index()
coef_table_log['p-value'] = 2 * (1 - stats.t.cdf(np.abs(coef_table_log['t']), df=ols_log_results.df_resid))

print(coef_table_log)
print("-"*40)

# Train metrics
train_log_pred = ols_log_results.predict(X_train_log_const)
train_log_mse = np.mean((y_train - train_log_pred)**2)
train_log_r2  = ols_log_results.rsquared
# Test metrics
test_log_pred = ols_log_results.predict(X_test_log_const)
test_log_mse = np.mean((y_test - test_log_pred)**2) 
# Manual R^2 on test set
ss_res_log = np.sum((y_test - test_log_pred)**2)
ss_tot_log = np.sum((y_test - np.mean(y_test))**2)
test_log_r2 = 1 - ss_res_log/ss_tot_log

print("OLS Log-Transformed Train/Test Metrics")
metrics_log_df = pd.DataFrame({
    "Train_MSE": [train_log_mse],
    "Train_R2": [train_log_r2],
    "Test_MSE": [test_log_mse],
    "Test_R2": [test_log_r2]
})
print(metrics_log_df)
print("-"*40)

# Save full text summary for log-transformed model
summary_log_text = ols_log_results.summary2().as_text()
summary_log_path = Path("ols_log_summary.txt")
with open(summary_log_path, "w") as f:
    f.write(summary_log_text)