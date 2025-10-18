import numpy as np
import pandas as pd

def gradient_descent_step_batch(X, Y, weight, bias, alpha):
    """
    Perform one gradient descent step for univariate linear regression with multiple samples.
    """
    n = len(X)
    
    # Predictions and errors
    errors = [(weight * x + bias) - y for x, y in zip(X, Y)]
    
    # Gradients
    grad_weight = (2/n) * sum(e * x for e, x in zip(errors, X))
    grad_bias = (2/n) * sum(errors)
    
    # Update
    weight_new = weight - alpha * grad_weight
    bias_new = bias - alpha * grad_bias
    
    return weight_new, bias_new

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return 1 - ss_res/ss_tot

# ------------------------------
# 1. Load and split data
# ------------------------------
data = pd.read_csv('Concrete_Data.csv')
test = data.iloc[501:631]
train = data.drop(data.index[501:631])

# Response variable (raw)
y_train = train['Concrete compressive strength(MPa, megapascals) '].values
y_test = test['Concrete compressive strength(MPa, megapascals) '].values

predictor_cols = [c for c in data.columns if c != 'Concrete compressive strength(MPa, megapascals) ']
def pick_col_by_substring(subs):
    for c in predictor_cols:
        if subs.lower() in c.lower():
            return c
    return None

# Pick Predictor (e.g. Cement)
# try all 8 predictors: "Cement", "Age", "Water", "Blast Furnace Slag", "Fly Ash", "Superplasticizer", "Coarse Aggregate", "Fine Aggregate"
predictor = pick_col_by_substring("Cement") 
x_train = train[predictor].values
x_test = test[predictor].values

# ------------------------------
# 2. Standardization
# ------------------------------
mean_x = np.mean(x_train)
std_x = np.std(x_train)
x_train_std = (x_train - mean_x) / std_x
x_test_std = (x_test - mean_x) / std_x 

# ------------------------------
# 3. Train the model
# ------------------------------
weight = 1  # initial slope (m)
bias = 1    # initial intercept (b)
alpha = 0.005     # try 0.0005, 0.001, 0.005, etc.
for _epoch in range(5000):
    weight, bias = gradient_descent_step_batch(x_train_std, y_train, weight, bias, alpha)
    if _epoch % 500 == 0:
        y_train_pred = weight * x_train_std + bias
        train_mse = mse(y_train, y_train_pred)
        print(f"Epoch {_epoch}: m = {weight:.4f}, b = {bias:.4f}, MSE = {train_mse:.4f}")

# ------------------------------
# 5. Predictions and metrics
# ------------------------------
y_train_pred = weight * x_train_std + bias
y_test_pred = weight * x_test_std + bias

mse_train = mse(y_train, y_train_pred)
mse_test = mse(y_test, y_test_pred)
r2_train = r_squared(y_train, y_train_pred)
r2_test = r_squared(y_test, y_test_pred)

# ------------------------------
# 6. Display results
# ------------------------------
print(f"{predictor} as predictor:")
print(f"m (slope): {weight:.6f}")
print(f"b (intercept): {bias:.6f}") 
print(f"MSE on training data: {mse_train:.4f}")
print(f"Variance Explained (R²) on training data: {r2_train:.4f}")
print(f"MSE on testing data: {mse_test:.4f}")
print(f"Variance Explained (R²) on testing data: {r2_test:.4f}")    
print("----- Now training with raw data -----")

# ------------------------------
# 7. Train with raw data for comparison
# ------------------------------
weight = 0.05  # initial slope (m)
bias = 0.1     # initial intercept (b)
alpha = 1e-6     # try different rates like 1e-7, 5e-7, 1e-5, etc.
for _epoch in range(10000):
    weight, bias = gradient_descent_step_batch(x_train, y_train, weight, bias, alpha)
    if _epoch % 1000 == 0:
        y_train_pred = weight * x_train + bias
        train_mse = mse(y_train, y_train_pred)
        print(f"Epoch {_epoch}: m = {weight:.6f}, b = {bias:.6f}, MSE = {train_mse:.4f}")

# Predictions and metrics
y_train_pred = weight * x_train + bias
y_test_pred = weight * x_test + bias
mse_train = mse(y_train, y_train_pred)
mse_test = mse(y_test, y_test_pred)
r2_train = r_squared(y_train, y_train_pred)
r2_test = r_squared(y_test, y_test_pred)

# ------------------------------
# 8. Display results for raw data
# ------------------------------
print(f"Training with raw {predictor} data:")
print(f"m (slope): {weight:.6f}")
print(f"b (intercept): {bias:.6f}") 
print(f"MSE on training data: {mse_train:.4f}")
print(f"Variance Explained (R²) on training data: {r2_train:.4f}")
print(f"MSE on testing data: {mse_test:.4f}")
print(f"Variance Explained (R²) on testing data: {r2_test:.4f}")