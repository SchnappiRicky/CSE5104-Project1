import numpy as np
import pandas as pd

def gradient_descent_multivariate(X, Y, weights, bias, alpha):
    """
    Perform one gradient descent step for multivariate linear regression
    """
    n = len(X)
    num_features = len(weights)
    
    # Predictions and errors
    predictions = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in X]
    errors = [pred - y for pred, y in zip(predictions, Y)]
    
    # Gradients
    grad_weights = [ (2/n) * sum(e * x[j] for e, x in zip(errors, X)) for j in range(num_features) ]
    grad_bias = (2/n) * sum(errors)
    
    # Update
    weights_new = [w - alpha * gw for w, gw in zip(weights, grad_weights)]
    bias_new = bias - alpha * grad_bias
    
    return weights_new, bias_new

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

# Predictor (All features)
x_train = train.drop(columns=['Concrete compressive strength(MPa, megapascals) ']).values
x_test = test.drop(columns=['Concrete compressive strength(MPa, megapascals) ']).values

# ------------------------------
# 2. Standardization for each feature
# ------------------------------
mean = np.mean(x_train, axis=0)
std = np.std(x_train, axis=0)
x_train_std = (x_train - mean) / std
x_test_std = (x_test - mean) / std  # use training stats!

# ------------------------------
# 3. Gradient Descent
# ------------------------------
num_features = x_train_std.shape[1]
weights = [1] * num_features
bias = 1
alpha = 0.05
for _epoch in range(5000):
    weights, bias = gradient_descent_multivariate(x_train_std, y_train, weights, bias, alpha)
    if _epoch % 500 == 0:
        y_train_pred = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in x_train_std]
        loss = mse(y_train, y_train_pred)
        print(f"Epoch {_epoch}, Loss: {loss}")
        
weights_rounded = np.array([round(w, 4) for w in weights])
bias_rounded = round(bias, 4)
print(f'Final weights: {weights_rounded},\nbias: {bias_rounded}')

# ------------------------------
# 4. Predictions and Evaluation 
# ------------------------------
y_train_pred = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in x_train_std]
y_test_pred = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in x_test_std]
mse_train = mse(y_train, y_train_pred)
mse_test = mse(y_test, y_test_pred)
r2_train = r_squared(y_train, y_train_pred)
r2_test = r_squared(y_test, y_test_pred)

print(f"Train MSE: {mse_train}, R^2: {r2_train}")
print(f"Test MSE: {mse_test}, R^2: {r2_test}")
print("----- Now training with raw data -----")

# ------------------------------
# 5. train with raw data for comparison
# ------------------------------    
weights = [0.05] * num_features
bias = 1
alpha = 2.5e-7
for _epoch in range(20000):
    weights, bias = gradient_descent_multivariate(x_train, y_train, weights, bias, alpha)
    if _epoch % 1000 == 0:
        y_train_pred = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in x_train]
        loss = mse(y_train, y_train_pred)
        print(f"Epoch {_epoch}, Loss: {loss}")
        
# Convert weights to regular floats for display
weights_rounded = np.array([round(w, 6) for w in weights])
bias_rounded = round(bias, 6)
print(f'Final weights: {weights_rounded}, \nbias: {bias_rounded}')

# Predictions and Evaluation
y_train_pred = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in x_train]
y_test_pred = [sum(w * x_i for w, x_i in zip(weights, x)) + bias for x in x_test]
mse_train = mse(y_train, y_train_pred)
mse_test = mse(y_test, y_test_pred)
r2_train = r_squared(y_train, y_train_pred)
r2_test = r_squared(y_test, y_test_pred)
print(f"Train MSE: {mse_train}, R^2: {r2_train}")
print(f"Test MSE: {mse_test}, R^2: {r2_test}")