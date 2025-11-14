
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


train_df = pd.read_csv("../data/basic_processed_train.csv")


if 'Id' in train_df.columns:
    train_df = train_df.drop('Id', axis=1)

# One-hot encode categorical features
train_processed = pd.get_dummies(train_df, drop_first=True)

# Define features (X) and target (y)
X = train_processed.drop('HotelValue', axis=1)
y = train_processed['HotelValue']

# --- Split the data ---
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Define the Random Forest and Grid Search parameters ---
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    verbose=2,
    scoring='neg_mean_squared_error'
)

# --- Perform Grid Search ---

grid_search.fit(X_train, y_train)


print(grid_search.best_params_)

# Use the best model
best_rf = grid_search.best_estimator_

# --- Evaluate the model ---
y_pred_train = best_rf.predict(X_train)
y_pred_valid = best_rf.predict(X_valid)

rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
r2_train = r2_score(y_train, y_pred_train)

rmse_valid = np.sqrt(mean_squared_error(y_valid, y_pred_valid))
r2_valid = r2_score(y_valid, y_pred_valid)

print(f"\nTraining RMSE: {rmse_train:.2f}, R²: {r2_train:.4f}")
print(f"Validation RMSE: {rmse_valid:.2f}, R²: {r2_valid:.4f}")

# --- Load and Predict on Test Data ---
test_df = pd.read_csv("../data/basic_processed_test.csv")

# Match columns with training data
test_processed = pd.get_dummies(test_df, drop_first=True)
test_processed = test_processed.reindex(columns=X.columns, fill_value=0)

y_test_pred = best_rf.predict(test_processed)

# Save predictions
output = pd.DataFrame({
    'Id': test_df['Id'] if 'Id' in test_df.columns else range(len(test_df)),
    'HotelValue': y_test_pred
})
output.to_csv('rf_test_predictions.csv', index=False)



