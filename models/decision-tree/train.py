from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import pandas as pd
import joblib


train=pd.read_csv("../../data/train_OneHot.csv")
X = train.drop(columns=["HotelValue", "Id"])   # all features
y = train["HotelValue"]                  # target variable


# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Base model
dt = DecisionTreeRegressor(random_state=42)

# Parameter grid
param_grid = {
    'max_depth': [3, 4, 5, 7, 9, 10, 11, 12, 13, 14,15, None],
    'min_samples_split': [2, 3, 4, 5, 7, 10, 20],
    'min_samples_leaf': [1, 2, 3, 5, 10],
    'max_features': ['sqrt', 'log2', None],
    'criterion': ['squared_error', 'friedman_mse', 'absolute_error'],
}

# Grid Search with 5-fold CV
grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring='r2',  # or 'neg_mean_squared_error', 'neg_mean_absolute_error'
    n_jobs=-1,
    verbose=2
)

# Fit
grid_search.fit(X_train, y_train)

# Best model
best_dt = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)
print("Best CV Score:", grid_search.best_score_)

# Evaluate on test set
y_pred = best_dt.predict(X_test)
print("\nTest R2:", r2_score(y_test, y_pred))
print("Test MAE:", mean_absolute_error(y_test, y_pred))
print("Test RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Save model
joblib.dump(best_dt, "./trained_models/dt2.pkl")
