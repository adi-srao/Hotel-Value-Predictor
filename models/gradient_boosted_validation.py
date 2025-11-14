# ----------------------------------------------------------
# 1️⃣ Import libraries
# ----------------------------------------------------------
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.metrics import root_mean_squared_error, r2_score
from xgboost import XGBRegressor

# ----------------------------------------------------------
# 2️⃣ Load your preprocessed data
# ----------------------------------------------------------
# Example: assuming 'target' column contains the hotel value
df = pd.read_csv("../data/basic_processed_train.csv")

X = df.drop(columns=["HotelValue","Id"])   # all features
y = df["HotelValue"]                  # target variable


# convert all object columns to categorical
for col in X.select_dtypes(include='object').columns:
    X[col] = X[col].astype('category')


#Split into train/test (we’ll tune on train only)
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------------------
# 4️⃣ Define model and search space
# ----------------------------------------------------------
model = XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    enable_categorical=True,
    random_state=42,
    n_jobs=-1
)

# hyperparameter search space
param_dist = {
    "n_estimators": range(500,2001,200),
    "learning_rate": np.arange(0.01, 0.2, 0.01),
    "max_depth": [3, 4, 5],
    "subsample": [0.6, 0.7, 0.8],
    "colsample_bytree": [0.5,0.6, 0.7,1.0],
    "min_child_weight": [1,2,3,4,5],
    "gamma": [0,0.05, 0.1,0.15]
}

# ----------------------------------------------------------
# 5️⃣ Define 5-fold cross-validation and Randomized Search
# ----------------------------------------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=42)

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=500,              # number of random combinations to try
    scoring="neg_root_mean_squared_error",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

# ----------------------------------------------------------
# 6️⃣ Fit on training data (cross-validation happens here)
# ----------------------------------------------------------
random_search.fit(X_train, y_train)

# ----------------------------------------------------------
# 7️⃣ Evaluate best model on test set
# ----------------------------------------------------------
best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nBest hyperparameters found:")
print(random_search.best_params_)
print(f"\nTest RMSE: {rmse:.4f}")
print(f"Test R²: {r2:.4f}")
