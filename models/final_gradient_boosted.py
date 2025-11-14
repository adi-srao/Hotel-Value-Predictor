# ----------------------------------------------------------
# 1️⃣ Import libraries
# ----------------------------------------------------------
import pandas as pd
from sklearn.metrics import root_mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

# ----------------------------------------------------------
# 2️⃣ Load preprocessed dataset
# ----------------------------------------------------------
df = pd.read_csv("../data/basic_processed_train.csv")

X = df.drop(columns=["HotelValue", "Id"])   # all features
y = df["HotelValue"]                  # target variable

# ----------------------------------------------------------
# 3️⃣ Convert categorical columns to 'category' dtype
# ----------------------------------------------------------
for col in X.select_dtypes(include='object').columns:
    X[col] = X[col].astype('category')

# ----------------------------------------------------------
# 4️⃣ Define final model with best hyperparameters
# ----------------------------------------------------------

#{'subsample': 0.6, 'n_estimators': 1000, 'min_child_weight': 2, 'max_depth': 4, 'learning_rate': 0.01, 'gamma': 0.05, 'colsample_bytree': 0.6}


final_model = XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    enable_categorical=True,
    random_state=21,
    n_jobs=-1,
    n_estimators=1900,
    learning_rate=0.16,
    max_depth=3,
    min_child_weight=2,
    gamma=0.1,
    subsample=0.8,
    colsample_bytree=0.7
)

# ----------------------------------------------------------
# 5️⃣ Train the model on all data
# ----------------------------------------------------------
final_model.fit(X, y)

# ----------------------------------------------------------
# 6️⃣ Save the trained model for future use
# ----------------------------------------------------------
joblib.dump(final_model, "./xgb/xgb10fixed.pkl")              # CHANGE MODEL NAME

print("Final model trained on all data and saved successfully.")

# ----------------------------------------------------------
# 7️⃣ Calculate RMSE and R^2
# ----------------------------------------------------------
y_pred = final_model.predict(X)
rmse = root_mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R^2: {r2:.4f}")