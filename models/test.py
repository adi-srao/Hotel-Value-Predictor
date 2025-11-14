import pandas as pd
import joblib

# Load the trained model
modelName = "xgb10fixed"
model = joblib.load("./xgb/"+modelName+".pkl")

# Load the preprocessed dataset
test_data = pd.read_csv("../data/basic_processed_test.csv")
features = test_data.drop(columns=["Id"])

for col in features.select_dtypes(include='object').columns:
    features[col] = features[col].astype('category')


# Make predictions
y_pred = model.predict(features)

#output to a csv file 

output_df = pd.DataFrame({"ID": test_data["Id"], "HotelValue": y_pred})
output_df.to_csv("../test-outputs/xgb/"+modelName+"_prediction.csv", index=False)