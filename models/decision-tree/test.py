import pandas as pd
import joblib

# Load the trained model
modelName = "dt1"
model = joblib.load("./trained_models/"+modelName+".pkl")

# Load the preprocessed dataset
test_data = pd.read_csv("../../data/test_OneHot.csv")
features = test_data.drop(columns=["Id"])

ids = pd.read_csv("../../data/test.csv")
ids = ids["Id"]

for col in features.select_dtypes(include='object').columns:
    features[col] = features[col].astype('category')

# Make predictions
y_pred = model.predict(features)

#output to a csv file 

output_df = pd.DataFrame({"Id": ids, "HotelValue": y_pred})
output_df.to_csv("./outputs/"+modelName+"_prediction.csv", index=False)