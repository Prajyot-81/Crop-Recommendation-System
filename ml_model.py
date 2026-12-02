# EXECUTE THIS FILE ONLY ONCE, UNTIL WE GET THE pkl FILE
#1. Import Necessary Libraries
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

#2. Create DataFrame/ Read csv file
df = pd.read_csv("crop_recommendation.csv")

#3. Extract x
X = df[['N', 'P','K', 'temperature', 'humidity', 'ph', 'rainfall']]

#4. Extract. y
y = df ['label']
#4.5 Oate Pre-Processing (Encoding)
le = LabelEncoder ()
df['label'] = le.fit_transform(df ['label'])
#5. Choose ML. Model
dtc_model = DecisionTreeClassifier()
#6. Train the ML Model
dtc_model.fit(X,y)
#7. Make Predictions > dump the trained model into a pkl file
# pred_crop = pred_crop_arr(0)
# pred_crop_arr = dte_model.prediet([[18,21,35,23.2801227,94.94330457,6.368560522,111.1382096]])
# print (pred_crop)
pickle.dump(dtc_model, open("crop_predictor_model.pkl", "wb"))
print("Trained crop_predictor_model dumped!")