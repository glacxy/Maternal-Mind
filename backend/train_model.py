import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Sample dataset
data = pd.DataFrame({
    'age':[25,30,28,32,27],
    'bp':[120,130,110,140,115],
    'sugar':[90,110,95,120,85],
    'weight':[55,60,58,65,57],
    'hemoglobin':[12,10,11.5,9.8,12.2],
    'risk':[0,1,0,1,0]
})

X = data[['age','bp','sugar','weight','hemoglobin']]
y = data['risk']

model = RandomForestClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, 'risk_model.pkl')
print("Model saved as 'risk_model.pkl'")
