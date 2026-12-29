from sklearn.datasets import fetch_california_housing
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error ,r2_score
import joblib


data=fetch_california_housing()

df=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target
print("shape",df.shape)
print("head",df.head())
print("des",df.describe())
print("columns",df.columns)
x_train,x_test,y_train,y_test=train_test_split(df,y,test_size=0.2,random_state=42)

model=RandomForestRegressor(n_estimators=100,random_state=42)

model.fit(x_train,y_train)
y_pediction =model.predict(x_test)

print("#now we are calcutaing the accracy of the model ")
print("r2 score ",r2_score(y_pediction,y_test))
print("mean absolute error ",mean_absolute_error(y_pediction,y_test))
print()

#now are going to save this model in to our hard drive pr computer using joblib dumbing 
joblib.dump(model,"pred_model.joblib")
joblib.dump(list(df.columns),"data_columns.joblib")


