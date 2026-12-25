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
df["price"]=data.target
print("shape",df.shape)
print("head",df.head())
print("des",df.describe())
