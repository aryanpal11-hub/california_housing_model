import pandas as pd
import joblib
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel ,Field

#now i will load model and features in this fast api script or server 
app=FastAPI()

model=joblib.load("/Users/aryanpal/Desktop/python/House_prediction_api/pred_model.joblib")
features=joblib.load("/Users/aryanpal/Desktop/python/House_prediction_api/data_columns.joblib")
print(features)
class house_features(BaseModel):
    MedInc:float=Field(gt=0,description="median income of the person")
    HouseAge:float=Field(gt=0,description="avg agr of house i the block")
    AveRooms:float=Field(gt=0,description="avg no of rooms ")
    AveBedrms:float=Field(gt=0,description="avg no of bedrooms ")
    Population:float=Field(gt=0,description="avg population of area")
    AveOccup:float=Field(gt=0,description="avg occuoancay")
    Latitude:float=Field(gt=32,le=42,description="loaction")
    Longitude:float=Field(gt=-125,le=-114,description="location")

#first route of thisfastapi server
@app.get("/")
def home():
    return{
        "message":"welocome to california house prediction api",
        "status":"running",
        "enpoint":"enter post request to predict the house price"
    }   

#route for health check of the model means anyone can about model 
@app.get("/health")
def health():
    return{
        "status":"running",
        "model":"randomforestRegressor",
        "features":features,
        "avg_error":"$39000"
    }    

#now actual post request prediction route
@app.post("/prediction")
def predictions(house:house_features):
    #we need to create the exact input data dataframe as input reqired in the model
    try:
        input_data=pd.DataFrame([{
        "MedInc":house.MedInc ,#house.MedInc y jo user dalega vo hai
        "HouseAge":house.HouseAge,
        "AveRooms":house.AveRooms,
        "AveBedrms":house.AveBedrms,
        "Population":house.Population,
        "AveOccup":house.AveOccup,
        "Latitude":house.Latitude,
        "Longitude":house.Longitude
        }])
        #now input data banne k reason y hai ki ek tarike se y puri 1 row chali input data name ki model m and vo uski value predict lar dega
        pred=model.predict(input_data)[0]
        price_usd=pred*100000
        return {
            "predicted price":f"${price_usd:,.0f}"
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"predction failed:{str(e)}"
        )