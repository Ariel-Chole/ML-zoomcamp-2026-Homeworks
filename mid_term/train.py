#importing required packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from IPython import display

#Import the dataset 
df = pd.read_csv("C:\\Users\\User\\Documents\\GitHub\\ML-zoomcamp-2026-Homeworks\\mid_term\\Life Expectancy Data.csv")

#re-formatting the column names into a consistent format
df.columns = df.columns.str.strip().str.lower().str.replace(" ","_")

#As my target life_expectancy has missing values, I will drop them. 
df.dropna(subset=["life_expectancy"],inplace=True)
"""
# Splitting the dataset
**Train:** Train the diff model (60%)

**Val:** Finding the best parameters (20%)

**Test:** Keeping this data for the final best model validation 
                        (Models haven't seen this part of data before.) (20%)
"""

full_train,test = train_test_split(df,test_size=0.2,random_state=42)
train,val = train_test_split(full_train,test_size=0.2,random_state=42)

#my target feature
target = "life_expectancy"

#preparing dataset for model training
X_full_train = full_train.drop(columns=[target]).reset_index(drop=True)
y_full_train = full_train[[target]].values.ravel()

X_test = test.drop(columns=[target]).reset_index(drop=True)
y_test = test[[target]].values.ravel()

#filling "0" in missing values
X_full_train = X_full_train.fillna(0)
X_test = X_test.fillna(0)

#Building DictVectorizer Transformer
dv_final = DictVectorizer(sparse=False)
full_train_dicts = X_full_train.to_dict(orient="records")
X_test_dicts = X_test.to_dict(orient="records")

full_train_encod = dv_final.fit_transform(full_train_dicts)
test_encod = dv_final.transform(X_test_dicts)

#randomforestregressor model with selected parameter values
random_forest = RandomForestRegressor(
                random_state=0,
                max_depth=26,
                n_estimators=100,
                min_samples_leaf=1,
                verbose = 0,
                n_jobs=-1)

random_forest.fit(full_train_encod,y_full_train)
random_forest_predictions = random_forest.predict(test_encod)
random_forest_rmse = root_mean_squared_error(y_test,random_forest_predictions)

print("RMSE of RandomForestRegressor Model on test dataset: %.4f" % random_forest_rmse)