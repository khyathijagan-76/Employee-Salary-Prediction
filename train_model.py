import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("Salary Data.csv")
df = df.dropna(subset = ["Salary"])

X = df.drop("Salary", axis = 1)
y = df["Salary"]

numerical_featurs = ['Age', 'Years of Experience']
categorical_features = ['Gender', 'Job Title', 'Education Level']

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy='median'))
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, numerical_featurs),
    ("cat", cat_transformer, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=13
    ))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=13)
model.fit(X, y)
prediction = model.predict(X_test)

r2 = r2_score(y_test, prediction)
mae = mean_absolute_error(y_test, prediction)
rmse = mean_squared_error(y_test, prediction) ** 0.5

print("=" * 40)
print("Model Performance")
print("=" * 40)
print(f"R² Score : {r2:.4f}")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")

with open("salary_model.pkl", "wb") as file:
    pickle.dump(model, file)