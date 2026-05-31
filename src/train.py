import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# 1. Load dataset
df = pd.read_csv("data/house_data.csv")

# 2. Split features and target
X = df.drop("price", axis=1)
y = df["price"]

# 3. Column types
numeric_features = ["area", "bedrooms", "bathrooms", "age"]
categorical_features = ["location", "property_type"]

# 4. Preprocessing
numeric_transformer = Pipeline([
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 5. Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# 6. Full pipeline
clf = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train model
clf.fit(X_train, y_train)

# 9. Predict
y_pred = clf.predict(X_test)

# 10. Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 11. Save model
pickle.dump(clf, open("models/model.pkl", "wb"))

print("Model saved successfully!")