import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
from pathlib import Path
import inquirer
from sklearn.model_selection import KFold, train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance

path = kagglehub.dataset_download("hassankhaled21/egyptian-real-estate-listings")
print("Path to dataset files:", path)

df = pd.DataFrame(pd.read_csv(Path(path) / "egypt_real_estate_listings.csv"))

df = df.dropna(subset=["price"])
df = df.dropna(subset=["location"])
df = df.dropna(subset=["type"])
df = df.dropna(subset=["size"])
df = df.dropna(subset=["bedrooms"])
df = df.dropna(subset=["payment_method"])
df = df.dropna(subset=["bathrooms"])

df = df.drop_duplicates(subset="url")
df = df.drop_duplicates(subset=["location", "type", "price", "size", "bedrooms", "bathrooms", "description"])

df["price"] = df["price"].str.replace(",", "")
df["price"] = df["price"].astype(float)

df["maid"] = df["bedrooms"].str.contains("Maid").astype(bool)
df["bedrooms"] = df["bedrooms"].str.replace("+ Maid", "")
df["bedrooms"] = df["bedrooms"].str.replace("+", "", regex=False)
df["bedrooms"] = df["bedrooms"].str.replace("studio", "0")
df["bedrooms"] = df["bedrooms"].astype("int")

df["size_in_sqft"] = df["size"].apply(lambda x: x.split(" ")[0] if isinstance(x, str) else np.nan)
df["size_in_sqft"] = df["size_in_sqft"].str.replace(",", "")
df["size_in_sqft"] = df["size_in_sqft"].astype("float")

df["size_in_sqm"] = df["size"].apply(lambda x: x.split(" ")[3] if isinstance(x, str) else np.nan)
df["size_in_sqm"] = df["size_in_sqm"].str.replace(",", "")
df["size_in_sqm"] = df["size_in_sqm"].astype("float")

df["bathrooms"] = df["bathrooms"].str.extract(r"(\d+)")[0]
df = df.dropna(subset=["bathrooms"])
df["bathrooms"] = df["bathrooms"].astype(int)

parts = df["location"].str.split(",").apply(lambda p: [x.strip() for x in p])
df["region"] = parts.apply(lambda p: p[-1])
df["area"] = parts.apply(lambda p: p[-2] if len(p) > 1 else p[-1])
top_areas = df["area"].value_counts().head(30).index
df["area"] = df["area"].where(df["area"].isin(top_areas), "Other")

ppsm = df["price"] / df["size_in_sqm"]
q = ppsm.groupby(df["type"])
df = df[df["size_in_sqm"].between(20, 2000) & ppsm.between(q.transform("quantile", 0.01), q.transform("quantile", 0.99))]

counts = df["type"].value_counts()
df = df[df["type"].isin(counts[counts >= 30].index)]

desc = df["description"].fillna("").str.lower()

keywords = {
    "Fully_Finished": r"fully[- ]finished",
    "Sea_View":       r"sea[- ]?view",
    "Pool":           r"pool",
    "Garden":         r"garden",
    "Furnished":      r"(?<!un)furnished",
    "Ready":          r"ready to move|immediate delivery|ready for delivery",
    "Beach_Golf":     r"beachfront|first row|golf",
}

for col, pattern in keywords.items():
    df[col] = desc.str.contains(pattern, regex=True).astype(bool)

df = df.drop(["maid", "description", "size", "down_payment", "location", "url", "available_from", "size_in_sqm", "Ready", "Sea_View", "Furnished"], axis=1)

plt.figure(figsize=(20, 15))

plt.subplot(2, 2, 1)
plt.scatter(df["size_in_sqft"], df["price"], alpha=0.5)
plt.title("Price vs. Size")
plt.xlabel("Size in Square Feet")
plt.ylabel("Price")

avg_price_per_region = df.groupby("region")["price"].median()
avg_price_per_region.head()

plt.subplot(2, 2, 2)
top_regions = avg_price_per_region.nlargest(5)
plt.bar(top_regions.index, top_regions.values)
plt.title("Top 5 Regions by Median Price")
plt.xlabel("Region")
plt.ylabel("Median Price")
plt.xticks(rotation=30, ha="right")

avg_price_per_type = df.groupby("type")["price"].median()
avg_price_per_type.head()

plt.subplot(2, 2, 3)
plt.bar(avg_price_per_type.index, avg_price_per_type)
plt.title("Median Price by Property Type")
plt.xlabel("Property Type")
plt.ylabel("Median Price")
plt.xticks(rotation=45, ha="right")

plt.subplot(2, 2, 4)
plt.hist(np.log10(df["price"]), bins=50)
plt.title("Price Distribution")
plt.xlabel("Log_10 of Price")
plt.ylabel("Count")

plt.tight_layout()
plt.show()

x = df.drop(columns=["price"]).copy()
y = df["price"]

x["size_in_sqft"] = np.log(x["size_in_sqft"])

cat_cols = ["type", "payment_method", "region", "area"]
num_cols = [c for c in x.columns if c not in cat_cols]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print("Train Rows:", x_train.shape, "| Test Rows:", x_test.shape)

def build_model(model):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    pipe = Pipeline([("prep", prep), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)

models = {
    "Linear Regression": build_model(LinearRegression()),
    "Ridge": build_model(Ridge(alpha=1.0)),
    "Lasso": build_model(Lasso(alpha=0.001, max_iter=10000)),
    "SGD": build_model(SGDRegressor(random_state=42)),
    "Hist Gradient Boosting": build_model(HistGradientBoostingRegressor(random_state=42))
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)

r2_results = {}
mae_results = {}
rmse_results = {}
for name, model in models.items():
    scores = cross_val_score(model, x_train, y_train, cv=kf, scoring="r2")
    mae_scores = cross_val_score(model, x_train, y_train, cv=kf, scoring="neg_mean_absolute_error")
    rmse_scores = cross_val_score(model, x_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")

    r2_results[name] = scores.mean()
    mae_results[name] = -mae_scores.mean()
    rmse_results[name] = -rmse_scores.mean()

    print(
        f"{name:25s} "
        f"R² = {scores.mean():.4f} (+/- {scores.std():.4f}) | "
        f"MAE = {-mae_scores.mean():.4f} | "
        f"RMSE = {-rmse_scores.mean():.4f}"
    )

comparison = pd.DataFrame({"R2": r2_results, "MAE": mae_results, "RMSE": rmse_results})

ranks = pd.DataFrame({
    "R2": comparison["R2"].rank(ascending=False),
    "MAE": comparison["MAE"].rank(),
    "RMSE": comparison["RMSE"].rank(),
})
comparison["Avg rank"] = ranks.mean(axis=1)
comparison = comparison.sort_values("Avg rank")

best_name = comparison.index[0]
print(comparison.round(3))
print("\nBest model:", best_name)

plt.figure(figsize=(16, 10))
plt.subplot(3, 1, 1)
pd.Series(r2_results).sort_values().plot.barh(title="Cross-Validation R²")
plt.xlabel("R²")
plt.tight_layout()

plt.subplot(3, 1, 2)
pd.Series(mae_results).sort_values().plot.barh(title="Cross-Validation MAE")
plt.xlabel("MAE")
plt.tight_layout()

plt.subplot(3, 1, 3)
pd.Series(rmse_results).sort_values().plot.barh(title="Cross-Validation RMSE")
plt.xlabel("RMSE")
plt.tight_layout()

plt.show()

param_grids = {
    "Ridge": {"regressor__model__alpha": [0.01, 0.1, 1, 10, 100]},
    "Lasso": {"regressor__model__alpha": [0.0001, 0.001, 0.01, 0.1]},
    "Hist Gradient Boosting": {
        "regressor__model__learning_rate": [0.05, 0.1, 0.2],
        "regressor__model__max_iter": [100, 300],
        "regressor__model__min_samples_leaf": [10, 20, 40],
    },
}

if best_name in param_grids:
    search = GridSearchCV(models[best_name], param_grids[best_name], cv=kf, scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}, refit ="r2", n_jobs=-1)
    search.fit(x_train, y_train)
    best_model = search.best_estimator_
    i = search.best_index_
    print("Best settings:", search.best_params_)
    print(f"CV R2:   {search.best_score_:.3f}")
    print(f"CV MAE:  {-search.cv_results_['mean_test_mae'][i]:,.0f} EGP")
    print(f"CV RMSE: {-search.cv_results_['mean_test_rmse'][i]:,.0f} EGP")
else:
    best_model = models[best_name].fit(x_train, y_train)
    print(best_name, "has nothing to tune, trained directly.")

pred = best_model.predict(x_test)

print("Model:", best_name)
print(f"R2: {r2_score(y_test, pred):.3f}")
print(f"MAE: {mean_absolute_error(y_test, pred):,.0f} EGP")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, pred)):,.0f} EGP")
print(f"Median % error: {np.median(np.abs(pred - y_test) / y_test) * 100:.1f}%")

plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, alpha=0.3)
line = [y_test.min(), y_test.max()]
plt.plot(line, line, "r--")  
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Actual vs Predicted")
plt.show()

r = permutation_importance(best_model, x_test, y_test, n_repeats=5, random_state=42, scoring="r2")
importance = pd.Series(r.importances_mean, index=x_test.columns).sort_values()
importance.plot.barh(title="Feature importance", figsize=(10, 5))
plt.show()

def predict_property_price(
    model,
    property_type,
    area,
    region,
    bedrooms,
    bathrooms,
    size_sqm=None,
    size_sqft=None,
    payment_method="Cash",
    fully_finished=False,
    has_pool=False,
    has_garden=False,
    has_beach_golf=False,
):
    if size_sqm is not None:
        size_sqft = size_sqm * 10.7639
    elif size_sqft is None:
        raise ValueError("Please provide size_sqm or size_sqft.")
    property_data = pd.DataFrame([{
        "type": property_type,
        "bedrooms": int(bedrooms),
        "bathrooms": int(bathrooms),
        "payment_method": payment_method,
        "size_in_sqft": float(size_sqft),
        "region": region,
        "area": area,
        "Fully_Finished": bool(fully_finished),
        "Pool": bool(has_pool),
        "Garden": bool(has_garden),
        "Beach_Golf": bool(has_beach_golf),
    }])

    predicted_price = model.predict(property_data)[0]
    return float(predicted_price)

questions = [
    inquirer.List(name="type", message="What is the type of property?", choices=df["type"].unique()),
    inquirer.Text(name="bedrooms", message="Enter the number of bedrooms: "),
    inquirer.Text(name="bathrooms", message="Enter the number of bathrooms: "),
    inquirer.List(name="payment_method", message="What is the payment method?", choices=df["payment_method"].unique()),
    inquirer.Text(name="size_sqft", message="Enter size of unit in square feet: "),
    inquirer.List(name="region", message="Which region is the unit in?", choices=df["region"].unique()),
    inquirer.List(name="area", message="In what area is the unit?", choices=df["area"].unique()),
    inquirer.Confirm(name="fully_finished", message="Is the unit fully finished?"),
    inquirer.Confirm(name="has_pool", message="Does the unit have a pool?"),
    inquirer.Confirm(name="has_garden", message="Does the unit include a garden?"),
    inquirer.Confirm(name="has_beach_golf", message="Is there a beach golf playground near the unit?")
    ]

answers = inquirer.prompt(questions=questions)
type = answers["type"]
bedrooms = int(answers["bedrooms"])
bathrooms = int(answers["bathrooms"])
payment_method = answers["payment_method"]
size_sqft = float(answers["size_sqft"])
region = answers["region"]
area = answers["area"]
fully_finished = answers["fully_finished"]
has_pool = answers["has_pool"]
has_garden = answers["has_garden"]
has_beach_golf = answers["has_beach_golf"]

bedrooms = int(bedrooms)
bathrooms = int(bathrooms)
size_sqft = float(size_sqft)

size_sqm = size_sqft / 10.7639

property_data = pd.DataFrame([{
    "type": type,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "payment_method": "Installments",
    "size_in_sqft": size_sqft,
    "region": region,
    "area": area,
    "Fully_Finished": True,
    "Pool": False,
    "Garden": False,
    "Beach_Golf": False,
}])

estimated_price = best_model.predict(property_data)[0]
print(f"Estimated price: {estimated_price:,.0f} EGP")