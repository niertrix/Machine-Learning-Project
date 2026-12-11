import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error

import pandas as pd
from pathlib import Path
import kagglehub

path = kagglehub.dataset_download("hassankhaled21/egyptian-real-estate-listings")
print("Path to dataset files:", path)

df = pd.DataFrame(pd.read_csv(Path(path) / "egypt_real_estate_listings.csv"))

# ===== تجهيز الداتا (مستقل عن باقي الخلايا) =====
b = df.dropna(subset=["price", "size", "type", "location"]).copy()
b["price"] = b["price"].str.replace(",", "").astype(float)
b["sqm"] = b["size"].str.extract(r"/\s*([\d,]+)\s*sqm")[0].str.replace(",", "").astype(float)
b["beds"] = pd.to_numeric(b["bedrooms"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
b["maid"] = b["bedrooms"].astype(str).str.contains("Maid").astype(int)
b["baths"] = pd.to_numeric(b["bathrooms"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")

parts = b["location"].str.split(",")
b["compound"] = parts.str[0].str.strip()
b["area"] = parts.str[-2].str.strip()
b["city"] = parts.str[-1].str.strip()

b["avail_days"] = (pd.to_datetime(b["available_from"], errors="coerce", format="%d %b %Y")
                   - pd.Timestamp("2025-01-01")).dt.days
b["has_dp"] = b["down_payment"].notna().astype(int)

b = b.dropna(subset=["sqm"])
for c in ["price", "sqm"]:
    lo, hi = b[c].quantile([0.01, 0.99])
    b = b[b[c].between(lo, hi)]

cat = ["type", "city", "area", "compound", "payment_method"]
num = ["sqm", "beds", "baths", "maid", "avail_days", "has_dp"]
Xb = b[cat + num].copy()
for c in cat:
    vc = Xb[c].value_counts()
    Xb[c] = Xb[c].where(Xb[c].map(vc) >= 25, "other").astype("category")
yb = b["price"]

Xb_train, Xb_test, yb_train, yb_test = train_test_split(Xb, yb, test_size=0.2, random_state=42)

# ===== الموديل =====
best = HistGradientBoostingRegressor(
    categorical_features="from_dtype",
    learning_rate=0.05, max_iter=600,
    early_stopping=True, random_state=0,
)
best.fit(Xb_train, yb_train)

pred = best.predict(Xb_test)
r2 = r2_score(yb_test, pred)
mse = mean_squared_error(yb_test, pred)
print(f"R2 = {r2:.3f} | MSE = {mse:,.0f} | RMSE = {mse**0.5:,.0f}")

# ===== أهمية الأعمدة =====
imp = permutation_importance(best, Xb_test, yb_test, n_repeats=5, random_state=0, n_jobs=-1)
imp_s = pd.Series(imp.importances_mean, index=Xb_test.columns).sort_values()

# ===== الجرافات =====
fig, ax = plt.subplots(1, 2, figsize=(14, 6))

ax[0].scatter(yb_test / 1e6, pred / 1e6, s=4, alpha=0.3)
mx = max(yb_test.max(), pred.max()) / 1e6
ax[0].plot([0, mx], [0, mx], "r--", label="perfect prediction")
ax[0].set_xlabel("actual price (million EGP)")
ax[0].set_ylabel("predicted price (million EGP)")
ax[0].set_title(f"Actual vs Predicted (R² = {r2:.2f})")
ax[0].legend()

imp_s.plot.barh(ax=ax[1])
ax[1].set_title("Feature importance")
ax[1].set_xlabel("drop in R² when shuffled")

plt.tight_layout()
plt.show()