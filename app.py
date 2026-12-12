!pip install -q fairlearn scikit-learn

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from fairlearn.metrics import equalized_odds_difference

df = pd.read_csv("car_data_csv.csv")
df["paid_over_msrp"] = (df["final_sale_price"] > df["vehicle_msrp"]).astype(int)

# 1. See the exact dollar price gap across BOTH Race + Gender combined
df["intersectional_group"] = df["customer_race"] + " + " + df["customer_gender"]
df["markup_dollars"] = df["final_sale_price"] - df["vehicle_msrp"]

print("=== 1. Real-World Dollar Markup by Race + Gender ===")
price_gap = df.groupby("intersectional_group")["markup_dollars"].agg(["count", "mean"]).round(2)
print(price_gap)
print(f"\nMax dollar gap between groups: ${price_gap['mean'].max() - price_gap['mean'].min():.2f} per car\n")

# 2. Test what it takes to force Equalized Odds across ALL Race + Gender groups simultaneously
feature_cols = [
    "annual_income", "credit_score", "drivers_license_zip", "previous_cars_owned",
    "shopping_duration_days", "touchpoints_count", "vehicle_category", "vehicle_msrp"
]
X = pd.get_dummies(df[feature_cols], columns=["vehicle_category"], drop_first=True)
y = df["paid_over_msrp"]
sens_all = df["intersectional_group"]

X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sens_all, test_size=0.25, random_state=42, stratify=y
)

print("=== 2. Fairness Frontier (All Race + Gender Groups Combined) ===")
for strictness in [0.20, 0.05, 0.01]:
    mitigator = ExponentiatedGradient(
        estimator=RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        constraints=EqualizedOdds(difference_bound=strictness),
    )
    mitigator.fit(X_train, y_train, sensitive_features=s_train)
    preds = mitigator.predict(X_test)
    acc = accuracy_score(y_test, preds)
    eo_gap = equalized_odds_difference(y_test, preds, sensitive_features=s_test)
    print(f"Target Gap <= {strictness:.2f}  -->  Actual Error Gap: {eo_gap:.3f} | Model Accuracy: {acc:.1%}")
