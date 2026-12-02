import joblib, numpy as np, pandas as pd, streamlit as st

@st.cache_resource
def load():
    model = joblib.load("best_house_price_model.pkl")
    scaler = joblib.load("scaler.pkl")
    cols = joblib.load("feature_columns.pkl")
    base = pd.Series(scaler.mean_, index=cols)
    dummies = [c for c in cols if "_" in c]
    base[dummies] = (base[dummies] > 0.5).astype(float)   # most common category
    nbs = sorted([c.split("_", 1)[1] for c in cols if c.startswith("Neighborhood_")] + ["Blmngtn"])
    return model, scaler, cols, base, nbs

model, scaler, cols, base, nbs = load()
QUAL = {"Poor": 1, "Fair": 2, "Average": 3, "Good": 4, "Excellent": 5}

st.title("🏠 House Price Predictor (Ames, Iowa)")
st.caption("Lasso model, R² = 0.915, average error about $14,000.")

c1, c2 = st.columns(2)
nb = c1.selectbox("Neighborhood", nbs)
overall = c1.slider("Overall quality (1-10)", 1, 10, 6)
gr = c1.number_input("Above-ground living area (sq ft)", 300, 6000, 1500)
bsmt = c1.number_input("Basement area (sq ft)", 0, 4000, 800)
lot = c1.number_input("Lot area (sq ft)", 1000, 100000, 9000)
bath = c2.number_input("Total bathrooms (half = 0.5)", 0.0, 8.0, 2.0, 0.5)
garage = c2.selectbox("Garage capacity (cars)", [0, 1, 2, 3, 4], index=2)
age = c2.number_input("House age (years)", 0, 150, 20)
kitchen = c2.selectbox("Kitchen quality", list(QUAL), index=2)
exterior = c2.selectbox("Exterior quality", list(QUAL), index=2)

if st.button("Predict price"):
    row = base.copy()
    row["OverallQual"] = overall
    row["GrLivArea"] = np.log1p(gr)          # the model was trained on log values
    row["TotalSF"] = np.log1p(gr + bsmt)
    row["TotalBsmtSF"] = np.log1p(bsmt)
    row["LotArea"] = np.log1p(lot)
    row["TotalBath"] = bath
    row["GarageCars"] = garage
    row["HouseAge"] = age
    row["KitchenQual"] = QUAL[kitchen]
    row["ExterQual"] = QUAL[exterior]
    row["HasBasement"] = 1 if bsmt > 0 else 0
    row["HasGarage"] = 1 if garage > 0 else 0
    for c in cols:
        if c.startswith("Neighborhood_"):
            row[c] = 0
    if f"Neighborhood_{nb}" in cols:         # Blmngtn is the baseline (all zeros)
        row[f"Neighborhood_{nb}"] = 1
    X_in = scaler.transform(row[cols].to_frame().T)
    price = float(np.expm1(model.predict(X_in))[0])
    st.success(f"Estimated price: \\${price:,.0f}")
    st.info(f"Likely range: \\${price-14000:,.0f} to \\${price+14000:,.0f}")