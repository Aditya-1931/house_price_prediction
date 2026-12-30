import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="wide")
st.title("🏠 California House Price Prediction")
st.write("Multiple Linear Regression model trained on the California Housing dataset.")
st.caption("This is an educational estimate, not a real-estate valuation.")

@st.cache_data
def load_data():
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame.copy()
    # sklearn dataset target is measured in units of $100,000
    df["MedHouseVal"] = df["MedHouseVal"] * 100000
    return df

try:
    df = load_data()
except Exception as e:
    st.error("Could not download the California Housing dataset. Check your internet connection and try again.")
    st.exception(e)
    st.stop()

features = ["Longitude", "Latitude", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "MedInc"]
target = "MedHouseVal"

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Input features", len(features))
c3.metric("Target", "Median house value ($)")
with st.expander("View sample data and summary"):
    st.dataframe(df.head(10), use_container_width=True)
    st.write(df[features + [target]].describe())

test_size = st.sidebar.slider("Test data percentage", 10, 40, 20, 5)
random_state = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)

X = df[features].replace([np.inf, -np.inf], np.nan)
y = df[target]
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=test_size/100, random_state=int(random_state)
)
imputer = SimpleImputer(strategy="median")
X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=features)
X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=features)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred)
n, p = len(y_test), len(features)
adjusted_r2 = 1 - ((1-r2)*(n-1)/(n-p-1))

st.subheader("Model performance")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("MAE", f"${mae:,.0f}")
m2.metric("MSE", f"{mse:,.0f}")
m3.metric("RMSE", f"${rmse:,.0f}")
m4.metric("R² score", f"{r2:.3f}")
m5.metric("Adjusted R²", f"{adjusted_r2:.3f}")

st.subheader("Regression equation")
equation = f"House value = {model.intercept_:,.2f}"
for name, coef in zip(features, model.coef_):
    equation += f" + ({coef:,.2f} × {name})"
st.code(equation)
st.dataframe(pd.DataFrame({"Feature": features, "Coefficient": model.coef_}), use_container_width=True)

st.subheader("Charts")
tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Residual plot", "Feature correlation"])
with tab1:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, pred, alpha=.25)
    low, high = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    ax.plot([low, high], [low, high], "r--", label="Ideal prediction")
    ax.set_xlabel("Actual house value ($)")
    ax.set_ylabel("Predicted house value ($)")
    ax.legend()
    st.pyplot(fig)
with tab2:
    residuals = y_test.to_numpy() - pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(pred, residuals, alpha=.25)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted house value ($)")
    ax.set_ylabel("Residual ($)")
    st.pyplot(fig)
with tab3:
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df[features + [target]].corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    st.pyplot(fig)

st.subheader("Predict a house value")
st.write("Enter house characteristics below. Location and values should be realistic for California.")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-119.5, step=0.1)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=35.6, step=0.1)
        house_age = st.number_input("Median house age (years)", min_value=1.0, max_value=100.0, value=25.0)
        avg_rooms = st.number_input("Average rooms", min_value=1.0, max_value=20.0, value=5.0)
    with col2:
        avg_bedrooms = st.number_input("Average bedrooms", min_value=0.1, max_value=10.0, value=1.0)
        population = st.number_input("Area population", min_value=1.0, max_value=50000.0, value=1000.0)
        avg_occupancy = st.number_input("Average occupancy", min_value=0.1, max_value=20.0, value=3.0)
        median_income = st.number_input("Median income (dataset units)", min_value=0.1, max_value=20.0, value=4.0)
    submitted = st.form_submit_button("Predict house value")
if submitted:
    new_house = pd.DataFrame([[longitude, latitude, house_age, avg_rooms, avg_bedrooms,
                               population, avg_occupancy, median_income]], columns=features)
    prediction = model.predict(new_house)[0]
    st.success(f"Estimated median house value: ${prediction:,.0f}")
    st.caption("Model estimates can be inaccurate, especially for inputs outside the training data range.")

st.subheader("Download test predictions")
download_df = pd.DataFrame({"Actual value ($)": y_test.to_numpy(), "Predicted value ($)": pred})
st.download_button("Download predictions as CSV", download_df.to_csv(index=False), "house_predictions.csv", "text/csv")
