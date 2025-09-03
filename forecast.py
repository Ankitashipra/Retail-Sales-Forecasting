import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("Walmart.csv", parse_dates=["Date"])
df.rename(columns={
    "Weekly_Sa": "Weekly_Sales",
    "Holiday_Fl": "IsHoliday",
    "Fuel_Price": "FuelPrice"
}, inplace=True)

# Focus on Store 1
store1 = df[df["Store"] == 1][["Date", "Weekly_Sales"]].sort_values("Date")
store1_ts = store1.set_index("Date")["Weekly_Sales"]

# -----------------------------
# 2. ARIMA Forecast
# -----------------------------
train = store1_ts.iloc[:-12]
test = store1_ts.iloc[-12:]

arima_model = ARIMA(train, order=(1,1,0))
arima_fit = arima_model.fit()
arima_forecast = arima_fit.forecast(steps=12)

# -----------------------------
# 3. Prophet Forecast
# -----------------------------
prophet_train = store1.rename(columns={"Date":"ds", "Weekly_Sales":"y"}).iloc[:-12]
prophet_model = Prophet()
prophet_model.fit(prophet_train)

future = prophet_model.make_future_dataframe(periods=12, freq="W")
prophet_forecast = prophet_model.predict(future).set_index("ds")["yhat"][-12:]

# -----------------------------
# 4. A/B Testing
# -----------------------------
arima_mse = mean_squared_error(test, arima_forecast)
prophet_mse = mean_squared_error(test, prophet_forecast)

with open("results.txt", "w", encoding="utf-8") as f:
    f.write(f"ARIMA MSE: {arima_mse}\n")
    f.write(f"Prophet MSE: {prophet_mse}\n")
    if arima_mse < prophet_mse:
        f.write("✅ ARIMA performed better\n")
    else:
        f.write("✅ Prophet performed better\n")

# Save comparison plot
plt.figure(figsize=(12,6))
plt.plot(test.index, test.values, label="Actual Sales", marker="o")
plt.plot(test.index, arima_forecast.values, label="ARIMA Forecast", marker="x", color="red")
plt.plot(test.index, prophet_forecast.values, label="Prophet Forecast", marker="s", color="green")
plt.title("A/B Test: ARIMA vs Prophet - Store 1 Weekly Sales")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.legend()
plt.savefig("ab_test_comparison.png")
plt.close()

# -----------------------------
# 5. LSTM Forecast
# -----------------------------
sales_data = store1[["Weekly_Sales"]].values
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(sales_data)

# Create sequences
window = 4
X, y = [], []
for i in range(len(scaled_data) - window):
    X.append(scaled_data[i:i+window])
    y.append(scaled_data[i+window])
X, y = np.array(X), np.array(y)

# Train-test split
X_train, X_test = X[:-12], X[-12:]
y_train, y_test = y[:-12], y[-12:]

# LSTM Model
lstm_model = Sequential([
    LSTM(50, activation="relu", input_shape=(X_train.shape[1], 1)),
    Dense(1)
])
lstm_model.compile(optimizer="adam", loss="mse")
lstm_model.fit(X_train, y_train, epochs=30, verbose=0)

# Predictions
y_pred = lstm_model.predict(X_test)
y_pred_rescaled = scaler.inverse_transform(y_pred)
y_test_rescaled = scaler.inverse_transform(y_test)

# Save LSTM plot
plt.figure(figsize=(12,5))
plt.plot(range(len(y_test_rescaled)), y_test_rescaled, label="Actual Sales", marker="o")
plt.plot(range(len(y_pred_rescaled)), y_pred_rescaled, label="LSTM Forecast", marker="x")
plt.title("LSTM Forecast vs Actual Sales (Store 1)")
plt.xlabel("Weeks")
plt.ylabel("Weekly Sales")
plt.legend()
plt.savefig("lstm_forecast.png")
plt.close()

# -----------------------------
# 6. ANN Forecast (Simple Neural Net)
# -----------------------------
# Prepare flattened sequences for ANN
X_seq, y_seq = [], []
for i in range(len(scaled_data) - window):
    X_seq.append(scaled_data[i:i+window].flatten())
    y_seq.append(scaled_data[i+window])
X_seq, y_seq = np.array(X_seq), np.array(y_seq)

X_train_ann, X_test_ann = X_seq[:-12], X_seq[-12:]
y_train_ann, y_test_ann = y_seq[:-12], y_seq[-12:]

# ANN Model
ann_model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train_ann.shape[1],)),
    Dense(32, activation="relu"),
    Dense(1)
])
ann_model.compile(optimizer="adam", loss="mse")
ann_model.fit(X_train_ann, y_train_ann, epochs=30, verbose=0)

# Predictions
y_pred_ann = ann_model.predict(X_test_ann)
y_pred_ann_rescaled = scaler.inverse_transform(y_pred_ann)
y_test_ann_rescaled = scaler.inverse_transform(y_test_ann)

# Save ANN plot
plt.figure(figsize=(12,5))
plt.plot(range(len(y_test_ann_rescaled)), y_test_ann_rescaled, label="Actual Sales", marker="o")
plt.plot(range(len(y_pred_ann_rescaled)), y_pred_ann_rescaled, label="ANN Forecast", marker="x")
plt.title("ANN Forecast vs Actual Sales")
plt.xlabel("Weeks")
plt.ylabel("Weekly Sales")
plt.legend()
plt.savefig("ann_forecast.png")
plt.close()

# -----------------------------
# 7. Clustering (K-Means + PCA)
# -----------------------------
store_sales = df.groupby("Store")["Weekly_Sales"].mean().reset_index()

kmeans = KMeans(n_clusters=3, random_state=42)
store_sales["Cluster"] = kmeans.fit_predict(store_sales[["Weekly_Sales"]])

pca = PCA(n_components=1)
store_sales["PCA_Sales"] = pca.fit_transform(store_sales[["Weekly_Sales"]])

plt.figure(figsize=(8,5))
plt.scatter(store_sales["PCA_Sales"], store_sales["Weekly_Sales"], 
            c=store_sales["Cluster"], cmap="viridis")
plt.title("Store Clustering by Average Sales")
plt.xlabel("PCA Component")
plt.ylabel("Average Weekly Sales")
plt.savefig("store_clusters.png")
plt.close()

# -----------------------------
# 8. Classification (Stockout Risk)
# -----------------------------
df["Stockout_Risk"] = (df["Weekly_Sales"] < df["Weekly_Sales"].quantile(0.2)).astype(int)
X = df[["Temperature", "FuelPrice", "CPI", "Unemployment"]]
y = df["Stockout_Risk"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Stockout Risk Classification Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

importances = pd.Series(clf.feature_importances_, index=X.columns)
importances.plot(kind="bar", figsize=(6,4), title="Feature Importance (Stockout Risk)")
plt.tight_layout()
plt.savefig("stockout_feature_importance.png")
plt.close()

print("✅ All tasks completed! Results and plots saved.")
