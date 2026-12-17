import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline

df = pd.read_csv("/content/energydata_complete.csv")

from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression

#No null value from running below
#df.isna().sum().sum()

df["date"] = pd.to_datetime(df["date"], format="mixed")
df = df.sort_values("date").reset_index(drop=True)

diffs = df["date"].diff().dropna()

n = len(df)

#Split data alongside feature selections
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end].copy()
val_df = df.iloc[train_end:val_end].copy()
test_df = df.iloc[val_end:].copy()

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
base_features = [c for c in numeric_cols if c != "Appliances"]

X_tr_raw = train_df[base_features]
X_va_raw = val_df[base_features]
X_te_raw = test_df[base_features]
y_tr_raw = train_df["Appliances"]

#Running information gain
mi_scores = mutual_info_regression(X_tr_raw, y_tr_raw, random_state=42)
mi_ranking = pd.Series(mi_scores, index=base_features).sort_values(ascending=False)

print("All numeric features by Mutual Information (train set only):")
print(mi_ranking.round(4))

#Grouping attributes by whether they are indoor or outdoor then grouping indoor by humidity and temperature.
#From above information gain, we see rv_1 and rv_2 has value 0 for mi so we can exclude those here.
indoor_temp_cols = [

    c for c in ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"] if c in train_df.columns

    ]

indoor_rh_cols = [

    c for c in ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]

    if c in train_df.columns

    ]

weather_cols = [

    c for c in ["T6", "RH_6", "T_out", "Press_mm_hg", "RH_out", "Windspeed","Tdewpoint","Visibility"]

    if c in train_df.columns

    ]

grouped_tr = pd.DataFrame(index=train_df.index)

#Standardize
temp_scaler = StandardScaler()
temp_pca = PCA(n_components=1, random_state=42)
t_tr = X_tr_raw[indoor_temp_cols]
t_tr_pc1 = temp_pca.fit_transform(temp_scaler.fit_transform(t_tr))[:, 0]

rh_scaler = StandardScaler()
rh_pca = PCA(n_components=1, random_state=42)
rh_tr = X_tr_raw[indoor_rh_cols]
rh_tr_pc1 = rh_pca.fit_transform(rh_scaler.fit_transform(rh_tr))[:, 0]

#Adding the necessary columns
grouped_tr["temp_mean"] = t_tr.mean(axis=1)
grouped_tr["temp_std"] = t_tr.std(axis=1)
grouped_tr["temp_pc1"] = t_tr_pc1

grouped_tr["rh_mean"] = rh_tr.mean(axis=1)
grouped_tr["rh_std"] = rh_tr.std(axis=1)
grouped_tr["rh_pc1"] = rh_tr_pc1

for w_col in weather_cols:

    grouped_tr[w_col] = X_tr_raw[w_col]

if "lights" in X_tr_raw.columns:

    grouped_tr["lights"] = X_tr_raw["lights"]

mi_grouped = pd.Series(

    mutual_info_regression(grouped_tr, y_tr_raw, random_state=42),
    index=grouped_tr.columns,

    ).sort_values(ascending=False)

#Validation and testing set creation
X_va_raw = val_df[base_features]

X_te_raw = test_df[base_features]

def transform_grouped(part_raw):

    out = pd.DataFrame(index=part_raw.index)

    t_part = part_raw[indoor_temp_cols]

    out["temp_mean"] = t_part.mean(axis=1)
    out["temp_std"] = t_part.std(axis=1)
    out["temp_pc1"] = temp_pca.transform(temp_scaler.transform(t_part))[:, 0]

    rh_part = part_raw[indoor_rh_cols]
    out["rh_mean"] = rh_part.mean(axis=1)
    out["rh_std"] = rh_part.std(axis=1)
    out["rh_pc1"] = rh_pca.transform(rh_scaler.transform(rh_part))[:, 0]

    for w_col in weather_cols:
        out[w_col] = part_raw[w_col]

    if "lights" in part_raw.columns:
        out["lights"] = part_raw["lights"]

    return out


grouped_va = transform_grouped(X_va_raw)
grouped_te = transform_grouped(X_te_raw)

#Creating a third set which isn't grouped but also has reduce columns from using information gain.
#Threshold can be adjusted and in this case
mi_threshold = 0.08

candidate_raw = [

    col
    for col, score in mi_ranking.items()
    if score >= mi_threshold

    ]

#Choosing up to 6 columns if they meet the threshold requirement. In this case the threshold number I selected wasn't as necessary as quite some predictors have high MI.
hybrid_raw_cols = candidate_raw[:6]

#Creating a helper function to create the third set for train/val/test
def build_raw_subset(part_df, selected_cols):

    valid_cols = [c for c in selected_cols if c in part_df.columns]

    return part_df[valid_cols].copy()


raw_sub_tr = build_raw_subset(train_df, hybrid_raw_cols)
raw_sub_va = build_raw_subset(val_df, hybrid_raw_cols)
raw_sub_te = build_raw_subset(test_df, hybrid_raw_cols)

#Standardizing each feature set using training data only to prevent leakage
def standardize_splits(X_tr, X_va, X_te):

    scaler = StandardScaler()

    X_tr_scaled = pd.DataFrame(

        scaler.fit_transform(X_tr), index=X_tr.index, columns=X_tr.columns

    )

    X_va_scaled = pd.DataFrame(

        scaler.transform(X_va), index=X_va.index, columns=X_va.columns

    )

    X_te_scaled = pd.DataFrame(

        scaler.transform(X_te), index=X_te.index, columns=X_te.columns

    )

    return X_tr_scaled, X_va_scaled, X_te_scaled, scaler


X_tr_raw_sc, X_va_raw_sc, X_te_raw_sc, raw_scaler = standardize_splits(

    X_tr_raw, X_va_raw, X_te_raw

)

grouped_tr_sc, grouped_va_sc, grouped_te_sc, grouped_scaler = standardize_splits(

    grouped_tr, grouped_va, grouped_te

)

raw_sub_tr_sc, raw_sub_va_sc, raw_sub_te_sc, raw_sub_scaler = standardize_splits(

    raw_sub_tr, raw_sub_va, raw_sub_te

)

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)

axes[0].plot(df["date"], df["Appliances"], linewidth=0.6)
axes[0].set_title("Appliances Energy Consumption Over Full Timeline")
axes[0].set_ylabel("Appliances (Wh)")
axes[0].set_xlabel("Timestamp")

zoom = df.iloc[:1008]
axes[1].plot(zoom["date"], zoom["Appliances"], linewidth=1.0)
axes[1].set_title("Appliances Energy Consumption — First 7 Days (10-min intervals)")
axes[1].set_ylabel("Appliances (Wh)")
axes[1].set_xlabel("Timestamp")

plt.tight_layout()
plt.show()

plot_df = grouped_tr.copy()
plot_df["Appliances"] = y_tr_raw.loc[grouped_tr.index]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1. lights vs Appliances
ax = axes[0, 0]
ax.scatter(plot_df["lights"], plot_df["Appliances"], alpha=0.25, s=12)
ax.set_title("lights vs. Appliances (Train)")
ax.set_xlabel("lights (Wh)")
ax.set_ylabel("Appliances (Wh)")

# 2. Indoor Humidity (rh_mean & rh_pc1) vs Appliances
ax = axes[0, 1]
hb_rh = ax.hexbin(
    plot_df["rh_mean"],
    plot_df["Appliances"],
    gridsize=35,
    mincnt=1,
    cmap="Blues",
)
ax.set_title("Indoor Humidity Mean (rh_mean) vs. Appliances (Train)")
ax.set_xlabel("rh_mean (%)")
ax.set_ylabel("Appliances (Wh)")
fig.colorbar(hb_rh, ax=ax, label="Count")

# 3. Indoor Temperature (temp_mean) vs Appliances
ax = axes[1, 0]
hb_t = ax.hexbin(
    plot_df["temp_mean"],
    plot_df["Appliances"],
    gridsize=35,
    mincnt=1,
    cmap="Oranges",
)
ax.set_title("Indoor Temp Mean (temp_mean) vs. Appliances (Train)")
ax.set_xlabel("temp_mean (°C)")
ax.set_ylabel("Appliances (Wh)")
fig.colorbar(hb_t, ax=ax, label="Count")

# 4. Outdoor Temp (T_out) vs Appliances (falls back to Press_mm_hg if T_out absent)
ax = axes[1, 1]
weather_x = "T_out" if "T_out" in plot_df.columns else "Press_mm_hg"
hb_w = ax.hexbin(
    plot_df[weather_x],
    plot_df["Appliances"],
    gridsize=35,
    mincnt=1,
    cmap="Greens",
)
ax.set_title(f"{weather_x} vs. Appliances (Train)")
ax.set_xlabel(weather_x)
ax.set_ylabel("Appliances (Wh)")
fig.colorbar(hb_w, ax=ax, label="Count")

plt.tight_layout()
plt.show()

#This is the rolling-windows and lookback feature I described which is applied to the dataset
def add_causal_time_features(X_part,y_part,date_part,):

    out = X_part.copy()

    #This shifts 10 min back to the most recent time prior to current time
    #We use this for our rolling later as we should not use the current time for rolling
    y_past = y_part.shift(1)

    #Times from like 10 min, 20 min to an hour, 2 hour and 24-hour
    #This will be used to create columns of lag behind
    for lag in [1, 2, 3, 6, 12, 144]:

        out[f"y_lag_{lag}"] = y_part.shift(lag)

    #Running rolling mean and std
    out["y_roll_mean_6_past"] = y_past.rolling(6, min_periods=1).mean()
    out["y_roll_std_6_past"] = y_past.rolling(6, min_periods=1).std().fillna(0.0)
    out["y_roll_mean_18_past"] = y_past.rolling(18, min_periods=1).mean()

    dt = pd.to_datetime(date_part)

    #Conversion to minute
    tod_minutes = dt.dt.hour * 60 + dt.dt.minute

    out["tod_sin"] = np.sin(2 * np.pi * tod_minutes / 1440.0)
    out["tod_cos"] = np.cos(2 * np.pi * tod_minutes / 1440.0)

    dow = dt.dt.dayofweek

    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(int)

    return out

#Metrics for testing
def regression_metrics(y_true, y_pred):

  return {

      "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
      "mae": float(mean_absolute_error(y_true, y_pred)),
      "r2": float(r2_score(y_true, y_pred))

  }

#The different datasets
ridge_feature_sets = {

    "full": (X_tr_raw, X_va_raw, X_te_raw),
    "grouped": (grouped_tr, grouped_va, grouped_te),
    "raw_subset": (raw_sub_tr, raw_sub_va, raw_sub_te)

}

#Target sets
y_tr = train_df["Appliances"]
y_va = val_df["Appliances"]
y_te = test_df["Appliances"]

ridge_rows = []

ridge_prepared = {}

ridge_coef_dfs = {}

#Running ridge for each of the three datasets
for name, (X_tr_b, X_va_b, X_te_b) in ridge_feature_sets.items():

    X_tr_f = add_causal_time_features(X_tr_b, y_tr, train_df["date"])
    X_va_f = add_causal_time_features(X_va_b, y_va, val_df["date"])
    X_te_f = add_causal_time_features(X_te_b, y_te, test_df["date"])

    #Location of non-null values after running above method since above shift rows
    tr_mask = X_tr_f.notna().all(axis=1)
    va_mask = X_va_f.notna().all(axis=1)
    te_mask = X_te_f.notna().all(axis=1)

    #We want non-null rows
    X_tr_c, y_tr_c = X_tr_f.loc[tr_mask], y_tr.loc[tr_mask]
    X_va_c, y_va_c = X_va_f.loc[va_mask], y_va.loc[va_mask]
    X_te_c, y_te_c = X_te_f.loc[te_mask], y_te.loc[te_mask]

    ridge_prepared[name] = (X_tr_c, y_tr_c, X_va_c, y_va_c, X_te_c, y_te_c)

    ridge_pipe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge_pipe.fit(X_tr_c, y_tr_c)

    #No need for validation data to get "best" model like in MLP due to Ridge having closed-form/convex solution
    #Thus, we just calculate the errors to see our performance
    tr_m = regression_metrics(y_tr_c, ridge_pipe.predict(X_tr_c))
    va_m = regression_metrics(y_va_c, ridge_pipe.predict(X_va_c))
    te_m = regression_metrics(y_te_c, ridge_pipe.predict(X_te_c))

    print(f"[{name}] Test RMSE: {te_m['rmse']}, Test MAE: {te_m['mae']}, Test R2: {te_m['r2']}")

    coef_df = pd.DataFrame({
        "feature": X_tr_c.columns,
        "coef": ridge_pipe.named_steps["ridge"].coef_,
    })
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df["direction"] = np.where(coef_df["coef"] >= 0, "positive", "negative")
    coef_df = coef_df.sort_values("coef", ascending=False).reset_index(drop=True)
    ridge_coef_dfs[name] = coef_df

    print(f"\n[{name}] Top Positive Coefficients:")
    print(coef_df[coef_df["coef"] > 0].head(10).to_string(index=False))
    print(f"\n[{name}] Top Negative Coefficients:")
    print(coef_df[coef_df["coef"] < 0].sort_values("coef", ascending=True).head(10).to_string(index=False))

    #Final result
    ridge_rows.append(

        {
            "model": "Ridge",
            "feature_set": name,
            "n_features": X_tr_c.shape[1],
            "train_mae": tr_m["mae"],
            "train_r2": tr_m["r2"],
            "train_rmse": tr_m["rmse"],
            "val_rmse": va_m["rmse"],
            "val_mae": va_m["mae"],
            "val_r2": va_m["r2"],
            "test_rmse": te_m["rmse"],
            "test_mae": te_m["mae"],
            "test_r2": te_m["r2"]
          }

    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
np.random.seed(42)

#Additional sequence windowing lookback on the datasets (which will be 6 hour lookback) specifically for GRU training
def make_sequences(X_arr,y_arr,seq_len):

    xs, ys = [], []

    for i in range(len(X_arr) - seq_len):

        xs.append(X_arr[i : i + seq_len])

        ys.append(y_arr[i + seq_len])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

#Building GRU class and model using pytorch
class GRUForecaster(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers, dropout):

        super().__init__()

        self.gru = nn.GRU(

            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0

        )

        self.head = nn.Sequential(

            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)

        )

    def forward(self, x):

        out, _ = self.gru(x)
        last_step = out[:, -1, :]

        return self.head(last_step)

    def eval_metrics(y_true, y_pred):

      return {

        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),

      }

    #The training and evaluation method to find the best GRU model
    def train_eval_gru(X_tr_c,y_tr_c,X_va_c,y_va_c,X_te_c,y_te_c,seq_len,hidden_size,epochs,batch_size,lr,weight_decay,num_layers=2,dropout=0.2,patience=20):

      #Proprocessing here
      x_scaler = StandardScaler()

      X_tr_sc = x_scaler.fit_transform(X_tr_c.to_numpy(dtype=np.float32))
      X_va_sc = x_scaler.transform(X_va_c.to_numpy(dtype=np.float32))
      X_te_sc = x_scaler.transform(X_te_c.to_numpy(dtype=np.float32))

      y_scaler = StandardScaler()

      y_tr_sc = y_scaler.fit_transform(y_tr_c.to_numpy(dtype=np.float32).reshape(-1, 1)).ravel()
      y_va_sc = y_scaler.transform(y_va_c.to_numpy(dtype=np.float32).reshape(-1, 1)).ravel()
      y_te_sc = y_scaler.transform(y_te_c.to_numpy(dtype=np.float32).reshape(-1, 1)).ravel()

      X_tr_seq, y_tr_seq = make_sequences(X_tr_sc, y_tr_sc, seq_len=seq_len)
      X_va_seq, y_va_seq = make_sequences(X_va_sc, y_va_sc, seq_len=seq_len)
      X_te_seq, y_te_seq = make_sequences(X_te_sc, y_te_sc, seq_len=seq_len)

      y_tr_true = y_scaler.inverse_transform(y_tr_seq.reshape(-1, 1)).ravel()
      y_va_true = y_scaler.inverse_transform(y_va_seq.reshape(-1, 1)).ravel()
      y_te_true = y_scaler.inverse_transform(y_te_seq.reshape(-1, 1)).ravel()

      #Dataloader for mini-batch splitting
      train_loader = DataLoader(

          TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq).unsqueeze(1)),
          batch_size=batch_size,
          shuffle=True

          )

      X_tr_t = torch.from_numpy(X_tr_seq).to(device)
      X_va_t = torch.from_numpy(X_va_seq).to(device)
      X_te_t = torch.from_numpy(X_te_seq).to(device)

      model = GRUForecaster(input_size=X_tr_c.shape[1], hidden_size=hidden_size, num_layers=num_layers, dropout=dropout).to(device)

      optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

      criterion = nn.MSELoss()

      best_val_rmse = float("inf")

      best_state = None

      epochs_no_improve = 0

      history = []

      for epoch in range(1, epochs + 1):

        model.train()

        for bx, by in train_loader:

            bx, by = bx.to(device), by.to(device)

            optimizer.zero_grad()

            loss = criterion(model(bx), by)

            loss.backward()

            optimizer.step()

        model.eval()

        with torch.no_grad():

            tr_pred_sc = model(X_tr_t).squeeze(1).cpu().numpy()
            tr_pred = y_scaler.inverse_transform(tr_pred_sc.reshape(-1, 1)).ravel()

            va_pred_sc = model(X_va_t).squeeze(1).cpu().numpy()

            va_pred = y_scaler.inverse_transform(va_pred_sc.reshape(-1, 1)).ravel()

        tr_m = GRUForecaster.eval_metrics(y_tr_true, tr_pred)
        va_m = GRUForecaster.eval_metrics(y_va_true, va_pred)

        history.append({"epoch": epoch, "train_rmse": tr_m["rmse"], "val_rmse": va_m["rmse"], "val_mae": va_m["mae"], "val_r2": va_m["r2"]})

        #Check if this current model has better validation performance
        if va_m["rmse"] < best_val_rmse:

            best_val_rmse = va_m["rmse"]

            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            epochs_no_improve = 0

        else:

            epochs_no_improve += 1

            if epochs_no_improve >= patience:

                break

      if best_state is not None:

          #Load best model
          model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

      model.eval()

      #Check how this "best" model will perform in predicting the train, val, and test sets
      with torch.no_grad():

          tr_pred_sc = model(torch.from_numpy(X_tr_seq).to(device)).squeeze(1).cpu().numpy()

          va_pred_sc = model(X_va_t).squeeze(1).cpu().numpy()

          te_pred_sc = model(X_te_t).squeeze(1).cpu().numpy()

      tr_pred = y_scaler.inverse_transform(tr_pred_sc.reshape(-1, 1)).ravel()
      va_pred = y_scaler.inverse_transform(va_pred_sc.reshape(-1, 1)).ravel()
      te_pred = y_scaler.inverse_transform(te_pred_sc.reshape(-1, 1)).ravel()

      bundle = {

        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "seq_len": seq_len,
        "feature_cols": list(X_tr_c.columns),
        "history": pd.DataFrame(history),
        "val_true": y_va_true,
        "val_pred": va_pred,
        "test_true": y_te_true,
        "test_pred": te_pred,

        }

      return GRUForecaster.eval_metrics(y_tr_true, tr_pred), GRUForecaster.eval_metrics(y_va_true, va_pred), GRUForecaster.eval_metrics(y_te_true, te_pred), bundle

gru_rows = []
gru_bundles = {}

#This is running GRU on all three datasets
for name, (X_tr_c, y_tr_c, X_va_c, y_va_c, X_te_c, y_te_c) in ridge_prepared.items():

    tr_m, va_m, te_m, bundle = GRUForecaster.train_eval_gru(

        X_tr_c,
        y_tr_c,
        X_va_c,
        y_va_c,
        X_te_c,
        y_te_c,
        seq_len=36,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        epochs=100,
        batch_size=256,
        lr=1e-3,
        weight_decay=1e-4,
        patience=20

    )

    print(f"[{name}] Test RMSE: {te_m['rmse']}, Test MAE: {te_m['mae']}, Test R2: {te_m['r2']}")

    gru_bundles[name] = bundle

    gru_rows.append(

        {
            "model": "GRU",
            "feature_set": name,
            "train_mae": tr_m["mae"],
            "train_r2": tr_m["r2"],
            "train_rmse": tr_m["rmse"],
            "val_rmse": va_m["rmse"],
            "val_mae": va_m["mae"],
            "val_r2": va_m["r2"],
            "test_rmse": te_m["rmse"],
            "test_mae": te_m["mae"],
            "test_r2": te_m["r2"]
        }

    )

gru_summary_df = pd.DataFrame(gru_rows).sort_values("val_rmse").reset_index(drop=True)

print("GRU Train /Val /Test Summary: ")
print(gru_summary_df.to_string(index=False))

#Plotting the train/val epochs for each of the three datasets
fig, axes = plt.subplots(1, len(gru_bundles), figsize=(5 * len(gru_bundles), 4), sharey=True)

if len(gru_bundles) == 1:

    axes = [axes]

for ax, (name, bundle) in zip(axes, gru_bundles.items()):

    hist = bundle["history"]
    ax.plot(hist["epoch"], hist["train_rmse"], label="Train RMSE")
    ax.plot(hist["epoch"], hist["val_rmse"], label="Val RMSE")
    ax.set_title(f"{name}")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.3)
    ax.legend()

axes[0].set_ylabel("RMSE")
fig.suptitle("GRU Training vs. Validation RMSE Over Epochs")
plt.tight_layout()
plt.show()
