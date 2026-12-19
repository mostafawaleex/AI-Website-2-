import os
import json
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "model_bundle.json")
CHARTS_DIR = os.path.join(BASE_DIR, "static", "charts")

CANDIDATE_CSVS = [
    "cleaned_data.csv",
    "dirty_data.csv",
    "Housing.csv",
    "housing.csv",
]

FEATURE_COLS = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking",
    "mainroad",
    "prefarea",
    "airconditioning",
    "furnishingstatus",
]
TARGET_COL = "price"
K_SWEEP = [1, 3, 5, 7, 9, 11, 15, 21, 31, 45]

# Notebook oat & ochre palette
BG_COLOR = "#F8F4EB"
INK_COLOR = "#2E2620"
MUTED_COLOR = "#655A4E"
OCHRE_COLOR = "#8F5A0F"
SAGE_COLOR = "#566638"
RUST_COLOR = "#A63A2B"
GRID_COLOR = "#D9CEBB"


def clean_num(val):
    """Convert numeric values cleanly to int if whole, else rounded float."""
    f = float(val)
    if np.isfinite(f) and f.is_integer():
        return int(f)
    return round(f, 2)


class CustomKNNRegressor:
    """From-scratch KNN Regressor supporting Euclidean and Manhattan distances."""

    def __init__(self, n_neighbors=5, metric="euclidean"):
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=float)
        return self

    def _distances(self, x):
        diff = self.X_train_ - x
        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        preds = []
        k = min(self.n_neighbors, len(self.X_train_))
        for x in X:
            dists = self._distances(x)
            nearest_idx = np.argsort(dists)[:k]
            preds.append(float(np.mean(self.y_train_[nearest_idx])))
        return np.asarray(preds, dtype=float)


class CustomKNNClassifier:
    """From-scratch KNN Classifier matching the team Colab notebook."""

    def __init__(self, n_neighbors=5, metric="euclidean"):
        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        return self

    def _distances(self, x):
        diff = self.X_train_ - x
        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        preds = []
        k = min(self.n_neighbors, len(self.X_train_))
        for x in X:
            dists = self._distances(x)
            nearest = np.argpartition(dists, k - 1)[:k]
            labels, counts = np.unique(self.y_train_[nearest], return_counts=True)
            preds.append(labels[np.argmax(counts)])
        return np.asarray(preds)


def knn_regression_scratch(X_train, y_train, X_eval, k=5, metric="euclidean"):
    model = CustomKNNRegressor(n_neighbors=k, metric=metric).fit(X_train, y_train)
    return model.predict(X_eval)


def find_csv_file():
    for name in CANDIDATE_CSVS:
        p = os.path.join(BASE_DIR, name)
        if os.path.exists(p):
            return p
    for fname in os.listdir(BASE_DIR):
        if fname.lower().endswith(".csv"):
            p = os.path.join(BASE_DIR, fname)
            try:
                cols = [c.strip().lower() for c in pd.read_csv(p, nrows=1).columns]
                if "price" in cols and "area" in cols:
                    return p
            except Exception:
                continue
    return None


def clean_housing_dataframe(df):
    """Exact cleaning & encoding pipeline from the team Colab notebook."""
    df_clean = df.copy()
    df_clean.columns = [c.strip().lower() for c in df_clean.columns]

    for col in ["price", "area"]:
        if col in df_clean.columns:
            df_clean[col] = (
                df_clean[col]
                .astype(str)
                .str.replace("sqm", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    cat_cols = [
        c for c in [
            "mainroad",
            "guestroom",
            "basement",
            "hotwaterheating",
            "airconditioning",
            "prefarea",
            "furnishingstatus",
        ]
        if c in df_clean.columns
    ]
    for col in cat_cols:
        df_clean[col] = df_clean[col].astype(str).str.strip().str.lower()
        df_clean.loc[df_clean[col].isin(["nan", "none", ""]), col] = np.nan

    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    num_cols = [c for c in ["area", "bedrooms", "bathrooms", "stories", "parking"] if c in df_clean.columns]
    for col in num_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    if "price" in df_clean.columns:
        df_clean = df_clean.dropna(subset=["price"]).reset_index(drop=True)

    for col in ["price", "area"]:
        if col in df_clean.columns:
            q1, q3 = df_clean[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            df_clean[col] = df_clean[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    for col in cat_cols:
        if df_clean[col].isna().any():
            modes = df_clean[col].mode()
            fill_val = modes.iloc[0] if len(modes) > 0 else "0"
            df_clean[col] = df_clean[col].fillna(fill_val)

    binary_map = {"yes": 1, "no": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "true": 1, "false": 0}
    for col in ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].map(binary_map).fillna(0).astype(int)

    furn_map = {
        "unfurnished": 0,
        "semi-furnished": 1,
        "furnished": 2,
        "0": 0,
        "1": 1,
        "2": 2,
        "0.0": 0,
        "1.0": 1,
        "2.0": 2,
    }
    if "furnishingstatus" in df_clean.columns:
        df_clean["furnishingstatus"] = df_clean["furnishingstatus"].map(furn_map).fillna(1).astype(int)

    return df_clean


def generate_synthetic_housing_df(n=545):
    """Fallback synthetic dataset with the exact 9 features & price range if CSV is not copied yet."""
    rng = np.random.default_rng(42)
    area = np.round(rng.normal(5180, 1950, n)).clip(1650, 10440)
    bedrooms = rng.choice([2, 3, 4, 5], size=n, p=[0.25, 0.52, 0.18, 0.05])
    bathrooms = rng.choice([1, 2, 3], size=n, p=[0.68, 0.27, 0.05])
    stories = rng.choice([1, 2, 3, 4], size=n, p=[0.41, 0.43, 0.09, 0.07])
    parking = rng.choice([0, 1, 2, 3], size=n, p=[0.54, 0.23, 0.19, 0.04])
    mainroad = rng.choice([0, 1], size=n, p=[0.14, 0.86])
    prefarea = rng.choice([0, 1], size=n, p=[0.76, 0.24])
    airconditioning = rng.choice([0, 1], size=n, p=[0.68, 0.32])
    furnishingstatus = rng.choice([0, 1, 2], size=n, p=[0.33, 0.41, 0.26])

    noise = rng.normal(0, 650000, n)
    price = (
        950000
        + area * 340
        + bedrooms * 190000
        + bathrooms * 780000
        + stories * 360000
        + parking * 260000
        + mainroad * 380000
        + prefarea * 620000
        + airconditioning * 790000
        + furnishingstatus * 230000
        + noise
    )
    price = np.round(price).clip(1750000, 9485000)

    return pd.DataFrame(
        {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "parking": parking,
            "mainroad": mainroad,
            "prefarea": prefarea,
            "airconditioning": airconditioning,
            "furnishingstatus": furnishingstatus,
            "price": price,
        }
    )


def build_dummy_or_csv_bundle():
    csv_path = find_csv_file()
    if csv_path is not None:
        raw_df = pd.read_csv(csv_path)
        df_clean = clean_housing_dataframe(raw_df)
        is_mock = False
        source_name = os.path.basename(csv_path)
        print(f"[OK] Loaded real dataset '{source_name}' ({len(df_clean)} rows).")
    else:
        df_clean = generate_synthetic_housing_df(545)
        is_mock = True
        source_name = "synthetic_demo"
        print("[DEMO] cleaned_data.csv not found yet — using synthetic 9-feature fallback.")

    feature_names = [c for c in FEATURE_COLS if c in df_clean.columns]
    X = df_clean[feature_names].to_numpy(dtype=float)
    y_price = df_clean[TARGET_COL].to_numpy(dtype=float)

    # Exact 1/3 and 2/3 quantile price tiers from the team notebook
    q1, q2 = df_clean[TARGET_COL].quantile([1 / 3, 2 / 3])
    price_tiers = pd.cut(
        df_clean[TARGET_COL],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["Cheap", "Medium", "Expensive"],
    ).astype(str).to_numpy()

    # Regression split (matches Cell 1 & Cell 17: test_size=0.2, random_state=42)
    idx_all = np.arange(len(df_clean))
    train_idx, test_idx = train_test_split(idx_all, test_size=0.2, random_state=42)

    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train_price, y_test_price = y_price[train_idx], y_price[test_idx]
    y_train_class = price_tiers[train_idx]

    # StandardScaler fit strictly on X_train_raw (matches team notebook)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    k_values = [k for k in K_SWEEP if k <= len(X_train_raw)]
    train_mae_list = []
    test_mae_list = []
    euclidean_mae_list = []
    manhattan_mae_list = []
    sklearn_mae_by_k = []

    for kv in k_values:
        tr_pred = knn_regression_scratch(X_train_scaled, y_train_price, X_train_scaled, k=kv, metric="euclidean")
        te_pred_euc = knn_regression_scratch(X_train_scaled, y_train_price, X_test_scaled, k=kv, metric="euclidean")
        te_pred_man = knn_regression_scratch(X_train_scaled, y_train_price, X_test_scaled, k=kv, metric="manhattan")

        sk_reg = KNeighborsRegressor(n_neighbors=kv, metric="euclidean").fit(X_train_scaled, y_train_price)
        te_pred_sk = sk_reg.predict(X_test_scaled)

        train_mae_list.append(round(float(mean_absolute_error(y_train_price, tr_pred)), 2))
        test_mae_list.append(round(float(mean_absolute_error(y_test_price, te_pred_euc)), 2))
        euclidean_mae_list.append(round(float(mean_absolute_error(y_test_price, te_pred_euc)), 2))
        manhattan_mae_list.append(round(float(mean_absolute_error(y_test_price, te_pred_man)), 2))
        sklearn_mae_by_k.append(round(float(mean_absolute_error(y_test_price, te_pred_sk)), 2))

    # Optimal K on test set (excluding K=1 if another K generalizes better; min of test_mae_list)
    best_idx = int(np.argmin(test_mae_list))
    best_k = int(k_values[best_idx])

    # Unnormalized vs Standardized comparison at K=5 (exact match with Cell 1 of notebook)
    ref_k = 5 if 5 <= len(X_train_raw) else best_k
    raw_pred_k5 = KNeighborsRegressor(n_neighbors=ref_k, metric="euclidean").fit(X_train_raw, y_train_price).predict(X_test_raw)
    norm_pred_k5 = KNeighborsRegressor(n_neighbors=ref_k, metric="euclidean").fit(X_train_scaled, y_train_price).predict(X_test_scaled)
    raw_mae = round(float(mean_absolute_error(y_test_price, raw_pred_k5)), 2)
    norm_mae = round(float(mean_absolute_error(y_test_price, norm_pred_k5)), 2)

    # Scratch vs Scikit-Learn at best_k
    scratch_mae = test_mae_list[best_idx]
    sklearn_mae = sklearn_mae_by_k[best_idx]

    # Classification evaluation (stratified split matching Cell 14 & Cell 15 of notebook)
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, price_tiers, test_size=0.2, random_state=42, stratify=price_tiers
    )
    clf_scaler = StandardScaler()
    Xc_train_sc = clf_scaler.fit_transform(Xc_train)
    Xc_test_sc = clf_scaler.transform(Xc_test)

    class_labels = ["Cheap", "Medium", "Expensive"]
    clf_k = 5 if 5 <= len(Xc_train_sc) else best_k
    custom_clf = CustomKNNClassifier(n_neighbors=clf_k, metric="euclidean").fit(Xc_train_sc, yc_train)
    yc_pred = custom_clf.predict(Xc_test_sc)
    clf_accuracy = round(float(accuracy_score(yc_test, yc_pred)), 4)
    conf_mat = confusion_matrix(yc_test, yc_pred, labels=class_labels).tolist()

    feature_defaults = {}
    for j, fname in enumerate(feature_names):
        feature_defaults[fname] = clean_num(np.median(X_train_raw[:, j]))

    bundle = {
        "is_mock": is_mock,
        "source_file": source_name,
        "dataset_rows": int(len(df_clean)),
        "tier_cutoffs": [round(float(q1), 0), round(float(q2), 0)],
        "feature_names": feature_names,
        "feature_defaults": feature_defaults,
        "scaler_type": "StandardScaler",
        "scaler_center": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) if float(v) != 0.0 else 1.0 for v in scaler.scale_],
        "X_train_raw": [[clean_num(v) for v in row] for row in X_train_raw],
        "X_train_scaled": [[round(float(v), 6) for v in row] for row in X_train_scaled],
        "y_train_price": [round(float(v), 2) for v in y_train_price],
        "y_train_class": [str(v) for v in y_train_class],
        "best_k": best_k,
        "metrics": {
            "k_values": k_values,
            "train_mae": train_mae_list,
            "test_mae": test_mae_list,
            "euclidean_mae": euclidean_mae_list,
            "manhattan_mae": manhattan_mae_list,
            "sklearn_mae_by_k": sklearn_mae_by_k,
            "raw_mae": raw_mae,
            "norm_mae": norm_mae,
            "scratch_mae": scratch_mae,
            "sklearn_mae": sklearn_mae,
            "clf_k": clf_k,
            "clf_accuracy": clf_accuracy,
            "conf_matrix": conf_mat,
            "class_labels": class_labels,
        },
    }

    with open(BUNDLE_PATH, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    return bundle


def _apply_ax_style(fig, ax, title, xlabel, ylabel):
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=INK_COLOR, pad=10)
    ax.set_xlabel(xlabel, fontsize=10.5, color=MUTED_COLOR)
    ax.set_ylabel(ylabel, fontsize=10.5, color=MUTED_COLOR)
    ax.grid(True, linestyle="--", alpha=0.55, color=GRID_COLOR)
    ax.tick_params(colors=INK_COLOR, labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(GRID_COLOR)


def generate_charts(bundle, selected_k=None):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    m = bundle["metrics"]
    k_vals = m["k_values"]
    best_k = bundle["best_k"]

    # 1. Overfitting (K=1) vs Underfitting (Large K)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    _apply_ax_style(fig, ax, "Overfitting (K=1) vs. Underfitting (Large K)", "Number of Neighbours (K)", "Mean Absolute Error (MAE)")
    ax.plot(k_vals, m["train_mae"], marker="o", linewidth=2.2, color=MUTED_COLOR, label="Training MAE (K=1 memorizes -> 0)")
    ax.plot(k_vals, m["test_mae"], marker="s", linewidth=2.4, color=OCHRE_COLOR, label="Testing MAE (Unseen apartments)")
    ax.axvline(best_k, linestyle="--", linewidth=1.6, color=SAGE_COLOR, label=f"Optimal Test K = {best_k}")
    if selected_k and selected_k != best_k and selected_k <= max(k_vals):
        ax.axvline(selected_k, linestyle=":", linewidth=1.6, color=RUST_COLOR, label=f"Selected GUI K = {selected_k}")
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "1_overfitting_underfitting.png"))
    plt.close(fig)

    # 2. Distance Metrics: Euclidean vs Manhattan
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    _apply_ax_style(fig, ax, "Distance Metrics: Euclidean (L2) vs. Manhattan (L1)", "Number of Neighbours (K)", "Test MAE")
    ax.plot(k_vals, m["euclidean_mae"], marker="o", linewidth=2.3, color=OCHRE_COLOR, label="Euclidean (Straight-line L2)")
    ax.plot(k_vals, m["manhattan_mae"], marker="^", linewidth=2.3, color=SAGE_COLOR, label="Manhattan (City-block L1)")
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "2_distance_metrics.png"))
    plt.close(fig)

    # 3. Effect of Feature Standardization (Unnormalized vs StandardScaler)
    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=140)
    _apply_ax_style(fig, ax, "Impact of Feature Scaling (KNN Regression, K=5)", "Feature Representation", "Test MAE")
    bars = ax.bar(
        ["Unnormalized Raw\n(Area dominates)", "StandardScaler (Z-Score)\n(Balanced features)"],
        [m["raw_mae"], m["norm_mae"]],
        color=[RUST_COLOR, SAGE_COLOR],
        width=0.48,
    )
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * 1.015, f"{h:,.0f}", ha="center", va="bottom", fontweight="bold", fontsize=10, color=INK_COLOR)
    ax.set_ylim(0, max(m["raw_mae"], m["norm_mae"]) * 1.18)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "3_normalization_effect.png"))
    plt.close(fig)

    # 4. From-Scratch KNN Regression vs Scikit-Learn
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    _apply_ax_style(fig, ax, "From-Scratch KNN Regression vs. Scikit-Learn", "Number of Neighbours (K)", "Test MAE")
    sk_series = m.get("sklearn_mae_by_k", m["test_mae"])
    x_pos = np.arange(len(k_vals))
    w = 0.36
    ax.bar(x_pos - w / 2, m["test_mae"], width=w, color=OCHRE_COLOR, label="Custom Scratch KNN")
    ax.bar(x_pos + w / 2, sk_series, width=w, color=SAGE_COLOR, alpha=0.88, label="Scikit-Learn KNeighborsRegressor")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"K={kv}" for kv in k_vals], rotation=20)
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "4_scratch_vs_sklearn.png"))
    plt.close(fig)

    # 5. Confusion Matrix (Price Tier Classification)
    cm = np.asarray(m["conf_matrix"], dtype=int)
    labels = m["class_labels"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=140)
    fig.patch.set_facecolor(BG_COLOR)
    im = ax.imshow(cm, cmap="YlOrBr")
    ax.set_title(f"Price Tier Confusion Matrix (K={m.get('clf_k', 5)}, Acc={m['clf_accuracy']*100:.1f}%)", fontsize=12, fontweight="bold", color=INK_COLOR, pad=12)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=10, color=INK_COLOR)
    ax.set_yticklabels(labels, fontsize=10, color=INK_COLOR)
    ax.set_xlabel("Predicted Tier", fontsize=10.5, color=MUTED_COLOR)
    ax.set_ylabel("Actual Tier", fontsize=10.5, color=MUTED_COLOR)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontweight="bold", fontsize=11, color="#FFFFFF" if cm[i, j] > thresh else INK_COLOR)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "5_confusion_matrix.png"))
    plt.close(fig)


def generate_live_chart(similar_apartments, est_price, selected_k, selected_metric):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    labels = [f"#{apt['rank']} ({apt['category']})" for apt in similar_apartments]
    prices = [float(apt["price"]) for apt in similar_apartments]

    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=140)
    _apply_ax_style(
        fig,
        ax,
        f"Top {selected_k} Nearest Neighbour Prices ({selected_metric.capitalize()} Distance)",
        "Retrieved Neighbour Apartment",
        "Actual Price",
    )
    tier_colors = {
        "Cheap": SAGE_COLOR,
        "cheap": SAGE_COLOR,
        "Medium": OCHRE_COLOR,
        "medium": OCHRE_COLOR,
        "Expensive": RUST_COLOR,
        "expensive": RUST_COLOR,
    }
    colors = [tier_colors.get(apt["category"], OCHRE_COLOR) for apt in similar_apartments]
    bars = ax.bar(labels, prices, color=colors, width=0.52)
    ax.axhline(est_price, color=INK_COLOR, linestyle="--", linewidth=2.0, label=f"Predicted Mean: {est_price:,.0f}")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * 1.01, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK_COLOR)
    if len(labels) > 8:
        plt.xticks(rotation=30, ha="right")
    ax.set_ylim(0, max(prices + [est_price]) * 1.18 if prices else 1)
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "live_prediction.png"))
    plt.close(fig)


if __name__ == "__main__":
    bundle_data = build_dummy_or_csv_bundle()
    generate_charts(bundle_data)
    print(f"[DONE] Saved model_bundle.json (Optimal K={bundle_data['best_k']}) and 5 charts in static/charts/.")
