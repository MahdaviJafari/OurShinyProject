from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

TARGETS = [
    "Ductility (%)",
    "Yield strength (MPa)",
    "(Ultimate) Tensile strength (MPa)",
]
METALS = ["Al", "Cu", "Mn", "Ni", "Ti", "Fe", "Zr", "V", "Mo", "Co", "Nb", "Cr"]
ELEMENTS = [
    "Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "P", "Si", "Mo", "Co", "C", "B", "Cr",
]
NUM_FEATURES = [
    "Al", "Cu", "Mn", "N", "Ni", "Ti", "S", "Fe", "P", "Si",
    "Mo", "Co", "C", "B", "Cr", "Cluster Number (0 to 11)",
]
CAT_FEATURES = ["Processing condition"]
MIN_FE = 92.0


def load_dataset() -> tuple[pd.DataFrame, Path]:
    base_dir = Path(__file__).resolve().parent
    file_names = [
        "Steel database with labelled clusters.xlsx",
        "Steel_database_with_labelled_clusters.xlsx",
    ]
    filepath = next((base_dir / n for n in file_names if (base_dir / n).exists()), None)
    if filepath is None:
        raise FileNotFoundError(f"excel file wan not found: {base_dir}")

    xls = pd.ExcelFile(filepath)
    df = pd.read_excel(filepath, sheet_name=xls.sheet_names[0])
    print(f"Original dataset shape: {df.shape}")
    return df, base_dir


def clean_and_score_dataset(
    df: pd.DataFrame,
    base_dir: Path,
    filter_high_alloy: bool = False,
    filter_outliers: bool = False,
    save_csv: bool = True,
) -> pd.DataFrame:
    # 1) شناسایی ستون‌های کم‌اثر با میانگین قدرمطلق همبستگی پیرسون
    avail_metals = [m for m in METALS if m in df.columns]
    avail_targets = [t for t in TARGETS if t in df.columns]
    metal_effects = {
        m: np.mean([abs(df[m].corr(df[t], method="pearson")) for t in avail_targets])
        for m in avail_metals
    }
    least_impactful = sorted(metal_effects, key=metal_effects.get)[:3]

    na_cols = [c for c in df.columns if df[c].isna().all()]
    duplicate_cols = ["Cluster Number"] if "Cluster Number" in df.columns else []
    cols_to_drop = list(set(na_cols + duplicate_cols + least_impactful))

    cleaned = df.drop(columns=cols_to_drop, errors="ignore").copy()

    # 2) نرمال‌سازی رشته‌های خالی به NaN و تبدیل ستون‌های عددی
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].replace(r"^\s*$", np.nan, regex=True)

    numeric_candidates = list(dict.fromkeys(TARGETS + NUM_FEATURES))
    for col in numeric_candidates:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 3) حذف ردیف‌های دارای سلول خالی با dropna
    required_cols = [
        c for c in dict.fromkeys(TARGETS + NUM_FEATURES + CAT_FEATURES)
        if c in cleaned.columns
    ]
    before_dropna = len(cleaned)
    cleaned = cleaned.dropna(subset=required_cols).copy()
    dropped_na = before_dropna - len(cleaned)

    # 4) فیلترهای فیزیکی و اختیاری
    invalid_rows_mask = cleaned["Yield strength (MPa)"] > cleaned["(Ultimate) Tensile strength (MPa)"]
    removed_invalid = int(invalid_rows_mask.sum())

    high_alloy_mask = pd.Series(False, index=cleaned.index)
    if filter_high_alloy and "Fe" in cleaned.columns:
        high_alloy_mask = (cleaned["Fe"] < MIN_FE) & ~invalid_rows_mask
    removed_high_alloy = int(high_alloy_mask.sum())

    outlier_mask = pd.Series(False, index=cleaned.index)
    if filter_outliers:
        valid_base = cleaned.loc[~invalid_rows_mask & ~high_alloy_mask, TARGETS]
        if len(valid_base) > 0:
            q1, q3 = valid_base.quantile(0.25), valid_base.quantile(0.75)
            iqr = q3 - q1
            outside = (cleaned[TARGETS] < (q1 - 1.5 * iqr)) | (cleaned[TARGETS] > (q3 + 1.5 * iqr))
            outlier_mask = outside.any(axis=1) & ~invalid_rows_mask & ~high_alloy_mask
    removed_outliers = int(outlier_mask.sum())

    remove_mask = invalid_rows_mask | high_alloy_mask | outlier_mask
    cleaned = cleaned.loc[~remove_mask].reset_index(drop=True)

    # 5) ساخت امتیازهای ترکیبی
    scaler = MinMaxScaler()
    norm_targets = scaler.fit_transform(cleaned[TARGETS])
    weights = np.array([1 / 3, 1 / 3, 1 / 3])
    cleaned["Performance_Score"] = np.round((norm_targets @ weights) * 100, 4)
    cleaned["Performance_Score_Balanced"] = np.round(
        (np.prod(norm_targets + 1e-6, axis=1) ** (1 / 3)) * 100, 4
    )

    if save_csv:
        out_path = base_dir / "final_cleaned_steel_database.csv"
        cleaned.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

    print(f"Dropped columns: {sorted(cols_to_drop)}")
    print(f"Removed (empty/NaN rows via dropna): {dropped_na}")
    print(f"Removed (yield > tensile): {removed_invalid}")
    print(f"Removed (high-alloy, Fe < {MIN_FE}%): {removed_high_alloy}")
    print(f"Removed (IQR outliers): {removed_outliers}")
    print(f"Cleaned dataset shape: {cleaned.shape}")
    return cleaned


def show_best_samples(cleaned_df: pd.DataFrame) -> None:
    best_overall = cleaned_df.sort_values("Performance_Score", ascending=False).iloc[0]
    best_balanced = cleaned_df.sort_values("Performance_Score_Balanced", ascending=False).iloc[0]

    print("\n--- Best Overall Sample (Performance_Score) ---")
    print(best_overall[["Name", "Processing condition", *TARGETS, "Performance_Score"]])

    print("\n--- Best Balanced Sample (Performance_Score_Balanced) ---")
    print(best_balanced[["Name", "Processing condition", *TARGETS, "Performance_Score_Balanced"]])


def train_and_evaluate_rf(cleaned_df: pd.DataFrame) -> None:
    avail_num = [c for c in NUM_FEATURES if c in cleaned_df.columns]
    avail_cat = [c for c in CAT_FEATURES if c in cleaned_df.columns]

    model_df = cleaned_df[avail_num + avail_cat + ["Performance_Score_Balanced"]].dropna().reset_index(drop=True)
    X = model_df[avail_num + avail_cat]
    y = model_df["Performance_Score_Balanced"]

    strat_col = model_df["Cluster Number (0 to 11)"] if "Cluster Number (0 to 11)" in model_df.columns else None
    can_stratify = strat_col is not None and strat_col.value_counts().min() >= 2

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=strat_col if can_stratify else None,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), avail_num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", max_categories=50, sparse_output=False),
                avail_cat,
            ),
        ]
    )

    model = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n--- 80/20 Random Forest Evaluation ---")
    print(f"Train/Test size: {len(X_train)} / {len(X_test)}")
    print(f"Stratified split: {can_stratify}")
    print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")
    print(f"MAE:      {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"RMSE:     {root_mean_squared_error(y_test, y_pred):.4f}")


def suggest_qt_alloys(cleaned_df: pd.DataFrame, base_dir: Path) -> None:
    text = cleaned_df["Processing condition"].astype(str).str.lower()
    qt = cleaned_df[
        text.str.contains("quench")
        & text.str.contains("temper")
        & ~text.str.contains("carburiz|case depth")
    ].copy()

    q_text = qt["Processing condition"].astype(str).str.lower()
    temp = q_text.str.extract(r"(\d{3})\s*c(?:\s*\(\d+\s*f\))?\)?\s*temper")[0]
    temp = temp.fillna(
        q_text.str.extract(r"temper(?:ed)?\s*(?:at)?\s*\(?\s*(\d{3})\s*c\b")[0]
    )
    qt["Temper_C"] = pd.to_numeric(temp, errors="coerce")
    qt["Water_Quench"] = q_text.str.contains("water").astype(int)

    features = ELEMENTS + ["Temper_C", "Water_Quench"]
    qt = qt.dropna(subset=features + TARGETS).reset_index(drop=True)

    if len(qt) < 20:
        print("number of samples for Q&T is not enough")
        return

    Xq, Yq = qt[features], qt[TARGETS]
    groups = Xq.astype(str).agg("|".join, axis=1)
    n_splits = min(5, groups.nunique())
    if n_splits < 2:
        print("unique groups for GroupKFold is not enough")
        return

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": MultiOutputRegressor(GradientBoostingRegressor(random_state=42)),
    }

    scores = {}
    print(f"\n--- Q&T Model Comparison ({n_splits}-fold GroupKFold) ---")
    for name, est in candidates.items():
        pred = cross_val_predict(est, Xq, Yq, cv=GroupKFold(n_splits=n_splits), groups=groups)
        scores[name] = r2_score(Yq, pred)
        for i, t in enumerate(TARGETS):
            print(
                f"{name:18s} {t:35s} "
                f"R2={r2_score(Yq[t], pred[:, i]):.3f} "
                f"MAE={mean_absolute_error(Yq[t], pred[:, i]):.1f} "
                f"RMSE={root_mean_squared_error(Yq[t], pred[:, i]):.1f}"
            )

    best_name = max(scores, key=scores.get)
    best_model = candidates[best_name].fit(Xq, Yq)
    print(f"Selected model: {best_name}")

    rng = np.random.default_rng(42)
    n = 20000
    a, b = rng.integers(0, len(qt), n), rng.integers(0, len(qt), n)
    w = rng.uniform(0.2, 0.8, (n, 1))
    comp = w * qt[ELEMENTS].values[a] + (1 - w) * qt[ELEMENTS].values[b]

    new = pd.DataFrame(comp, columns=ELEMENTS).round(3)
    new["Temper_C"] = (rng.uniform(qt["Temper_C"].min(), qt["Temper_C"].max(), n) / 5).round() * 5
    new["Water_Quench"] = qt["Water_Quench"].values[a]
    new["Fe"] = (100 - new[ELEMENTS].sum(axis=1)).round(3)
    new = new[new["Fe"] >= MIN_FE].reset_index(drop=True)

    if len(new) == 0:
        print("no new sample with Fe >= 92%, is not remained.")
        return

    new[TARGETS] = best_model.predict(new[features])

    low, high = qt[TARGETS].min(), qt[TARGETS].max()
    d = ((new[TARGETS[0]] - low.iloc[0]) / (high.iloc[0] - low.iloc[0] + 1e-9)).clip(0, 1)
    s = ((new[TARGETS[1]] - low.iloc[1]) / (high.iloc[1] - low.iloc[1] + 1e-9)).clip(0, 1)
    new["Balance_Ratio"] = np.minimum(d, s) / np.maximum(d, s).replace(0, np.nan)
    new["Score"] = np.sqrt(d * s) * 100

    picked = []
    for idx in new.sort_values("Score", ascending=False).index:
        row = new.loc[idx]
        if all(
            abs(row["Temper_C"] - new.loc[j, "Temper_C"]) > 40
            or (row[ELEMENTS] - new.loc[j, elements_check := ELEMENTS]).abs().sum() > 0.8
            for j in picked
        ):
            picked.append(idx)
        if len(picked) == 5:
            break

    cols_out = [
        "C", "Mn", "Si", "Ni", "Cr", "Mo", "Co", "Cu", "Al", "Ti",
        "B", "N", "P", "S", "Fe", "Temper_C", "Water_Quench",
        *TARGETS, "Balance_Ratio", "Score",
    ]
    result = new.loc[picked, cols_out].round(3)
    out_file = base_dir / "suggested_alloys.csv"
    result.to_csv(out_file, index=False)
    print(f"\nSaved: {out_file}")
    print("--- Suggested alloys ---")
    print(result.T.to_string(header=False))

def main() -> None:
    raw_df, base_dir = load_dataset()
    cleaned_df: pd.DataFrame | None = None

    while True:
        print("\n================ Steel Project Menu ================")
        print("1. Clean dataset (dropna empty rows + physics check)")
        print("2. Strict cleaning (also filter Fe >= 92% & IQR outliers)")
        print("3. Show top samples (Overall & Balanced)")
        print("4. Train & evaluate Random Forest (80/20 split)")
        print("5. Compare Q&T models & suggest 5 new alloys")
        print("6. Run full pipeline (1 -> 3 -> 4 -> 5)")
        print("0. Exit")
        choice = input("Enter option number: ").strip()

        if choice == "0":
            print("Exiting.")
            break
        elif choice == "1":
            cleaned_df = clean_and_score_dataset(
                raw_df, base_dir, filter_high_alloy=False, filter_outliers=False
            )
        elif choice == "2":
            cleaned_df = clean_and_score_dataset(
                raw_df, base_dir, filter_high_alloy=True, filter_outliers=True
            )
        elif choice == "3":
            if cleaned_df is None:
                cleaned_df = clean_and_score_dataset(raw_df, base_dir)
            show_best_samples(cleaned_df)
        elif choice == "4":
            if cleaned_df is None:
                cleaned_df = clean_and_score_dataset(raw_df, base_dir)
            train_and_evaluate_rf(cleaned_df)
        elif choice == "5":
            if cleaned_df is None:
                cleaned_df = clean_and_score_dataset(raw_df, base_dir)
            suggest_qt_alloys(cleaned_df, base_dir)
        elif choice == "6":
            cleaned_df = clean_and_score_dataset(raw_df, base_dir)
            show_best_samples(cleaned_df)
            train_and_evaluate_rf(cleaned_df)
            suggest_qt_alloys(cleaned_df, base_dir)
        else:
            print("Invalid option. Enter a number from 0 to 6.")



if __name__ == "__main__":
    main()
