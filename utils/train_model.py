# utils/train_model.py
import os
import json
import joblib
from datetime import datetime

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Airflow variable（本地跑时用 env 兜底）
try:
    from airflow.models import Variable
    GET_VAR = lambda k, d=None: Variable.get(k, default_var=d)
except Exception:
    GET_VAR = lambda k, d=None: os.getenv(k, d)

def train_model(**context):
    # --------- 1) Config ----------
    # enable selection: 
    enable_selection = (GET_VAR("ENABLE_MODEL_SELECTION", "true").lower() == "true")

    model_type   = GET_VAR("MODEL_TYPE", "random_forest")  # logistic_regression / random_forest
    model_params = json.loads(GET_VAR("MODEL_PARAMS", "{}") or "{}")

    #data_path = GET_VAR("BASE_DATA_PATH", "/opt/airflow/data/features_financials.csv")
    data_path = GET_VAR("BASE_DATA_PATH", "/opt/airflow/data/merged_features_for_train.csv")
    out_dir   = GET_VAR("OUTPUT_DIR", "/opt/airflow/datamart")
    model_dir = os.path.join(out_dir, "model_bank")
    os.makedirs(model_dir, exist_ok=True)


# --------- 2) Data ----------
    df = pd.read_csv(data_path)

    # 1. 定义标签 y: 使用 'overdue_amt' 派生二元标签
    y = (df["overdue_amt"] > 0).astype(int)
    
    # 2. 初始排除列表（ID和目标列）
    COLUMNS_TO_DROP = ["overdue_amt", "loan_id", "Customer_ID", "snapshot_date", "loan_start_tenure"] 

    # 3. 初始特征集 X (注意：这里必须确保 X 已经排除了 'overdue_amt')
    X = df.drop(columns=COLUMNS_TO_DROP, errors='ignore') 

    # 4. 删除所有剩余的非数值列
    non_numeric_cols = X.select_dtypes(include=['object', 'datetime']).columns.tolist()

    if non_numeric_cols:
        print(f"Dropping non-numeric features: {non_numeric_cols}")
        X = X.drop(columns=non_numeric_cols)

    # 5. 【最终修正：处理缺失值 (NaN) 】
    # 找出 X 中包含 NaN 的索引
    nan_indices_X = X[X.isnull().any(axis=1)].index
    
    # 找出 y 中包含 NaN 的索引 (虽然 y 是 0/1，但以防万一)
    nan_indices_y = y[y.isnull()].index 
    
    # 结合所有需要删除的索引
    indices_to_drop = nan_indices_X.union(nan_indices_y)
    
    if len(indices_to_drop) > 0:
        print(f"Dropping {len(indices_to_drop)} rows with NaN values in X or y.")
        X = X.drop(indices_to_drop)
        y = y.drop(indices_to_drop)

    # 训练/测试集划分
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # df = pd.read_csv(data_path)
    # # define label: overdue if overdue_amt > 0
    # y = (df["overdue_amt"] > 0).astype(int)
    # X = df.drop(columns=["overdue_amt"])
    # #y  = df["loan_default"]
    # #X  = df.drop(columns=["loan_default"])
    # X_tr, X_te, y_tr, y_te = train_test_split(
    #     X, y, test_size=0.2, random_state=42, stratify=y
    # )

    # --------- 3) model registry ----------
    REGISTRY = {
        "logistic_regression": (LogisticRegression, {"max_iter": 1000}),  # solver 默认 lbfgs
        "random_forest":      (RandomForestClassifier, {"n_estimators": 300, "random_state": 42, "n_jobs": -1}),
    }

    def fit_and_eval(name, clf):
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        auc   = roc_auc_score(y_te, proba)
        return auc, clf

    # --------- 4) Model Training ----------
    if enable_selection:
        candidates = [
            ("logistic_regression", LogisticRegression(max_iter=1000)),
            ("random_forest", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
        ]
        best_name, best_auc, best_clf = None, -1.0, None
        results = []
        for name, clf in candidates:
            auc, clf_fitted = fit_and_eval(name, clf)
            results.append((name, auc))
            if auc > best_auc:
                best_name, best_auc, best_clf = name, auc, clf_fitted
        chosen_name, chosen_auc, chosen_model = best_name, best_auc, best_clf
        chosen_params = getattr(chosen_model, "get_params", lambda: {})()
    else:
        if model_type not in REGISTRY:
            raise ValueError(f"Unknown MODEL_TYPE: {model_type}")
        cls, defaults = REGISTRY[model_type]
        params = {**defaults, **model_params}
        model  = cls(**params)
        chosen_auc, chosen_model = fit_and_eval(model_type, model)
        chosen_name, chosen_params = model_type, params

    # --------- 5) persistence（timestamp + best） ----------
    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    versioned_path = os.path.join(model_dir, f"{chosen_name}_{stamp}.pkl")
    joblib.dump(chosen_model, versioned_path)

    # update best_model
    best_model_path = os.path.join(model_dir, "best_model.pkl")
    joblib.dump(chosen_model, best_model_path)

    meta = {
        "mode": "selection" if enable_selection else "single",
        "model_type": chosen_name,
        "params": chosen_params,
        "auc_valid": float(chosen_auc),
        "trained_at_utc": stamp,
        "features": list(X.columns),
        "data_path": data_path,
        "versioned_path": versioned_path,
        "best_model_path": best_model_path,
    }
    with open(os.path.join(model_dir, f"{chosen_name}_{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(model_dir, "best_model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    

    # --------- 6) log ----------
    if enable_selection:
        pretty = ", ".join([f"{n}: AUC={a:.4f}" for n,a in results])
        print(f"selection results → {pretty}")
    print(f"chosen={chosen_name} | AUC(valid)={chosen_auc:.4f} | saved={versioned_path} & best_model.pkl")
