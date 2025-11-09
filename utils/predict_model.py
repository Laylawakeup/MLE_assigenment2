# utils/predict_model.py
import os
import joblib
import pandas as pd
from datetime import datetime
import numpy as np # 需要导入 numpy 用于判断 nan

def predict_model(**context):
    """
    Load best model and generate daily predictions.
    
    This function reads the merged data, prepares features identical to training,
    loads the best model, generates predictions, and saves the result.
    """
    # --------- 1) Path & Config ---------
    
    # 路径配置：读取上游 merge_data 任务保存的合并文件
    base_data_dir = os.getenv("BASE_DATA_PATH", "/opt/airflow/data")
    data_path = os.path.join(base_data_dir, "merged_features_for_train.csv")
    
    out_dir   = os.getenv("OUTPUT_DIR", "/opt/airflow/datamart")
    model_dir = os.path.join(out_dir, "model_bank")
    pred_dir  = os.path.join(out_dir, "gold", "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    # --------- 2) Load Model ---------
    best_model_path = os.path.join(model_dir, "best_model.pkl")
    if not os.path.exists(best_model_path):
        raise FileNotFoundError(f"Best model not found at {best_model_path}")
    
    print(f"Loading model from: {best_model_path}")
    model = joblib.load(best_model_path)

    # --------- 3) Data Load & Feature Prep (MUST be identical to train_model.py) ---------
    
    # 直接读取合并后的文件
    df = pd.read_csv(data_path) 
    
    # 1. 初始排除列表（ID和非特征列）：与 train_model.py 保持一致
    COLUMNS_TO_DROP = ["overdue_amt", "loan_id", "Customer_ID", "snapshot_date", "loan_start_tenure"] 

    # 2. 初始特征集 X
    X = df.drop(columns=COLUMNS_TO_DROP, errors='ignore')

    # 3. 同步清理：删除所有非数值列，以匹配训练时的特征集
    non_numeric_cols = X.select_dtypes(include=['object', 'datetime']).columns.tolist()

    if non_numeric_cols:
        print(f"Dropping {len(non_numeric_cols)} non-numeric features to match training schema.")
        X = X.drop(columns=non_numeric_cols)

    # 4. 同步清理：处理缺失值 (NaN) - 必须删除含有 NaN 的行以匹配训练时的 X
    
    # 找出 X 中有 NaN 的索引
    nan_indices_X = X[X.isnull().any(axis=1)].index

    # 同步清理：删除含有 NaN 的行
    if len(nan_indices_X) > 0:
        print(f"Dropping {len(nan_indices_X)} rows with NaN values for prediction consistency.")
        # 必须同步删除原始 df 中的行，以确保预测结果赋值时索引对齐
        X = X.drop(nan_indices_X)
        df = df.drop(nan_indices_X) 
    
    
    # --------- 4) Predict & Save ---------
    
    # 预测：现在 X 的列和行都与训练时匹配
    df["pred_score"] = model.predict_proba(X)[:, 1]
    df["pred_label"] = (df["pred_score"] >= 0.5).astype(int)
    df["prediction_time"] = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")

    # 保存结果
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    out_path = os.path.join(pred_dir, f"preds_{timestamp}.csv")
    df.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path}, shape={df.shape}")