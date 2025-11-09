import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from datetime import datetime

def monitor_model(**context):
    """
    Monitor model performance drift and save daily metrics.
    """
    out_dir = os.getenv("OUTPUT_DIR", "/opt/airflow/datamart")
    pred_dir = os.path.join(out_dir, "gold", "predictions")
    monitor_dir = os.path.join(out_dir, "gold", "monitor")
    os.makedirs(monitor_dir, exist_ok=True)

    # 找最近的预测结果
    preds = sorted([f for f in os.listdir(pred_dir) if f.startswith("preds_") and f.endswith(".csv")])
    if not preds:
        print("No prediction files found, skip monitoring.")
        return

    latest_pred_path = os.path.join(pred_dir, preds[-1])
    df = pd.read_csv(latest_pred_path)
    metrics = {"file": preds[-1], "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")}

    # 如果包含真实标签，则计算 AUC
    if "overdue_amt" in df.columns:
        try:
            # 重新派生真实标签 y_true
            y_true = (df["overdue_amt"] > 0).astype(int) 
            
            # 计算 AUC
            auc = roc_auc_score(y_true, df["pred_score"]) # <--- 使用派生的 y_true
            
            metrics["AUC"] = float(auc)
            print(f"AUC(valid) = {auc:.4f}")
        except Exception:
            metrics["AUC"] = np.nan
            print("AUC could not be computed (Data or score issue).")
    else:
        # 如果连 overdue_amt 都没有，则无法计算 AUC
        metrics["AUC"] = np.nan
        print("Cannot compute AUC, 'overdue_amt' (True Label source) missing in prediction file.")

    # 计算预测分布的简单统计
    metrics["mean_score"] = float(df["pred_score"].mean())
    metrics["std_score"] = float(df["pred_score"].std())
    metrics["positive_rate"] = float(df["pred_label"].mean())

    # 保存监控记录
    monitor_path = os.path.join(monitor_dir, "monitor_log.csv")
    if not os.path.exists(monitor_path):
        pd.DataFrame([metrics]).to_csv(monitor_path, index=False)
    else:
        old = pd.read_csv(monitor_path)
        pd.concat([old, pd.DataFrame([metrics])], ignore_index=True).to_csv(monitor_path, index=False)

    print(f"Monitor log updated: {monitor_path}")
