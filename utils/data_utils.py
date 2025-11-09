import os
import glob
import pandas as pd

def load_and_merge_data(data_dir: str = "/opt/airflow/data"):
    """
    Load and merge user-level features and loan records into a single dataframe.
    Merges are many(loans)->one(user_features). Prevents accidental many-to-many.
    """
    # --- 0) Paths & existence checks ---
    click_path = os.path.join(data_dir, "feature_clickstream.csv")
    attr_path  = os.path.join(data_dir, "features_attributes.csv")
    fin_path   = os.path.join(data_dir, "features_financials.csv")
    loan_path  = os.path.join(data_dir, "lms_loan_daily.csv")

    for p in [click_path, attr_path, fin_path, loan_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")
    print(f"🔹 Loading data from: {data_dir}")

    loan  = pd.read_csv(loan_path)
    attr  = pd.read_csv(attr_path)
    fin   = pd.read_csv(fin_path)
    click = pd.read_csv(click_path)

# --- 1) Basic cleaning on each table (id existence) ---
    for name, df_obj in [("loan", loan), ("attr", attr), ("fin", fin), ("click", click)]:
        if "Customer_ID" not in df_obj.columns:
            raise KeyError(f"{name} missing 'Customer_ID'")
    if "loan_id" not in loan.columns:
        raise KeyError("loan file missing 'loan_id'")
        
    # --- 【修正】预处理：确保 click 表在 Customer_ID 上是唯一的 ---
    click_original_rows = len(click)
    # 解决 MergeError: Drop duplicates on the right-hand side (RHS) before merge
    click = click.drop_duplicates(subset=["Customer_ID"], keep="last") 
    print(f"Click data cleaned: {click_original_rows} rows reduced to {len(click)} unique Customer_IDs.")
    # ----------------------------------------------------------------------

    # --- 2) Merge (many loans -> one user feature), prevent many-to-many ---
    # 从 loan 开始，依次合并 attrs, fins, clicks。这里的 df 是累积的合并结果。
    df = loan.copy() # 最好使用 copy() 开始，确保不修改原始 loan DataFrame

    # 1. 合并 attr
    df = df.merge(attr, on="Customer_ID", how="left", validate="many_to_one", suffixes=("", "_attr"))
    # 2. 合并 fin
    df = df.merge(fin, on="Customer_ID", how="left", validate="many_to_one", suffixes=("", "_fin"))
    # 3. 合并 click (使用已去重/聚合的 click 表)
    df = df.merge(click, on="Customer_ID", how="left", validate="many_to_one", suffixes=("", "_click"))
    # ----------------------------------------------------------------------

    # --- 3) Cleaning ---
    df = df.dropna(subset=["Customer_ID"])
    df = df.drop_duplicates(subset=["loan_id"], keep="last")

    # --- 4) Persistence ---
    output_path = os.path.join(data_dir, "merged_features_for_train.csv")
    
    # 修正：只保留一个 print 语句
    print(f"Loaded merged dataset: {df.shape[0]} rows, {df.shape[1]} columns") 
    
    df.to_csv(output_path, index=False) 
    print(f"✅ Merged data saved to: {output_path}")
    
    return output_path

    # --- 3) Cleaning ---
    df = df.dropna(subset=["Customer_ID"])
    df = df.drop_duplicates(subset=["loan_id"], keep="last")

    print(f"Loaded merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    #return df

    # --- 4) Persistence  ---
    output_path = os.path.join(data_dir, "merged_features_for_train.csv")
    df.to_csv(output_path, index=False) 

    print(f"Merged data saved to: {output_path}")
    print(f"Loaded merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return output_path 