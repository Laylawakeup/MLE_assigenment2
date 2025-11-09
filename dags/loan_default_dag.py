from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import importlib.util

def _load_fn(mod_name, file_path, attr):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, attr)

# 直接从文件加载（不依赖 utils 包、不依赖 sys.path）
TRAIN_PATH    = "/opt/airflow/utils/train_model.py"
PRED_PATH     = "/opt/airflow/utils/predict_model.py"
MONITOR_PATH  = "/opt/airflow/utils/monitor_model.py"
RETENT_PATH   = "/opt/airflow/utils/retention.py"
DATA_UTILS_PATH = "/opt/airflow/utils/data_utils.py"

train_model   = _load_fn("train_model",   TRAIN_PATH,   "train_model")
predict_model = _load_fn("predict_model", PRED_PATH,    "predict_model")
monitor_model = _load_fn("monitor_model", MONITOR_PATH, "monitor_model")
keep_latest_n = _load_fn("retention",     RETENT_PATH,  "keep_latest_n")
load_data     = _load_fn("data_utils",    DATA_UTILS_PATH, "load_and_merge_data")

# ============ DAG configuration ============
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# DAG define
with DAG(
    dag_id='loan_default_dag',
    default_args=default_args,
    description='End-to-end ML pipeline for loan default prediction',
    schedule_interval='@daily',      # daily execution
    start_date=datetime(2025, 10, 1),
    catchup=False,                   
    tags=['ml', 'loan', 'pipeline'],
) as dag:
    #merge data
    task_merge_data = PythonOperator(
        task_id='merge_data',
        python_callable=load_data,  # 调用上面加载的 load_and_merge_data 函数
        op_kwargs={
            'data_dir': "/opt/airflow/data" # 传入数据目录，函数会从这里读取和写入文件
        },
    )
    # Model training
    task_train = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
    )

    # Model Selection
    task_predict = PythonOperator(
        task_id='predict_model',
        python_callable=predict_model,
    )

    # Moniter Performance
    task_monitor = PythonOperator(
        task_id='monitor_model',
        python_callable=monitor_model,
    )
    prune_models = PythonOperator(
    task_id="prune_model_bank",
    python_callable=lambda **kw: keep_latest_n("/opt/airflow/datamart/model_bank", n=1),
)



    # Execution order
    task_merge_data >> task_train >> prune_models >> task_predict >> task_monitor