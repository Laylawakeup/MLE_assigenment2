import os
import glob

def keep_latest_n(model_dir: str, n: int = 1):
    """
    Keep only the latest N versioned model artefacts; preserve best_model.*.
    """
    if not os.path.isdir(model_dir):
        print(f"Model dir not found: {model_dir}")
        return

    pkl_files = [f for f in glob.glob(os.path.join(model_dir, "*.pkl"))
                 if os.path.basename(f) != "best_model.pkl"]
    json_files = [f for f in glob.glob(os.path.join(model_dir, "*.json"))
                  if os.path.basename(f) != "best_model_meta.json"]

    pkl_files.sort(key=os.path.getmtime, reverse=True)
    json_files.sort(key=os.path.getmtime, reverse=True)

    removed = []
    for f in pkl_files[n:]:
        try:
            os.remove(f)
            removed.append(os.path.basename(f))
        except OSError:
            pass
    for f in json_files[n:]:
        try:
            os.remove(f)
            removed.append(os.path.basename(f))
        except OSError:
            pass

    if removed:
        print(f"Pruned {len(removed)} old artefacts: {removed[:5]}{' ...' if len(removed)>5 else ''}")
    else:
        print("Nothing to prune.")
