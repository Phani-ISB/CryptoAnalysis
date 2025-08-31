# model_pipeline.py
import pandas as pd
from pipeline import train_models, TRAIN_GNN
from tqdm import tqdm

# === Load your CSV ===
df = pd.read_csv("synthetic_transactions.csv")  # replace with your CSV file

# === Steps for tqdm ===
steps = ["Load Data", "Train Models", "Complete"]
with tqdm(total=len(steps), desc="Pipeline Progress", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:

    # Step 1: Load Data
    pbar.set_description("Step 1: Load Data")
    # CSV already loaded above
    pbar.update(1)

    # Step 2: Train Models
    pbar.set_description("Step 2: Train Models")
    iso_model, gnn_model, ensemble_scores = train_models(df)
    pbar.update(1)

    # Step 3: Complete
    pbar.set_description("Step 3: Complete")
    pbar.update(1)

# === Print summary ===
print("\n✅ Training complete. Models saved:")
print(" - isolation_forest.pkl")
print(" - scaler.pkl")
if TRAIN_GNN == 1:
    print(" - gnn_model.pth")
print(" - ensemble_scores.npy")
