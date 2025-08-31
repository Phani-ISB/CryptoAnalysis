# pipeline.py
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# ======================
# HYPERPARAMETERS
# ======================
TRAIN_GNN = 1           # 1 = train GNN, 0 = skip GNN (fast)
ISO_N_ESTIMATORS = 100
ISO_CONTAMINATION = 0.01
GNN_HIDDEN_DIM = 32
GNN_EPOCHS = 5
GNN_LR = 0.01
ENSEMBLE_ALPHA = 0.5
FEATURE_COLUMNS = [
    "ValueTransferred", "TransactionFee", "NumInputs", "NumOutputs",
    "BalanceBefore", "BalanceAfter", "AvgTxSize", "TimeDeltaFromPrevTx"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# Feature Engineering
# ======================
def prepare_features(df):
    df = df.copy()
    df['FeeRatio'] = df['TransactionFee'] / df['ValueTransferred'].replace(0, np.nan)
    df['LogValue'] = np.log1p(df['ValueTransferred'])
    df['InOutRatio'] = df['NumInputs'] / df['NumOutputs'].replace(0,1)
    df['LargeTxFlag'] = (df['ValueTransferred'] > df['ValueTransferred'].quantile(0.99)).astype(int)
    df['ManyIO'] = ((df['NumInputs'] + df['NumOutputs']) > 6).astype(int)
    df.fillna(0, inplace=True)
    
    features = FEATURE_COLUMNS + ["FeeRatio", "LogValue", "InOutRatio", "LargeTxFlag", "ManyIO"]
    return df, df[features]

# ======================
# GCN Model
# ======================
class GCN(torch.nn.Module):
    def __init__(self, num_features, hidden_dim=GNN_HIDDEN_DIM):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, 2)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

# ======================
# Train Models
# ======================
def train_models(df):
    df, X = prepare_features(df)

    # ----------------------
    # Isolation Forest
    # ----------------------
    print("Step 1/3: Training Isolation Forest...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    iso = IsolationForest(
        n_estimators=ISO_N_ESTIMATORS,
        contamination=ISO_CONTAMINATION,
        random_state=42
    )
    
    # Fit with tqdm
    for _ in tqdm(range(ISO_N_ESTIMATORS), desc="Isolation Forest Trees"):
        iso.fit(X_scaled)
    
    joblib.dump(iso, "isolation_forest.pkl")
    joblib.dump(scaler, "scaler.pkl")
    
    if_scores = -iso.decision_function(X_scaled)
    if_scores = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min())

    # ----------------------
    # Node-level GNN features
    # ----------------------
    df_from = df[["FromAddress"] + FEATURE_COLUMNS].rename(columns={"FromAddress": "Address"})
    df_to   = df[["ToAddress"] + FEATURE_COLUMNS].rename(columns={"ToAddress": "Address"})
    df_nodes = pd.concat([df_from, df_to], axis=0, ignore_index=True)
    node_features_df = df_nodes.groupby("Address").mean()
    unique_addresses = node_features_df.index.to_list()
    x_tensor = torch.tensor(node_features_df.values, dtype=torch.float, device=DEVICE)

    # Edge index
    addr_to_id = {addr: idx for idx, addr in enumerate(unique_addresses)}
    edge_index_np = np.empty((2, len(df)), dtype=np.int64)
    edge_index_np[0] = df["FromAddress"].map(addr_to_id).values
    edge_index_np[1] = df["ToAddress"].map(addr_to_id).values
    edge_index = torch.tensor(edge_index_np, dtype=torch.long, device=DEVICE)
    data = Data(x=x_tensor, edge_index=edge_index)

    # ----------------------
    # GNN Training (optional)
    # ----------------------
    gnn_model = None
    if TRAIN_GNN == 1:
        print("Step 2/3: Training GNN...")
        gnn_model = GCN(num_features=x_tensor.shape[1], hidden_dim=GNN_HIDDEN_DIM).to(DEVICE)
        optimizer = torch.optim.Adam(gnn_model.parameters(), lr=GNN_LR)
        gnn_model.train()

        labels = (if_scores > np.percentile(if_scores, 99)).astype(int)
        node_labels = []
        for addr in unique_addresses:
            mask = (df["FromAddress"] == addr) | (df["ToAddress"] == addr)
            node_labels.append(labels[mask].max())
        y = torch.tensor(node_labels, dtype=torch.long, device=DEVICE)

        for epoch in tqdm(range(GNN_EPOCHS), desc="GNN Epochs"):
            optimizer.zero_grad()
            out = gnn_model(data)
            loss = F.nll_loss(out, y)
            loss.backward()
            optimizer.step()

        torch.save(gnn_model.state_dict(), "gnn_model.pth")

        # Map GNN node scores back to transactions
        gnn_model.eval()
        with torch.no_grad():
            gnn_out = gnn_model(data)
            gnn_probs = torch.exp(gnn_out)[:,1].cpu().numpy()

        gnn_probs_txn = np.zeros(len(df))
        for i, row in enumerate(df.itertuples()):
            from_idx = addr_to_id[row.FromAddress]
            to_idx = addr_to_id[row.ToAddress]
            gnn_probs_txn[i] = max(gnn_probs[from_idx], gnn_probs[to_idx])
    else:
        gnn_probs_txn = np.zeros(len(df))

    # ----------------------
    # Ensemble Scores
    # ----------------------
    print("Step 3/3: Computing Ensemble Scores...")
    ensemble_scores = ENSEMBLE_ALPHA * if_scores + (1 - ENSEMBLE_ALPHA) * gnn_probs_txn
    np.save("ensemble_scores.npy", ensemble_scores)

    print("✅ Models trained and saved:")
    print(" - isolation_forest.pkl")
    print(" - scaler.pkl")
    if TRAIN_GNN == 1:
        print(" - gnn_model.pth")
    print(" - ensemble_scores.npy")

    return iso, gnn_model, ensemble_scores
