"""Isolation Forest and a simple GNN autoencoder (PyTorch Geometric) for anomaly scoring.
This file contains training & inference helpers.
"""
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
import torch
import torch.nn.functional as F


# GNN imports will be optional at runtime; wrapped in try/except
try:
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
torch_geometric_available = True
except Exception:
torch_geometric_available = False




class IsolationForestModel:
def __init__(self, **kwargs):
self.model = IsolationForest(**kwargs)


def fit(self, X):
self.model.fit(X)


def score(self, X):
# sklearn returns anomaly score; higher = less anomalous. We'll invert to get anomalyness
raw = self.model.score_samples(X)
return -raw # higher = more anomalous


def save(self, path):
joblib.dump(self.model, path)


def load(self, path):
self.model = joblib.load(path)




if torch_geometric_available:
class GCNEncoder(torch.nn.Module):
def __init__(self, in_channels, hidden=64, out_channels=16):
super().__init__()
self.conv1 = GCNConv(in_channels, hidden)
self.conv2 = GCNConv(hidden, out_channels)


def forward(self, x, edge_index):
x = self.conv1(x, edge_index)
x = F.relu(x)
x = self.conv2(x, edge_index)
return x


class GNNAutoencoder:
def __init__(self, in_channels, hidden=64, out_channels=16, device='cpu'):
self.device = torch.device(device)
self.enc = GCNEncoder(in_channels, hidden, out_channels).to(self.device)
# simple decoder via inner product


def fit(self, data: Data, epochs=50, lr=0.01):
self.enc.train()
optimizer = torch.optim.Adam(self.enc.parameters(), lr=lr)
x = data.x.to(self.device)
edge_index = data.edge_index.to(self.device)
# adjacency matrix for target
adj = torch.zeros((x.size(0), x.size(0)), device=self.device)
src = edge_index[0]
dst = edge_index[1]
adj[src, dst] = 1.0


for epoch in range(epochs):
optimizer.zero_grad()
z = self.enc(x, edge_index)
recon = torch.sigmoid(torch.matmul(z, z.t()))
loss = F.binary_cross_entropy(recon, adj)
loss.backward()
optimizer.step()