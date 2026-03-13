import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class Sequence(Dataset):
    """
    Dataset for creating sliding-window sequences from time-series data.
    """

    def __init__(self, data: pd.DataFrame, seq_len: int = 20, target: str = "rv_1d", use_target_lags: bool = True):
        self.data = data.values.astype("float32")
        self.seq_len = seq_len
        self.target = data.columns.get_loc(target)
        self.use_target_lags = use_target_lags

    def __len__(self):
        return len(self.data) - self.seq_len
    
    def __getitem__(self, index: int):
        if self.use_target_lags:
            X = self.data[index : index + self.seq_len, :]
        else:
            X = self.data[index : index + self.seq_len, :]
            X = np.delete(X, self.target, axis=1)
        y = self.data[index + self.seq_len, self.target]
        return torch.tensor(X), torch.tensor(y)

class RNNBase(nn.Module):
    """
    Base class for RNN-based models.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, device: str, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.fc = nn.Linear(hidden_size, 1)
        self.to(device)
        self.device = device
    
    def forward(self, X: torch.Tensor):
        raise NotImplementedError

    def fit(self, data: pd.DataFrame, seq_len: int, batch_size: int, epochs: int, lr: float, target: str = "rv_1d", use_target_lags: bool=True, **kwargs):
        dset = Sequence(data, seq_len, target, use_target_lags)
        optimizer = optim.AdamW(self.parameters(), lr=lr)
        criterion = nn.MSELoss()

        self.train()
        pbar = tqdm(range(epochs))
        for epoch in pbar:
            epoch_loss = 0
            for X, y in DataLoader(dset, batch_size=batch_size, shuffle=True):
                X, y = X.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                pred = self(X)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(X)
            if epoch % 10 == 0:
                pbar.set_postfix(epoch=f"{epoch+1}/{epochs}", loss=f"{epoch_loss/len(dset):.6f}")
        
    def export(self, path: str, seq_len: int = 20):
        self.eval()
        input_tensor = torch.rand((1, seq_len, self.input_size), dtype=torch.float32)
        self.cpu()
        torch.onnx.export(
            self, 
            input_tensor,
            path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
        )
        self.to(self.device)

    def count(self) -> int:
        return sum(p.numel() for p in self.parameters())
    
    def __repr__(self):
        base = super().__repr__()
        params = self.count()
        return f"{base}\nParameters Count: {params:,}"


class RNN(RNNBase):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, device: str, **kwargs):
        super().__init__(input_size, hidden_size, num_layers, device, **kwargs)
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True).to(device)
    
    def forward(self, X: torch.Tensor):
        out, _ = self.rnn(X)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)


class LSTM(RNNBase):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, device: str, **kwargs):
        super().__init__(input_size, hidden_size, num_layers, device, **kwargs)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True).to(device)
    
    def forward(self, X: torch.Tensor):
        out, _ = self.lstm(X)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)


class GRU(RNNBase):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, device: str, **kwargs):
        super().__init__(input_size, hidden_size, num_layers, device, **kwargs)
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True).to(device)
    
    def forward(self, X: torch.Tensor):
        out, _ = self.gru(X)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)