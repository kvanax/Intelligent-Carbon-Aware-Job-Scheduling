import torch
from torch import nn

class SequenceRegressor(nn.Module):
    def __init__(self, input_size=6, hidden_size=32, model_type="lstm"):
        super().__init__()
        kind = model_type.lower()
        if kind not in {"lstm", "gru"}:
            raise ValueError("model_type must be 'lstm' or 'gru'")
        layer = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = layer(input_size, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :]).squeeze(-1)
