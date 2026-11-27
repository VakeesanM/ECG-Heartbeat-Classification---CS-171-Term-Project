import torch
import torch.nn
from src.base import BaseModel

class GRU(BaseModel):
  def __init__(self, num_classes, num_layers=2, input_size=1):
    super(GRU, self).__init__()
    self.num_classes = num_classes
    self.num_layers = num_layers
    self.input_size = input_size

    self.gru = nn.GRU(input_size, hidden_size=128, num_layers=num_layers, batch_first=True)
    self.fc_1 = nn.Linear(128, 64)
    self.fc = nn.Linear(64, num_classes)

  def forward(self, x):
    x = x.unsqueeze(-1)
    batch_size = x.size(0)
    h_0 = torch.zeros(self.num_layers, batch_size, 128, dtype=x.dtype, device=x.device).requires_grad_()
    #print(x.shape)
    x, (_) = self.gru(x, (h_0))
    x = self.fc_1(x[:, -1, :])
    x = self.fc(x)

    return x

class RNN(BaseModel):
  def __init__(self, num_classes, num_layers=2, input_size=1):
    super(RNN, self).__init__()
    self.num_classes = num_classes
    self.num_layers = num_layers
    self.input_size = input_size

    self.rnn = nn.RNN(input_size, hidden_size=128, num_layers=num_layers, batch_first=True)
    self.fc_1 = nn.Linear(128, 64)
    self.fc = nn.Linear(64, num_classes)

  def forward(self, x):
    x = x.unsqueeze(-1)
    batch_size = x.size(0)
    h_0 = torch.zeros(self.num_layers, batch_size, 128, dtype=x.dtype, device=x.device).requires_grad_()
    x, _ = self.rnn(x, h_0)
    x = self.fc_1(x[:, -1, :])
    x = self.fc(x)

    return x

class Encoder(BaseModel):
    def __init__(self, seq_len=187, d_model=64, nhead=4, num_layers=3, num_classes=5):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_proj(x) + self.pos_emb
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.head(x)

