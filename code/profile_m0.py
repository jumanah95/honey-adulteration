"""Profiles M0: parameters and MACs per layer with torchinfo.
Run on Colab:  !pip install torchinfo   then   !python profile_m0.py
Expected: 49,154 parameters and 82,968 MACs (torchinfo calls MACs "Mult-Adds")."""
import torch
import torch.nn as nn
from torchinfo import summary


class CNN1D(nn.Module):  # same as M0 in the pilot (src/model_m0.py)
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 20, kernel_size=15)  # 128 -> 114
        self.pool = nn.MaxPool1d(3)                    # 114 -> 38
        self.fc = nn.Linear(20 * 38, 64)
        self.out = nn.Linear(64, 2)

    def forward(self, x):                              # x: (batch, 128)
        x = torch.tanh(self.conv(x.unsqueeze(1)))
        x = self.pool(x).flatten(1)
        x = torch.tanh(self.fc(x))
        return self.out(x)


model = CNN1D()
summary(model, input_size=(1, 128), col_names=("input_size", "output_size", "num_params", "mult_adds"))
print("Parameters (PyTorch count):", sum(p.numel() for p in model.parameters()))
