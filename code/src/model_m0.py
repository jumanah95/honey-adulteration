"""M0: shallow 1D-CNN baseline (same as the pilot and Figure 3 of the report).

input (128 bands) -> Conv1d (20 kernels, size 15) + tanh -> MaxPool1d (3)
-> FC (64) + tanh -> FC (2 logits)
20 kernels and kernel size ceil(128/9) = 15 follow Hu et al. (2015); pool size 3 and 64 hidden units are pilot settings.
"""
import torch
import torch.nn as nn

N_BANDS = 128
N_KERNELS = 20
KERNEL_SIZE = 15
POOL_SIZE = 3
HIDDEN = 64


class CNN1D(nn.Module):
    def __init__(self, n_bands=N_BANDS, n_classes=2):
        super().__init__()
        self.conv = nn.Conv1d(1, N_KERNELS, kernel_size=KERNEL_SIZE)
        self.pool = nn.MaxPool1d(POOL_SIZE)
        self.flat_len = N_KERNELS * ((n_bands - KERNEL_SIZE + 1) // POOL_SIZE)
        self.fc = nn.Linear(self.flat_len, HIDDEN)
        self.out = nn.Linear(HIDDEN, n_classes)

    def forward(self, x):            # x: (batch, 128)
        x = torch.tanh(self.conv(x.unsqueeze(1)))
        x = self.pool(x).flatten(1)
        x = torch.tanh(self.fc(x))
        return self.out(x)           # logits


def macs_without_bias(n_bands=N_BANDS):
    """Weight multiply-accumulates only (bias additions not counted)."""
    conv_len = n_bands - KERNEL_SIZE + 1
    flat = N_KERNELS * (conv_len // POOL_SIZE)
    return conv_len * N_KERNELS * KERNEL_SIZE + flat * HIDDEN + HIDDEN * 2
