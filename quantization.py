import torch
import torch.nn as nn
import math

class LSQQuantizer(nn.Module):
    def __init__(self, bit_width=8, is_activation=False):
        super().__init__()
        self.bit_width = bit_width
        self.is_activation = is_activation
        
        if self.is_activation:
            self.alpha = nn.Parameter(torch.tensor(1.0))
        self.step_size = nn.Parameter(torch.tensor(0.1))
        
    def set_bit_width(self, new_bit_width):
        # Called by the SensitivityController during online adjustment
        self.bit_width = new_bit_width
        
    def forward(self, x):
        if self.is_activation:
            x = torch.where(x > self.alpha, self.alpha, x)
            x = torch.where(x < 0, torch.tensor(0.0, device=x.device), x)
            
        Q = 2**self.bit_width - 1
        s = self.step_size
        
        x_int = torch.clamp(torch.round(x / s), 0, Q)
        x_quant = x_int * s
        
        return x + (x_quant - x).detach()

class MIQ_Schedule:
    def __init__(self, b_init=8, b_min=2, gamma=1.5, total_epochs=200):
        self.b_init = b_init
        self.b_min = b_min
        self.gamma = gamma
        self.total_epochs = total_epochs
        
    def get_current_bit_width(self, epoch):
        b = self.b_init * math.exp(-self.gamma * epoch / self.total_epochs)
        return max(self.b_min, int(b))