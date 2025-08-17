import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
print(torch.version.cuda)

class Copling(nn.Module):
    """a class to handle forward & inverse for a RealNVP model"""
    def __init__(self, mask):
        super().__init__()

        self.mask = mask

        self.s_net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2), nn.Tanh())
        self.t_net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        x_mask = self.mask
        x1, x2 = (x_mask * self.mask) + (1 - self.mask), (x_mask * self.mask) + (1 - self.mask)
        t = self.s_net(x1)
        s = self.t_net(x1)
        z2 = x2 + t * torch.exp(s)
        z = torch.cat([x1, z2], dim=1)
        log_det = s.sum(dim=1)
        return z, log_det
    
mo = Copling(mask=torch.tensor([1, 0]))
input_x = torch.tensor([6, 2])
out = mo.forward(x=input_x)
print(out)