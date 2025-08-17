
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# Generate 2D "cross" shaped data
def generate_cross_data(n=2000):
    x = torch.zeros(n, 2)
    idx = torch.randperm(n)[:n//2]
    x[idx, 0] = torch.randn(n//2) * 0.1
    x[idx, 1] = torch.randn(n//2)
    idx = torch.randperm(n)[:n//2]
    x[idx, 0] = torch.randn(n//2)
    x[idx, 1] = torch.randn(n//2) * 0.1
    return x

# Affine Coupling Layer
class AffineCoupling(nn.Module):
    def __init__(self, dim, mask):
        super().__init__()
        self.mask = mask
        input_dim = int(mask.sum().item())
        self.scale_net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, dim - input_dim),
            nn.Tanh()
        )
        self.translate_net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, dim - input_dim)
        )

    def forward(self, x):
        x_masked = x * self.mask
        x_cond = x_masked[:, self.mask.bool()]
        s = self.scale_net(x_cond)
        t = self.translate_net(x_cond)
        y = x.clone()
        y[:, ~self.mask.bool()] = x[:, ~self.mask.bool()] * torch.exp(s) + t
        log_det_jacobian = s.sum(dim=1)
        return y, log_det_jacobian

    def inverse(self, y):
        y_masked = y * self.mask
        y_cond = y_masked[:, self.mask.bool()]
        s = self.scale_net(y_cond)
        t = self.translate_net(y_cond)
        x = y.clone()
        x[:, ~self.mask.bool()] = (y[:, ~self.mask.bool()] - t) * torch.exp(-s)
        return x

# RealNVP model
class RealNVP(nn.Module):
    def __init__(self, dim=2, n_layers=4):
        super().__init__()
        self.dim = dim
        masks = [torch.tensor([i % 2, (i+1) % 2], dtype=torch.float32) for i in range(n_layers)]
        self.layers = nn.ModuleList([AffineCoupling(dim, mask) for mask in masks])

    def forward(self, x):
        log_det = torch.zeros(x.size(0))
        for layer in self.layers:
            x, ldj = layer(x)
            log_det += ldj
        return x, log_det

    def inverse(self, z):
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z

# Training and visualization
data = generate_cross_data()
dataset = TensorDataset(data)
loader = DataLoader(dataset, batch_size=128, shuffle=True)
model = RealNVP(dim=2, n_layers=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5):
    for (x,) in loader:
        z, log_det = model(x)
        log_pz = -0.5 * z.pow(2).sum(dim=1) - model.dim * 0.5 * torch.log(torch.tensor(2 * torch.pi))
        loss = -(log_pz + log_det).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Sample and visualize
with torch.no_grad():
    z = torch.randn(1000, 2)
    samples = model.inverse(z)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Cross Data")
plt.scatter(data[:, 0], data[:, 1], s=2, alpha=0.5)
plt.axis("equal")
plt.subplot(1, 2, 2)
plt.title("Generated Samples from Flow")
plt.scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.5, color='red')
plt.axis("equal")
plt.tight_layout()
plt.show()
