import torch
from torch import nn, optim

# input -> encoder -> mu+sigma*epsilon-> decoder -> reconstructed output
class VAe(nn.Module):
    def __init__(self, input_dim, hidden_dim, z_dim): # output -> z
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        
        # Encoder 
        self.input_to_hidden = nn.Linear(in_features=input_dim, out_features=hidden_dim)
        self.hidden_to_mu = nn.Linear(in_features=hidden_dim, out_features=z_dim)
        self.hidden_to_sigma = nn.Linear(in_features=hidden_dim, out_features=z_dim)

        # Decoder
        self.z_to_hiden = nn.Linear(z_dim, hidden_dim)
        self.hidden_to_img = nn.Linear(hidden_dim, input_dim)

        # activation 
        self.relu = nn.ReLU()
    # Encoder
    def encoder(self, x):
        h = self.relu(self.input_to_hidden(x))
        mu, sigma = self.hidden_to_mu(h), self.hidden_to_sigma(h)
        return mu, sigma

    def decoder(self, z):
        h = self.relu(self.z_to_hiden(z))
        return torch.sigmoid(self.hidden_to_img(h))

    # Put all togther
    def forward(self, x):
        mu, sigma = self.encoder(x)
        epsilon = torch.rand_like(sigma)
        z_reparametr = mu + sigma * epsilon
        x_reconstructed = self.decoder(z_reparametr)
        return x_reconstructed, mu, sigma
    
if __name__ == '__main__':
    x = torch.rand(4, 28*28) # batch_size, h*w
    vae_model = VAe(input_dim=28*28, hidden_dim=30, z_dim=5)

    x_recon, mu, sigma = vae_model(x)
    print(f"shape x: {x.shape}")
    print(f"shape x_recons: {x_recon.shape}")
    print(f"shape mu: {mu.shape}")
    print(f"shape sigma: {sigma.shape}")

print(25088/896)
