import torch
from torch import nn

# input_dim -> hidden_dim -> mean, std -> parametrization trick ->decoer -> output_img
class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=200, z_dim=20):
        super().__init__()
         
        # Encoder
        self.img_to_hidden = nn.Linear(input_dim, hidden_dim) 
        self.hidden_to_mu = nn.Linear(hidden_dim, z_dim)
        self.hidden_to_sigma = nn.Linear(hidden_dim, z_dim)

        # Decoder 
        self.z_to_hidden = nn.Linear(z_dim, hidden_dim)
        self.hidden_to_img = nn.Linear(hidden_dim, input_dim) 

        self.relu = nn.ReLU()

    # Encoder
    def encode(self, x):
        # q_phi(z|x)
        h = self.relu(self.img_to_hidden(x))
        mu, sigma = self.hidden_to_mu(h), self.hidden_to_sigma(h)
        return mu, sigma

    def decode(self, z):
        # p_theta(x|z)
        h = self.relu(self.z_to_hidden(z))
        return torch.sigmoid(self.hidden_to_img(h)) # sigmoid for normalizing(between 0 & 1)
    
    def forward(self, x): # put all together
        mu, sigma = self.encode(x)
        epsilon = torch.rand_like(sigma)
        z_reparamet = mu + sigma * epsilon # element wise multiplication
        x_reconstructed = self.decode(z_reparamet)
        return x_reconstructed, mu, sigma # mu & sigma for loss function. 
    
if __name__ == '__main__':
    x = torch.randn(4, 28*28) # batch_size, h by w
    vae = VAE(input_dim=784)
    x_recon, muu, sigmaa = vae(x)
    print(x_recon.shape)
    # print(vae(x.shape))
    print(muu.shape)
    print(sigmaa.shape)
