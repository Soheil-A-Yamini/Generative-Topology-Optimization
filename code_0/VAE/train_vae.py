import torch
import torchvision.datasets as datasets
from tqdm import tqdm
from torch import nn, optim
from model_vae import VAE 
from torchvision import transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader

# Configration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
h_dim, z_dim = 200, 20
num_epochs = 10
batch_size = 32
lr_rate = 1e-4
 
root = r'D:\Soheil AI\data\MNIST'  

# dataset loading
tr_data = datasets.MNIST(root=root, train=True, download=True, transform=transforms.ToTensor())

train_loader = DataLoader(dataset=tr_data, batch_size=batch_size, shuffle=True)





# BCELoss
loss_fn = nn.BCELoss(reduction='sum')

# training 
for epoch in range(num_epochs):
    loop = tqdm(enumerate(train_loader))
    for i, (x, _) in loop:
        if i == 0 :
            # forward pass
            input_dim = x.shape[1] * x.shape[2] * x.shape[3] # what the hell? 
            model = VAE(input_dim, h_dim, z_dim).to(device)
            optimizer = optim.Adam(model.parameters(), lr=lr_rate)
        
        x = x.to(device).view(x.shape[0], input_dim)
        x_recon, mu, sigma = model(x)

        # compute loss 
        recons_loss = loss_fn(x_recon, x)
        kl_div = -0.5 * torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2))

        # Backpro. 
        loss = recons_loss + kl_div
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loop.set_postfix(loss=loss.item())
