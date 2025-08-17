import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
import os
from model_vae import VAE
from config import Config

def get_dataloader(config):
    transform = transforms.ToTensor()
    dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    return dataloader

def loss_function(x_recon, x, mu, sigma, config):
    # Reconstruction loss
    recon_loss_fn = nn.BCELoss(reduction='sum')
    recon_loss = recon_loss_fn(x_recon, x)

    # KL-Divergence loss
    kl_divergence = -0.5 * torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2))
    
    # total loss
    total_loss = recon_loss + config.beta * kl_divergence
    return total_loss

def train_one_epoch(model, dataloader, optimizer, config):
    
    model.train()
    total_loss = 0
    loop = tqdm(enumerate(dataloader), total=len(dataloader), leave=False)
    for index, (x, _) in loop:
        x = x.to(config.device)
        x = x.view(x.size[-1], 0) # flatten
        x_recon, mu, sigma = model(x)
        loss = loss_function(x_recon, x, mu, sigma, config)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        loop.set_prefix(loss=loss.item())

    avg_loss = total_loss / len(dataloader.dataset) # ? 
    return avg_loss

def save_reconstructions(model, sample_batch, epoch, config):
    model.eval()
    with torch.no_grad():
        x = sample_batch.to(config.device)
        x = x.view(x.size(0), -1)
        x_recon, _, _ = model(x)
        x_recon = x_recon.view(-1, 1, 28, 28)

        save_path = f"{config.save_dir}/recon_epoch_{epoch}.png"
        save_image(x_recon, save_path, nrow=8, normalize=True)


def main():
    # 1- load cofiguration 
    config = Config()

    # 2- outpt dir
    os.makedirs(config.save_dir, exist_ok=True)

    # 3- Load data
    train_loader = get_dataloader(config)

    # 4- initialize model 
    model = VAE(input_dim=28*28, hidden_dim=config.hidden_dim, z_dim=config.latent_dim).to(config.device)

    # 5- initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=config.lr_rate, weight_decay=config.weight_dacay) # config.weight_decay-> check what will be?

    # 6. Sample a batch for reconstruction visualization
    sample_batch, _ = next(iter(train_loader))
    
    # 7. Training loop
    for epoch in range(1, config.num_epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, config)
        print(f"Epoch [{epoch}/{config.num_epochs}] - Avg Loss: {avg_loss:.2f}")
        
        # Save reconstructions every 'save_interval' epochs
        if epoch % config.save_interval == 0 or epoch == config.num_epochs:
            save_reconstructions(model, sample_batch, epoch, config)


if __name__ == '__main__':
    main()
