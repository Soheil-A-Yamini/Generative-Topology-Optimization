from dataclasses import dataclass

@dataclass
class Config:
    device: str = 'cuda'
    lr_rate: float = 1e-3
    num_epochs: int = 10
    batch_size: int = 64
    num_workers: int = 2
    weight_decay: float = 0.0
    latent_dim: int = 20
    hidden_dim: int = 200
    save_dir: str = './outputs'
    save_interval: int = 5   # Save images every 5 epochs
    beta: float = 1.0        # For Beta-VAE experiments

    def to_dict(self):
        """
        easily log configs or pass them to loggers like Tensorboard.
        useage: config = Config()
        print(config.to_dict())
        """
        return self.__dict__ 
    @classmethod
    def from_dict(cls, from_dict):
        """
        add a from_dict()method to override configs easily from a file or a dictionary.

        cfg = Config.from_dict({"batch_size": 128, "lr_rate": 5e-4})
        """
        return cls(**from_dict)