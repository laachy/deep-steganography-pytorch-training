import torch
from torch import nn
from Utils.model_utils import str_to_activation, str_to_optimiser
from torchvision import transforms

from .steg import StegNetwork

class DeepSteganography(nn.Module):
    def __init__(self, prep_net, hiding_net, reveal_net, lr=1e-3, weight_decay=5e-4, optimiser=torch.optim.AdamW, beta=0.75):
        super().__init__()
        self.beta = beta

        self.prep_net = prep_net
        self.hiding_net = hiding_net
        self.reveal_net = reveal_net

        self.loss_fn = nn.MSELoss()

        self.lr = lr
        self.weight_decay = weight_decay
        self.optimiser = optimiser

    def forward(self, secrets, covers):
        prepared_secret = self.prep_net(secrets)

        combined = torch.cat([prepared_secret, covers], dim=1)
        container = self.hiding_net(combined)

        revealed_secret = self.reveal_net(container)

        return container, revealed_secret

    def loss(self, secret, cover, container, revealed):
        cover_loss = self.loss_fn(container, cover)
        secret_loss = self.loss_fn(revealed, secret)

        total_loss = cover_loss + self.beta * secret_loss
        
        return {
            "total": total_loss, 
            "cover": cover_loss, 
            "secret": secret_loss
        }

    def configure_optimisers(self):
        return self.optimiser(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    @classmethod
    def transforms(cls):
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    
    @classmethod
    def build_for_experiment(cls, trial = None):
        if not trial:
            batch_size = 16
            return cls(
                StegNetwork(3, 150),
                StegNetwork(153, 3),
                StegNetwork(3, 3),
            ), batch_size

        batch_size = trial.suggest_categorical("batch_size", [4, 8, 16])
        lr = trial.suggest_float("lr", 1e-6, 1e-3, log=True)
        weight_decay  = trial.suggest_float("weight_decay", 1e-8, 1e-2, log=True)
        optimiser = str_to_optimiser(trial.suggest_categorical("optimiser", ["Adam", "AdamW", "SGD"]))

        prep_net = StegNetwork.build_for_experiment(in_channels=3, out_channels='auto', network_name='prep', trial=trial)
        prep_out_channels = prep_net.out_channels

        hiding_net = StegNetwork.build_for_experiment(in_channels=prep_out_channels + 3, out_channels=3, network_name='hiding', trial=trial)

        reveal_net = StegNetwork.build_for_experiment(in_channels=3, out_channels=3, network_name='reveal', trial=trial)

        return cls(prep_net, hiding_net, reveal_net, lr, weight_decay, optimiser), batch_size