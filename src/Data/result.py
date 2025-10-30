from torchmetrics.functional import accuracy, confusion_matrix
from torchmetrics.functional.classification import multiclass_average_precision
import torch
from typing import Literal

class SteganographyResult:
    def __init__(self, name: Literal["train", "val", "test"], size: int):
        self.name = name
        self.n = size

        self.running_total_loss = 0.0
        self.running_cover_loss = 0.0
        self.running_secret_loss = 0.0

        self.secrets = []
        self.covers = []
        self.containers = []
        self.revealeds = []

    # update epoch metrics at the end of the batch
    def update_batch(self, loss, input):
        self.running_total_loss += loss['total']
        self.running_cover_loss += loss['cover']
        self.running_secret_loss += loss['secret']

        secrets, covers, containers, revealeds = input
        self.secrets.append(secrets)
        self.covers.append(covers)
        self.containers.append(containers)
        self.revealeds.append(revealeds)

    def compute_train(self):
        out = {
            "loss": self.running_total_loss / self.n,
            "cover_loss": self.running_cover_loss / self.n,
            "secret_loss": self.running_secret_loss / self.n,
        }

        return out


        
    