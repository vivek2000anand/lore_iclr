from lore.f.base import f
import torch


class LogisticTripletLoss(f):
    def __init__(self, triplets, margin):
        super().__init__()
        self.triplets = triplets.long()
        self.margin = margin

    def forward(self, embedding, eps=1e-3):
        X = embedding[self.triplets]
        anchor, positive, negative = X[:, 0, :], X[:, 1, :], X[:, 2, :]
        # Write this yourself (the functional one uses max(0, -) instead of log(1 + exp(-))
        dist_ap = torch.norm(anchor - positive, p=2, dim=1) + eps
        dist_an = torch.norm(anchor - negative, p=2, dim=1) + eps
        triplet_loss = dist_ap - dist_an + self.margin
        batch_loss = torch.log(1 + torch.exp(triplet_loss))
        return batch_loss.mean()
    
class VarianceRegularizer(torch.nn.Module):
    def __init__(self, gamma=1.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, embedding, eps=1e-4):
        # embedding: (N, d')
        mu = embedding.mean(dim=0)  # Mean per dimension (d',)
        centered = embedding - mu   # Centering
        var = centered.pow(2).mean(dim=0)       # Variance per dim (d',)
        std = torch.sqrt(var + eps)             # Standard deviation (d',)
        penalty = torch.relu(self.gamma - std)  # Penalize low std
        return penalty.mean()                   # Scalar regularizer

class VarianceRegularizedLogisticTripletLoss(f):
    def __init__(self, triplets, margin, gamma=1, eta=0.1):
        super().__init__()
        self.triplets = triplets.long()
        self.margin = margin
        self.gamma = gamma
        self.eta = eta

    def forward(self, embedding, eps=1e-3):
        X = embedding[self.triplets]
        anchor, positive, negative = X[:, 0, :], X[:, 1, :], X[:, 2, :]
        # Write this yourself (the functional one uses max(0, -) instead of log(1 + exp(-))
        dist_ap = torch.norm(anchor - positive, p=2, dim=1) + eps
        dist_an = torch.norm(anchor - negative, p=2, dim=1) + eps
        triplet_loss = dist_ap - dist_an + self.margin
        # Get the variance regularizer
        mu = embedding.mean(dim=0)  # Mean per dimension (d',)
        centered = embedding - mu   # Centering
        var = centered.pow(2).mean(dim=0)       # Variance per dim (d',)
        std = torch.sqrt(var + 1e-15)             # Standard deviation (d',)
        variance_penalty = torch.log(1 + torch.exp(self.gamma - std))
        batch_loss = torch.log(1 + torch.exp(triplet_loss))
        return batch_loss.mean() + self.eta * variance_penalty.mean()