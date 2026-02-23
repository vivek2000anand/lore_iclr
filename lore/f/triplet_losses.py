"""Implementation of triplet loss functions for the LORE framework."""

import torch
from lore.f.base import f


class LogisticTripletLoss(f):
    """Logistic Triplet Loss function.
    
    This class computes the logistic triplet loss for a given set of triplets.
    """

    def __init__(self, triplets: torch.Tensor, margin: float) -> None:
        """Initializes the LogisticTripletLoss instance.

        Args:
            triplets (torch.Tensor): A tensor of shape (N, 3) containing the triplet indices.
            margin (float): The margin value for the triplet loss.
        """
        super().__init__()
        self.triplets = triplets.long()
        self.margin = margin

    def forward(self, embedding: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """Computes the forward pass for the logistic triplet loss.

        Args:
            embedding (torch.Tensor): The embedding tensor of shape (n_objects, n_dimensions).
            eps (float, optional): A small scalar added for numerical stability. Defaults to 1e-3.

        Returns:
            torch.Tensor: The mean logistic triplet loss over all provided triplets.
        """
        # Extract embeddings for anchors, positives, and negatives
        X = embedding[self.triplets]
        anchor, positive, negative = X[:, 0, :], X[:, 1, :], X[:, 2, :]
        
        # Calculate distances
        dist_ap = torch.norm(anchor - positive, p=2, dim=1) + eps
        dist_an = torch.norm(anchor - negative, p=2, dim=1) + eps
        
        # Compute triplet loss
        triplet_loss = dist_ap - dist_an + self.margin
        batch_loss = torch.log(1 + torch.exp(triplet_loss))
        
        return batch_loss.mean()