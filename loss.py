# path: loss.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLabelSmoothing(nn.Module):
    def __init__(self, gamma=2.0, smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits, targets):
        num_classes = logits.size(1)

        # Label smoothing
        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)

        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        focal_weight = (1 - probs) ** self.gamma

        loss = -true_dist * focal_weight * log_probs
        return loss.sum(dim=1).mean()