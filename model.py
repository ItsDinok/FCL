"""
Simple MLP model for continual learning
Designed for MNIST classification across drifting tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ContinualMLP(nn.Module):
    """
    Multi-layer perceptron with optional EWC
    Support for CL across drifting tasks
    """

    def __init__(self, input_dim: int = 784, hidden_dims: List[int] = [256, 128], num_classes: int = 10):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

        # EWC state
        self.fisher: dict = {}
        self.optimal_params: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)

    def get_parameters(self) -> List[torch.Tensor]:
        return [p.detach().cpu() for p in self.parameters()]

    def set_parameters(self, params: List[torch.Tensor]):
        with torch.no_grad():
            for p, new_p in zip(self.parameters(), params):
                p.copy_(new_p.to(p.device))

    def compute_ewc_loss(self, ewc_lambda: float = 400.0) -> torch.Tensor:
        """
        Elastic weight consolidation penalty to mitigate catatsrophic forgetting
        """
        if not self.fisher:
            return torch.tensor(0.0)
        loss = torch.tensor(0.0)
        
        for name, param in self.named_parameters():
            if name in self.fisher:
                fisher = self.fisher[name].to(param.device)
                opt = self.optimal_params[name].to(param.device)
                loss += (fisher * (param - opt).pow(2)).sum()
        return ewc_lambda * loss

    def update_ewc_state(self, dataloader, device: str = "cpu"):
        """
        Compute fisher information matrix after a task
        """
        self.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.named_parameters()}

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            self.zero_grad()
            out = self(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            for n, p in self.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.pow(2).detach()

        n_batches = len(dataloader)
        self.fisher = {n: f/n_batches for n, f in fisher.items()}
        self.optimal_params = {n: p.detach().clone() for n, p in self.named_parameters()}
