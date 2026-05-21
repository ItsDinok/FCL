"""
Flower client for continual federated learning.

Each client:
    - Treains on its local drifting data partition
    - Optionally applies EWC to mitigate catastrophic forgetting
    - Simulates asynchronous updates via configurable compute delays
    - Reports per-round drift magnitude and task metrics back to the server
"""

import time
import random
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import flwr as fl
from flwr.common import (
    NDArrays, Scalar, FitRes, EvaluateRes,
    FitIns, EvaluateIns, Parameters, ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from model import ContinualMLP
from data_drift import DriftingDataset

logger = logging.getLogger(__name__)

class AsyncDelayProfile:
    """
    Models heterogeneous client compute speeds.
    A slow client trains for lonegr or starts late - mimicking real world hardware hetereogeneity in federated systems
    """
    PROFILES = {
        "fast": {"base_delay": 0.0, "jitter": 0.1},
        "medium": {"base_delay": 0.3, "jitter": 0.2},
        "slow": {"base_delay": 0.8, "jitter": 0.4},
        "straggler": {"base_delay": 1.5, "jitter": 0.5}
    }

    def __init__(self, speed_class: str = "medium"):
        cfg = self.PROFILES.get(speed_class, self.PROFILES["medium"])
        self.base_delay = cfg["base_delay"]
        self.jitter = cfg["jitter"]

    def sample_delay(self) -> float:
        return max(0.0, self.base_delay + random.gauss(0, self.jitter))


class ContinualFLClient(fl.client.Client):
    """
    A flower client that wraps a continualMLP and a DriftingDataset

    Key features:
        - EWC regularisation
        - Simulated async compute delays
        - Drift-aware local training
        - Rich metrics reporting
    """
    def __init__(self,
        client_id: int,
        dataset: DriftingDataset,
        test_loader: DataLoader,
        speed_class: str = "medium",
        use_ewc: bool = True,
        ewc_lambda: float = 400.0,
        local_epochs: int = 3,
        lr: float = 1e-3,
        device: str = "cpu"):
        self.client_id = client_id
        self.dataset = dataset
        self.test_loader = test_loader
        self.delay_profile = AsyncDelayProfile(speed_class)
        self.use_ewc = use_ewc
        self.ewc_lambda = ewc_lambda
        self.local_epochs = local_epochs
        self.lr = lr
        self.device = torch.device(device)

        self.model = ContinualMLP().to(self.device)
        self.round_num = 0

        # Track per-round metrics locally
        self.history: List[Dict] = []

    def get_parameters(self, config: Dict) -> Parameters:
        return ndarrays_to_parameters(
            [p.detach().cpu().numpy() for p in self.model.parameters()]
        )

    def fit(self, ins: FitIns) -> FitRes:
        # Recieve global model weights
        global_params = parameters_to_ndarrays(ins.parameters)
        self.model.set_parameters([torch.tensor(p) for p in global_params])

        server_round = int(ins.config.get("server_round", self.round_num + 1))
        self.round_num = server_round

        # Update dataset drift for this round
        self.dataset.set_round(server_round)
        drift_mag = self.dataset._drift_magnitude

        # Simulate async delay (stragglers rrive late with stale gradients)
        delay = self.delay_profile.sample_delay()
        if delay > 0:
            time.sleep(min(delay, 0.5)) # Cap actual sleep for demo speed

        # Get drift-adjusted local loader
        train_loader = self.dataset.get_drifted_loader(
            n_samples = 512, batch_size = 32, shuffle = True
        )

        # Local training
        train_loss, train_acc = self._train(train_loader)

        # Update EWC state after each round
        if self.use_ewc:
            self.model.update_ewc_state(train_loader, device = str(self.device))

        # Collect updated parameters
        updated_params = ndarrays_to_parameters(
            [p.detach().cpu().numpy() for p in self.model.parameters()]
        )

        metrics: Dict[str, Scalar] = {
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "drift_magnitude": float(drift_mag),
            "async_delay": float(delay),
            "client_id": int(self.client_id),
            "round": int(server_round),
            "drift_type": str(self.dataset.profile.drift_type),
            "drift_pattern": str(self.dataset.profile.drift_pattern)
        }
        self.history.append(metrics)

        logger.info(
            f"[Client {self.client_id}] Round {server_round :}"
            f"loss = {train_loss:.4f} acc = {train_acc:.3f}"
            f"drift = {drift_mag:.3f} delay = {delay:.2f}s"
        )

        return FitRes(
            parameters = updated_params,
            num_examples = len(train_loader.dataset),
            metrics = metrics,
            status = fl.common.Status(code = fl.common.Code.OK, message = "OK")
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        global_params = parameters_to_ndarrays(ins.parameters)
        self.model.set_parameters([torch.tensor(p) for p in global_params])
        
        loss, acc = self._evaluate(self.test_loader)

        metrics: Dict[str, Scalar] = {
            "accuracy": float(acc),
            "client_id": int(self.client_id),
            "drift_type": str(self.dataset.profile.drift_type),
        }

        return EvaluateRes(
            loss = float(loss),
            num_examples = len(self.test_loader.dataset),
            metrics = metrics,
            status = fl.common.Status(code = fl.common.Code.OK, message = "OK")
        )

    def _train(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        optimiser = optim.Adam(self.model.parameters(), lr = self.lr)
        total_loss, correct, total = 0.0, 0, 0

        for _ in range(self.local_epochs):
            for x, y in loader:
                x, y  = x.to(self.device), y.to(self.device)
                optimiser.zero_grad()
                logits = self.model(x)
                ce_loss = F.cross_entropy(logits, y)
                ewc_loss = self.model.compute_ewc_loss(self.ewc_lambda) if self.use_ewc else 0.0
                loss = ce_loss + ewc_loss
                loss.backward()
                optimiser.step()

                total_loss += ce_loss.item() * x.size(0)
                preds = logits.argmax(dim = 1)
                correct += (preds == y).sum().item()
                total += x.size(0)

        avg_loss = total_loss / max(total, 1)
        avg_acc = correct / max(total, 1)
        return avg_loss, avg_acc

    def _evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                loss = F.cross_entropy(logits, y, reduction="sum")
                total_loss += loss.item()
                correct += (logits.argmax(dim=1) == y).sum().item()
                total += x.size(0)
        return total_loss/max(total, 1), correct / max(total, 1)

