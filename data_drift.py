"""
Data drift simulation for continual federated learning.

Simulates two types of drift:
    - Concept drift
    - Covariate drift

Each client drifts at different rates and phases, causing asynchronous drift across the network
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from typing import Tuple, List, Optional
import random
import math


class DriftProfile:
    """
    Defines how a single client's data distribution shifts over rounds.
    """
    def __init__(
        self,
        client_id: int,
        drift_type: str = "concept",          # "concept" | "covariate" | "both" | "none"
        drift_speed: float = 1.0,             # multiplier on drift magnitude
        drift_phase: float = 0.0,             # phase offset in rounds (async drift)
        drift_pattern: str = "gradual",       # "gradual" | "sudden" | "recurring"
    ):
        self.client_id = client_id
        self.drift_type = drift_type
        self.drift_speed = drift_speed
        self.drift_phase = drift_phase
        self.drift_pattern = drift_pattern

    def get_drift_magnitude(self, round_num: int) -> float:
        """ Returns a drift intensity in the range 0 -> 1 for the given round """
        t = max(0.0, round_num - self.drift_phase) * self.drift_speed
        if self.drift_pattern == "gradual":
            return min(1.0, t / 20.0)
        elif self.drift_pattern == "sudden":
            return 1.0 if t>= 5.0 else 0.0
        elif self.drift_pattern == "recurring":
            # Oscillates between 0 and 1 with period of approx 20 rounds
            return (math.sin(t * math.pi / 10.0) + 1.0) / 2.0

        return 0.0

    def __repr__(self):
        return(f"DriftProfile(client={self.client_id}, type={self.drift_type}, "
            f"speed={self.drift_speed}, phase={self.drift_phase}, pattern={self.drift_pattern})")


class DriftingDataset(Dataset):
    """
    Wraps a base dataset and applies covariate / concept drift transforms
    based on a DriftProfile and current round number
    """
    def __init__(self, base_dataset: Dataset, profile: DriftProfile):
        self.base = base_dataset
        self.profile = profile
        self.round_num = 0
        self._drift_magnitude = 0.0

        # Pre-extract all labels for concept drift resampling
        if hasattr(base_dataset, 'targets'):
            self._labels = np.array(base_dataset.targets)
        else:
            self._labels = np.array([base_dataset[i][1] for i in range(len(base_dataset))])
        self._indices = np.arange(len(self._labels))

    def set_round(self, round_num: int):
        self.round_num = round_num
        self._drift_magnitude = self.profile.get_drift_magnitude(round_num)

    def _get_concept_drift_indices(self, n_samples: int) -> np.ndarray:
        """
        Shift class distribution: early rounds favour classes 0-4
        Later rounds favour 5-9 (for MNIST)
        """
        if n_samples == 0:
            return np.array([], dtype = int)
        
        magnitude = self._drift_magnitude
        n_classes = 10

        # Weight classes by drift
        weights = np.ones(n_classes)
        for c in range(n_classes):
            if c < 5:
                weights[c] = 1.0 - 0.8 * magnitude
            else:
                weights[c] = 1.0 + 0.8 * magnitude
        weights = np.clip(weights, 0.05, None)

        # Build per-class index lists
        per_class = {c: self._indices[self._labels == c] for c in range(n_classes)}

        chosen = []
        rng = np.random.RandomState(self.round_num * 1000 + self.profile.client_id)
        class_probs = weights / weights.sum()
        sampled_classes = rng.choice(n_classes, size = n_samples, p = class_probs)
        for c in sampled_classes:
            if len(per_class[c]) == 0:
                continue
            chosen.append(rng.choice(per_class[c]))
        return np.array(chosen)

    def _apply_covariate_drift(self, img: torch.Tensor) -> torch.Tensor:
        """
        Add gaussian noise and optional rotation blur scaled by drift magnitude
        """
        if self._drift_magnitude < 1e-3:
            return img

        m = self._drift_magnitude
        # Gaussian noise
        noise = torch.randn_like(img) * (m * 0.4)
        img = torch.clamp(img + noise, 0.0, 1.0)

        # Random pixel erasure (simulates sensor degregadtion)
        if m > 0.3:
            mask = torch.bernoulli(torch.full_like(img, m * 0.2))
            img = img * (1 - mask)
        return img

    def _get_item_base(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.base[idx]
        if not isinstance(img, torch.Tensor):
            img = transforms.ToTensor()(img)
        return img, label

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, idx):
        img, label = self._get_item_base(idx)
        drift_type = self.profile.drift_type
        if drift_type in ("covariate", "both"):
            img = self._apply_covariate_drift(img)

        return img, label

    def get_drifted_loader(
            self,
            n_samples: int = 512,
            batch_size: int = 32,
            shuffle: bool = True,
        ) -> DataLoader:
        """
        Return a dataloader with drift-adjusted sampling
        """
        drift_type = self.profile.drift_type

        if drift_type in ("concept", "both"):
            indices = self._get_concept_drift_indices(n_samples)
        else:
            rng = np.random.RandomState(self.round_num + self.profile.client_id)
            indices = rng.choice(len(self), size = min(n_samples, len(self)), replace = False)
        
        subset = _IndexedSubset(self, indices) 
        return DataLoader(subset, batch_size = batch_size, shuffle = shuffle)

class _IndexedSubset(Dataset):
    def __init__(self, dataset: DriftingDataset, indices:np.ndarray):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[int(self.indices[idx])]



def load_mnist(data_dir = "./data") -> Tuple[Dataset, Dataset]:
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train = datasets.MNIST(data_dir, train = True, download = True, transform = tfm)
    test = datasets.MNIST(data_dir, train = False, download = True, transform = tfm)
    return train, test


def create_client_datasets(
    n_clients: int,
    data_dir: str = "./data",
    drift_configs: Optional[List[dict]] = None
    )-> Tuple[List[DriftingDataset], Dataset]:
    """
    Partition MNIST across clients and attach drift profiles

    drift_configs: list of dicts with keys matching DriftProfile.__init__ args
    if None a diverse set of profiles is autogenerated
    """
    train_data, test_data = load_mnist(data_dir)

    # Partition data equally across clients
    n = len(train_data)
    indices = np.random.permutation(n)
    splits = np.array_split(indices, n_clients)

    # Build draft profiles
    if drift_configs is None:
        drift_configs = _default_drift_configs(n_clients)

    client_datasets = []
    for cid in range(n_clients):
        subset_indices = splits[cid]

        # Build a simple indexed wrapper around the base dataset
        base_subset = _FlatSubset(train_data, subset_indices)
        profile = DriftProfile(client_id = cid, **drift_configs[cid])
        drifting = DriftingDataset(base_subset, profile)
        client_datasets.append(drifting)

    return client_datasets, test_data


class _FlatSubset(Dataset):
    """ Simple indexc subset that preserves target access """
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        self.targets = np.array(dataset.targets)[indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.dataset[self.indices[i]]


def _default_drift_configs(n_clients: int) -> List[dict]:
    """
    Autogenerate diverse drift profiles to showcase async drift effects
    """
    patterns = ["gradual", "sudden", "recurring", "gradual"]
    types = ["concept", "covariate", "both", "none"]
    configs = []

    for i in range(n_clients):
        configs.append({
            "drift_type": types[i % len(types)],
            "drift_speed": 0.5 + (i % 3) * 0.5,
            "drift_phase": i * 2.0, # Staggered onset + async
            "drift_pattern": patterns[i % len(patterns)]
        })
    return configs

