"""
Custom Flower aggregation strategy for async continual federated learning

Extends FedAvg with:
    - Staleness-weighted aggregation: down-weights updates from low/stale clients
    - Per-round drift tracking: logs drift magnitude per client
    - Async-aware round management: proceeds even if not all clients respond
    - Metrics history collection for downstream analysis and plotting
"""

import logging
import time 
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import flwr as fl
from flwr.common import (
    FitRes, EvaluateRes, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
    FitIns, EvaluateIns
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

logger = logging.getLogger(__name__)

class AsyncContinualStrategy(FedAvg):
    """
    Async-aware federated averaging with staleness weighting
    Staleness weighting: a client that took delay seconds gets a weight proportional to exp(-staleness_decay * delay) so fast clients have more influence over the global model
    This models the real-world scenario where stale gradients from slow clients can hurt convergence, expecially under concept drift
    where the data distribution has already shifred by the time the update arrives
    """
    def __init__(self,
        staleness_decay: float = 0.5,
        min_clients_fraction: float = 0.5,
        **kwargs,
        ):
        super().__init__(**kwargs)
        self.staleness_decay = staleness_decay
        self.min_clients_fraction = min_clients_fraction

        # Accumulated history for plotting
        self.round_metrics: List[Dict] = []
        self.client_histories: Dict[int, List[Dict]] = defaultdict(list)
        self.global_eval_history: List[Dict] = []
        self._round_start_time: float = 0.0

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager) -> List[Tuple[ClientProxy, FitIns]]:
        config = {"server_round": server_round}
        eval_ins = EvaluateIns(parameters, config)
        clients = client_manager.all()
        return [(c, eval_ins) for c in clients.values()]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures
        ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        
        if not results:
            return None, {}
 
        round_elapsed = time.time() - self._round_start_time
 
        # Collect staleness weights from async delays
        weights = []
        param_arrays = []
        round_client_metrics = []
 
        for _, fit_res in results:
            m = fit_res.metrics
            delay = float(m.get("async_delay", 0.0))
            staleness_weight = np.exp(-self.staleness_decay * delay)
 
            # Scale by number of local examples too (standard FedAvg term)
            n = fit_res.num_examples
            combined_weight = staleness_weight * n
 
            weights.append(combined_weight)
            param_arrays.append(parameters_to_ndarrays(fit_res.parameters))
 
            cid = int(m.get("client_id", -1))
            client_entry = {
                "round":           server_round,
                "client_id":       cid,
                "train_loss":      float(m.get("train_loss", 0.0)),
                "train_acc":       float(m.get("train_acc", 0.0)),
                "drift_magnitude": float(m.get("drift_magnitude", 0.0)),
                "async_delay":     delay,
                "staleness_weight": staleness_weight,
                "drift_type":      str(m.get("drift_type", "unknown")),
                "drift_pattern":   str(m.get("drift_pattern", "unknown")),
            }
            round_client_metrics.append(client_entry)
            if cid >= 0:
                self.client_histories[cid].append(client_entry)
 
        # Weighted average of parameters
        total_weight = sum(weights)
        aggregated = [
            sum(w * p[i] for w, p in zip(weights, param_arrays)) / total_weight
            for i in range(len(param_arrays[0]))
        ]
 
        # Summarise round
        avg_drift = np.mean([m["drift_magnitude"] for m in round_client_metrics])
        avg_delay = np.mean([m["async_delay"]     for m in round_client_metrics])
        avg_loss  = np.mean([m["train_loss"]       for m in round_client_metrics])
        avg_acc   = np.mean([m["train_acc"]        for m in round_client_metrics])
 
        round_summary = {
            "round":            server_round,
            "n_clients":        len(results),
            "n_failures":       len(failures),
            "avg_train_loss":   avg_drift,
            "avg_train_acc":    avg_acc,
            "avg_drift":        avg_drift,
            "avg_delay":        avg_delay,
            "round_time_s":     round_elapsed,
            "client_metrics":   round_client_metrics,
        }
        self.round_metrics.append(round_summary)
 
        logger.info(
            f"[Strategy] Round {server_round} aggregated | "
            f"clients={len(results)} failures={len(failures)} "
            f"avg_drift={avg_drift:.3f} avg_delay={avg_delay:.3f}s "
            f"avg_acc={avg_acc:.3f}"
        )
 
        agg_metrics: Dict[str, Scalar] = {
            "avg_train_acc":  avg_acc,
            "avg_drift":      avg_drift,
            "avg_delay":      avg_delay,
            "n_respondents":  len(results),
        }
 
        return ndarrays_to_parameters(aggregated), agg_metrics
 
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures,
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
 
        if not results:
            return None, {}
 
        total_loss, total_acc, total_n = 0.0, 0.0, 0
        for _, eval_res in results:
            n = eval_res.num_examples
            total_loss += eval_res.loss * n
            total_acc  += float(eval_res.metrics.get("accuracy", 0.0)) * n
            total_n    += n
 
        avg_loss = total_loss / max(total_n, 1)
        avg_acc  = total_acc  / max(total_n, 1)
 
        entry = {
            "round":    server_round,
            "eval_loss": avg_loss,
            "eval_acc":  avg_acc,
        }
        self.global_eval_history.append(entry)
 
        logger.info(
            f"[Strategy] Round {server_round} eval | "
            f"loss={avg_loss:.4f} acc={avg_acc:.3f}"
        )
 
        return avg_loss, {"eval_acc": avg_acc}
 

