"""
Main simulation entry point — manual federation loop (no Ray required).

Runs federated rounds directly in-process by calling client.fit() and
client.evaluate() ourselves, then passing results to the strategy for
aggregation. This bypasses flwr.simulation entirely, so it works on
Python 3.14 where Ray is not yet supported.

All Flower client / strategy objects are used as-is; only the outer
"run these rounds" loop is written by hand.
"""

import os
import json
import random
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader

import flwr as fl
from flwr.common import (
    ndarrays_to_parameters, parameters_to_ndarrays,
    FitIns, EvaluateIns,
    Parameters,
)

from model import ContinualMLP
from data_drift import create_client_datasets
from client import ContinualFLClient
from strategy import AsyncContinualStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CFG = {
    "n_clients":    8,
    "n_rounds":     15,
    "local_epochs": 3,
    "use_ewc":      True,
    "ewc_lambda":   400.0,
    "lr":           1e-3,
    "device":       "cpu",
    "data_dir":     "./data",
    "output_dir":   "./results",
    "fraction_fit": 0.75,
    "staleness_decay": 0.5,
}

SPEED_CLASSES = ["fast", "fast", "medium", "medium", "slow", "slow", "straggler", "medium"]


# ---------------------------------------------------------------------------
# Manual federation loop
# ---------------------------------------------------------------------------

def _run_federation(clients, strategy, n_rounds, init_params):
    """
    Hand-rolled federated loop.  Calls fit/evaluate on each sampled client,
    then hands the results to the strategy for aggregation — exactly what
    Flower's simulation engine does internally, just without Ray.
    """
    global_params: Parameters = init_params

    for server_round in range(1, n_rounds + 1):
        logger.info(f"\n{'='*50}")
        logger.info(f"ROUND {server_round}/{n_rounds}")
        logger.info(f"{'='*50}")

        # --- FIT phase ---
        n_fit = max(1, int(len(clients) * CFG["fraction_fit"]))
        sampled = random.sample(clients, n_fit)

        fit_ins = FitIns(global_params, {"server_round": server_round})
        fit_results = []
        fit_failures = []

        for client in sampled:
            try:
                res = client.fit(fit_ins)
                fit_results.append((None, res))   # (proxy, FitRes) — proxy unused
            except Exception as e:
                logger.warning(f"Client {client.client_id} fit failed: {e}")
                fit_failures.append(e)

        if not fit_results:
            logger.warning("No fit results this round, skipping aggregation.")
            continue

        # Aggregate
        new_params, agg_metrics = strategy.aggregate_fit(
            server_round, fit_results, fit_failures
        )
        if new_params is not None:
            global_params = new_params

        # --- EVALUATE phase ---
        eval_ins = EvaluateIns(global_params, {"server_round": server_round})
        eval_results = []
        eval_failures = []

        for client in clients:
            try:
                res = client.evaluate(eval_ins)
                eval_results.append((None, res))
            except Exception as e:
                logger.warning(f"Client {client.client_id} eval failed: {e}")
                eval_failures.append(e)

        strategy.aggregate_evaluate(server_round, eval_results, eval_failures)

    return global_params


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CFG["output_dir"], exist_ok=True)

    logger.info("=" * 60)
    logger.info("Centralised Flower Continual Learning Simulation")
    logger.info(f"  Clients:      {CFG['n_clients']}")
    logger.info(f"  Rounds:       {CFG['n_rounds']}")
    logger.info(f"  EWC:          {CFG['use_ewc']} (lambda={CFG['ewc_lambda']})")
    logger.info(f"  Async delays: {SPEED_CLASSES}")
    logger.info("=" * 60)

    # Prepare data
    logger.info("Loading MNIST and creating drifting client partitions...")
    client_datasets, test_data = create_client_datasets(
        n_clients=CFG["n_clients"],
        data_dir=CFG["data_dir"],
    )
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

    for ds in client_datasets:
        logger.info(f"  {ds.profile}")

    # Instantiate clients
    clients = []
    for cid in range(CFG["n_clients"]):
        speed = SPEED_CLASSES[cid % len(SPEED_CLASSES)]
        clients.append(ContinualFLClient(
            client_id=cid,
            dataset=client_datasets[cid],
            test_loader=test_loader,
            speed_class=speed,
            use_ewc=CFG["use_ewc"],
            ewc_lambda=CFG["ewc_lambda"],
            local_epochs=CFG["local_epochs"],
            lr=CFG["lr"],
            device=CFG["device"],
        ))

    # Initial global parameters
    init_model = ContinualMLP()
    init_params = ndarrays_to_parameters(
        [p.detach().cpu().numpy() for p in init_model.parameters()]
    )

    # Strategy (aggregation logic lives here)
    strategy = AsyncContinualStrategy(
        staleness_decay=CFG["staleness_decay"],
        initial_parameters=init_params,
        fraction_fit=CFG["fraction_fit"],
        fraction_evaluate=1.0,
        min_fit_clients=1,
        min_evaluate_clients=1,
        min_available_clients=1,
    )

    # Run
    logger.info("Starting manual federation loop (no Ray)...")
    _run_federation(clients, strategy, CFG["n_rounds"], init_params)

    logger.info("Simulation complete.")

    # Save results
    _save_results(strategy, CFG)
    logger.info(f"Results saved to {CFG['output_dir']}/")

    # Plot
    try:
        from plot_results import plot_all
        plot_all(CFG["output_dir"])
        logger.info("Plots generated.")
    except Exception as e:
        logger.warning(f"Plotting failed: {e}")

    return strategy


def _save_results(strategy: AsyncContinualStrategy, cfg: dict):
    out = cfg["output_dir"]

    def _serial(obj):
        if isinstance(obj, (np.integer,)):  return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray):     return obj.tolist()
        raise TypeError(f"Not serialisable: {type(obj)}")

    with open(f"{out}/round_metrics.json", "w") as f:
        payload = [{k: v for k, v in rm.items() if k != "client_metrics"}
                   for rm in strategy.round_metrics]
        json.dump(payload, f, indent=2, default=_serial)

    with open(f"{out}/client_histories.json", "w") as f:
        json.dump(dict(strategy.client_histories), f, indent=2, default=_serial)

    with open(f"{out}/eval_history.json", "w") as f:
        json.dump(strategy.global_eval_history, f, indent=2, default=_serial)

    with open(f"{out}/config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    logger.info("Saved: round_metrics.json, client_histories.json, eval_history.json, config.json")


if __name__ == "__main__":
    main()
