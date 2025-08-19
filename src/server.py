import flwr as fl
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from utils import aggregate_metrics, plot_training_history

class SpamServer(fl.server.strategy.FedAvg):
    def __init__(
        self,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.history = []
    
    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ) -> Optional[fl.common.Parameters]:
        """Aggregate model weights and track training history."""
        aggregated_parameters = super().aggregate_fit(rnd, results, failures)
        
        if aggregated_parameters is not None:
            # Get metrics from all clients
            metrics = []
            for _, fit_res in results:
                if fit_res.metrics:
                    metrics.append(fit_res.metrics)
            
            if metrics:
                # Aggregate metrics
                aggregated_metrics = aggregate_metrics(metrics)
                self.history.append(aggregated_metrics)
                
                # Print progress
                print(f"\nRound {rnd} - Aggregated metrics:")
                for metric, value in aggregated_metrics.items():
                    print(f"{metric}: {value:.4f}")
        
        return aggregated_parameters
    
    def aggregate_evaluate(
        self,
        rnd: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[BaseException],
    ) -> Optional[float]:
        """Aggregate evaluation results."""
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(rnd, results, failures)
        
        if aggregated_metrics:
            print(f"\nRound {rnd} - Evaluation metrics:")
            for metric, value in aggregated_metrics.items():
                print(f"{metric}: {value:.4f}")
        
        return aggregated_loss, aggregated_metrics

def start_server():
    """Start the Flower server."""
    # Define strategy
    strategy = SpamServer(
        fraction_fit=1.0,
        min_fit_clients=2,
        min_available_clients=2,
    )
    
    # Start server
    fl.server.start_server(
        server_address="[::]:8080",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy
    )
    
    # Plot training history
    if strategy.history:
        plot_training_history(strategy.history, "Federated Learning Training History")

if __name__ == "__main__":
    start_server() 