import flwr as fl
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple
import os
import pandas as pd

from model import SpamClassifier, NaiveBayesClassifier
from utils import create_data_loaders, evaluate_model
from preprocessing import TextVectorizer

def load_client_data(client_id: int, data_dir: str):
    """Load data for a specific client."""
    # Load client data
    client_path = os.path.join(data_dir, f'client_{client_id}_data.csv')
    if not os.path.exists(client_path):
        raise FileNotFoundError(f"Client data not found at {client_path}")
    
    df = pd.read_csv(client_path)
    return df['text'].values, df['label'].values

def main():
    # Set up data directory
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    
    # Get client ID from environment variable or use default
    client_id = int(os.getenv("CLIENT_ID", "1"))
    
    # Load and preprocess data
    texts, labels = load_client_data(client_id, data_dir)
    
    # Initialize vectorizer and transform data
    vectorizer = TextVectorizer()
    features = vectorizer.fit_transform(texts).toarray()
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(features, labels)
    
    # Initialize client
    client = SpamClient(
        model_type="neural_network",  # or "naive_bayes"
        train_loader=train_loader,
        test_loader=test_loader,
        device="cpu"
    )
    
    # Start client
    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=client
    )

def train_neural_network(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str
) -> Tuple[float, float]:
    """Train the neural network model for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        # Convert inputs and labels to float
        inputs = inputs.float().to(device)
        labels = labels.float().to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels.unsqueeze(1))
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Track statistics
        total_loss += loss.item()
        predicted = (outputs > 0.5).float()
        total += labels.size(0)
        correct += (predicted.squeeze() == labels).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(train_loader)
    
    return avg_loss, accuracy

def evaluate_neural_network(
    model: nn.Module,
    test_loader,
    criterion: nn.Module,
    device: str
) -> Tuple[float, float]:
    """Evaluate the neural network model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            # Convert inputs and labels to float
            inputs = inputs.float().to(device)
            labels = labels.float().to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels.unsqueeze(1))
            
            # Track statistics
            total_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted.squeeze() == labels).sum().item()
    
    accuracy = correct / total
    avg_loss = total_loss / len(test_loader)
    
    return avg_loss, accuracy

class SpamClient(fl.client.NumPyClient):
    def __init__(
        self,
        model_type: str,
        train_loader,
        test_loader,
        device: str = "cpu"
    ):
        self.model_type = model_type
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        if model_type == "neural_network":
            # Get input size from first batch
            sample_batch = next(iter(train_loader))
            input_size = sample_batch[0].shape[1]
            
            self.model = SpamClassifier(input_size=input_size).to(device)
            self.criterion = nn.BCELoss()
            self.optimizer = optim.Adam(self.model.parameters())
        else:  # naive_bayes
            self.model = NaiveBayesClassifier()
    
    def get_parameters(self, config):
        if self.model_type == "neural_network":
            return self.model.get_weights()
        else:
            return self.model.get_params()
    
    def set_parameters(self, parameters):
        if self.model_type == "neural_network":
            self.model.set_weights(parameters)
        else:
            self.model.set_params(parameters)
    
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        
        if self.model_type == "neural_network":
            # Train neural network
            for epoch in range(config.get("epochs", 1)):
                loss, accuracy = train_neural_network(
                    self.model,
                    self.train_loader,
                    self.criterion,
                    self.optimizer,
                    self.device
                )
        else:
            # Train Naive Bayes
            X_train = []
            y_train = []
            for X, y in self.train_loader:
                X_train.append(X.numpy())
                y_train.append(y.numpy())
            
            X_train = np.concatenate(X_train)
            y_train = np.concatenate(y_train)
            self.model.fit(X_train, y_train)
        
        return self.get_parameters({}), len(self.train_loader.dataset), {}
    
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        
        if self.model_type == "neural_network":
            loss, accuracy = evaluate_neural_network(
                self.model,
                self.test_loader,
                self.criterion,
                self.device
            )
            metrics = {"accuracy": accuracy}
        else:
            # Evaluate Naive Bayes
            X_test = []
            y_test = []
            for X, y in self.test_loader:
                X_test.append(X.numpy())
                y_test.append(y.numpy())
            
            X_test = np.concatenate(X_test)
            y_test = np.concatenate(y_test)
            
            y_pred = self.model.predict(X_test)
            metrics = evaluate_model(y_test, y_pred)
        
        return float(metrics["accuracy"]), len(self.test_loader.dataset), metrics

if __name__ == "__main__":
    main() 