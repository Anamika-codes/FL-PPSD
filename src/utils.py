import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader

class SpamDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def create_data_loaders(features, labels, batch_size=32, train_ratio=0.8):
    """Create train and test data loaders."""
    # Split data into train and test sets
    n_samples = len(labels)
    indices = np.random.permutation(n_samples)
    train_size = int(n_samples * train_ratio)
    
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    # Create datasets
    train_dataset = SpamDataset(features[train_indices], labels[train_indices])
    test_dataset = SpamDataset(features[test_indices], labels[test_indices])
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    
    return train_loader, test_loader

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Evaluate model performance using various metrics."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred)
    }

def plot_training_history(history: List[Dict[str, float]], title: str = "Training History"):
    """Plot training metrics over time."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    plt.figure(figsize=(12, 6))
    
    for metric in metrics:
        values = [h[metric] for h in history]
        plt.plot(values, label=metric.capitalize())
    
    plt.title(title)
    plt.xlabel('Communication Round')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    """Plot confusion matrix."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

def aggregate_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate metrics from multiple clients."""
    aggregated = {}
    for metric in metrics_list[0].keys():
        values = [m[metric] for m in metrics_list]
        aggregated[metric] = np.mean(values)
    return aggregated 