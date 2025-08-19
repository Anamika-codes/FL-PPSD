import numpy as np
from sklearn.naive_bayes import MultinomialNB
import torch
import torch.nn as nn
import torch.nn.functional as F

class NaiveBayesClassifier:
    def __init__(self):
        self.model = MultinomialNB()
        self.is_fitted = False
    
    def fit(self, X, y):
        """Train the Naive Bayes classifier."""
        self.model.fit(X, y)
        self.is_fitted = True
    
    def predict(self, X):
        """Make predictions using the trained model."""
        if not self.is_fitted:
            raise ValueError("Model needs to be fitted before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get probability estimates."""
        if not self.is_fitted:
            raise ValueError("Model needs to be fitted before making predictions")
        return self.model.predict_proba(X)
    
    def get_params(self):
        """Get model parameters for federated learning."""
        return {
            'class_count_': self.model.class_count_,
            'class_log_prior_': self.model.class_log_prior_,
            'feature_count_': self.model.feature_count_,
            'feature_log_prob_': self.model.feature_log_prob_
        }
    
    def set_params(self, params):
        """Set model parameters for federated learning."""
        self.model.class_count_ = params['class_count_']
        self.model.class_log_prior_ = params['class_log_prior_']
        self.model.feature_count_ = params['feature_count_']
        self.model.feature_log_prob_ = params['feature_log_prob_']
        self.is_fitted = True

class SpamClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super(SpamClassifier, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size // 2)
        self.layer3 = nn.Linear(hidden_size // 2, 1)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = self.dropout(x)
        x = F.relu(self.layer2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.layer3(x))
        return x
    
    def get_weights(self):
        """Get model weights for federated learning."""
        return [param.data.numpy() for param in self.parameters()]
    
    def set_weights(self, weights):
        """Set model weights for federated learning."""
        for param, weight in zip(self.parameters(), weights):
            param.data = torch.from_numpy(weight)

def train_neural_network(model, train_loader, criterion, optimizer, device):
    """Train the neural network model."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target.unsqueeze(1).float())
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = (output > 0.5).float()
        correct += pred.eq(target.unsqueeze(1)).sum().item()
        total += target.size(0)
    
    return total_loss / len(train_loader), correct / total

def evaluate_neural_network(model, test_loader, criterion, device):
    """Evaluate the neural network model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target.unsqueeze(1).float())
            
            total_loss += loss.item()
            pred = (output > 0.5).float()
            correct += pred.eq(target.unsqueeze(1)).sum().item()
            total += target.size(0)
    
    return total_loss / len(test_loader), correct / total 