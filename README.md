# Privacy-Preserving Spam Detection using Federated Learning

This project implements a spam detection system using federated learning, allowing multiple simulated users to collaboratively train a spam classifier while maintaining data privacy.

## Project Structure
```
.
├── data/                   # Dataset storage
├── src/                    # Source code
│   ├── client.py          # Client implementation
│   ├── server.py          # Server implementation
│   ├── model.py           # Model architecture
│   ├── utils.py           # Utility functions
│   └── preprocessing.py   # Text preprocessing
├── notebooks/             # Jupyter notebooks for analysis
├── requirements.txt       # Project dependencies
└── README.md             # Project documentation
```

## Setup
1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download required NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## Usage
1. Start the server:
```bash
python src/server.py
```

2. Start multiple clients (in separate terminals):
```bash
python src/client.py
```

## Features
- Federated learning using Flower framework
- TF-IDF vectorization for text preprocessing
- Naive Bayes and Neural Network models
- Privacy-preserving training
- Performance evaluation metrics
- Visualization of training progress

## Dataset
The project uses the SMS Spam Collection Dataset, which is automatically downloaded and partitioned across simulated clients.

## License
MIT 