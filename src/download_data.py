import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import requests
from tqdm import tqdm

def download_sms_spam_dataset(url: str, save_path: str):
    """Download the SMS Spam Collection dataset."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(save_path, 'wb') as file, tqdm(
        desc="Downloading dataset",
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            pbar.update(size)

def prepare_dataset(data_path: str, output_dir: str, num_clients: int = 5):
    """Prepare and split the dataset for federated learning."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data with correct separator and column names
    df = pd.read_csv(data_path, sep='\t', names=['label', 'text'], encoding='latin-1')
    
    # Convert labels to binary
    df['label'] = (df['label'] == 'spam').astype(int)
    
    # Split data into train and test sets
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    
    # Split training data among clients
    client_data = np.array_split(train_df, num_clients)
    
    # Save client data
    for i, client_df in enumerate(client_data):
        client_path = os.path.join(output_dir, f'client_{i+1}_data.csv')
        client_df.to_csv(client_path, index=False)
    
    # Save test data
    test_path = os.path.join(output_dir, 'test_data.csv')
    test_df.to_csv(test_path, index=False)
    
    print(f"Dataset prepared and saved in {output_dir}")
    print(f"Number of clients: {num_clients}")
    print(f"Training samples per client: {len(client_data[0])}")
    print(f"Test samples: {len(test_df)}")

if __name__ == "__main__":
    # Dataset URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    
    # Create data directory
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    # Download and prepare dataset
    zip_path = os.path.join(data_dir, "smsspamcollection.zip")
    download_sms_spam_dataset(url, zip_path)
    
    # Extract the zip file
    import zipfile
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    
    # Prepare dataset for federated learning
    sms_path = os.path.join(data_dir, "SMSSpamCollection")
    prepare_dataset(sms_path, data_dir)
    
    # Clean up zip file
    os.remove(zip_path) 