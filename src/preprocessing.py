import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import pandas as pd
import numpy as np

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

def clean_text(text):
    """Clean and preprocess text data."""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def preprocess_data(texts):
    """Preprocess a list of text documents."""
    # Clean texts
    cleaned_texts = [clean_text(text) for text in texts]
    
    # Tokenize and remove stopwords
    stop_words = set(stopwords.words('english'))
    tokenized_texts = []
    
    for text in cleaned_texts:
        tokens = word_tokenize(text)
        tokens = [token for token in tokens if token not in stop_words]
        tokenized_texts.append(' '.join(tokens))
    
    return tokenized_texts

class TextVectorizer:
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2)
        )
    
    def fit_transform(self, texts):
        """Fit and transform texts to TF-IDF vectors."""
        return self.vectorizer.fit_transform(texts)
    
    def transform(self, texts):
        """Transform texts to TF-IDF vectors using pre-fitted vectorizer."""
        return self.vectorizer.transform(texts)
    
    def get_feature_names(self):
        """Get feature names (vocabulary)."""
        return self.vectorizer.get_feature_names_out()

def load_and_preprocess_data(file_path, test_size=0.2, random_state=42):
    """Load and preprocess the SMS Spam dataset."""
    # Load data
    df = pd.read_csv(file_path, encoding='latin-1')
    df = df[['v1', 'v2']]  # Keep only label and text columns
    df.columns = ['label', 'text']
    
    # Convert labels to binary
    df['label'] = (df['label'] == 'spam').astype(int)
    
    # Preprocess texts
    df['processed_text'] = preprocess_data(df['text'].values)
    
    # Split into train and test sets
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['label']
    )
    
    return train_df, test_df 