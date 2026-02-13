import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_and_preprocess(path):
    texts = []
    labels = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ';' in line:
                text, label = line.split(';', 1)
                texts.append(text)
                labels.append(label)

    # Encode labels
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    # Tokenize text
    tokenizer = Tokenizer(num_words=1000)
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)

    X = pad_sequences(sequences, maxlen=10)

    return X, y, tokenizer, encoder
