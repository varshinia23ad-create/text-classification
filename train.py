from src.utils import load_and_preprocess
from src.model import build_model
import os

# Load data
X, y, tokenizer, encoder = load_and_preprocess("dataset/train.txt")

# Build model
model = build_model(vocab_size=1000, max_len=10, num_classes=len(set(y)))

# Train
model.fit(X, y, epochs=10, verbose=1)

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/emotion_rnn.h5")

print("Model saved successfully.")