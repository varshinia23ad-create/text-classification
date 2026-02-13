from tensorflow.keras.models import load_model
from src.utils import load_and_preprocess
from src.predict import predict_emotion

# Load model
model = load_model("models/emotion_rnn.h5")

# Reload tokenizer and encoder (use training data for consistency)
X, y, tokenizer, encoder = load_and_preprocess("dataset/train.txt")

# Take user input
text = input("Enter a sentence: ")

# Predict emotion
emotion = predict_emotion(model, tokenizer, encoder, text)

print("Predicted emotion:", emotion)