from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

def predict_emotion(model, tokenizer, encoder, text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=10)

    pred = model.predict(padded)
    label = encoder.inverse_transform([np.argmax(pred)])

    return label[0]