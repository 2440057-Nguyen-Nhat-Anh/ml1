import mlflow
import mlflow.keras
from preprocessing import load_and_preprocess
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

mlflow.set_experiment("BBC_Text_Classification_DL")

df = load_and_preprocess("data/bbc-text.csv")
labels = df.category.astype('category').cat.codes

X_train, X_test, y_train, y_test = train_test_split(
    df.text_final, labels, test_size=0.25, random_state=42
)

tokenizer = Tokenizer(num_words=20000)
tokenizer.fit_on_texts(X_train)

X_train = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=300)
X_test  = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=300)

with mlflow.start_run(run_name="LSTM"):
    model = Sequential([
        Embedding(20000, 128, input_length=300),
        LSTM(128),
        Dense(5, activation='softmax')
    ])

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=5,
        batch_size=32
    )

    acc = history.history['val_accuracy'][-1]
    mlflow.log_metric("val_accuracy", acc)
    mlflow.keras.log_model(model, "model")
