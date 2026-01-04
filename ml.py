import mlflow
import mlflow.sklearn
from preprocessing import load_and_preprocess
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

mlflow.set_experiment("BBC_Text_Classification_ML")

df = load_and_preprocess("data/bbc-text.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df.text_final, df.category, test_size=0.25, random_state=42
)

vectorizer = CountVectorizer(ngram_range=(1,2))
tfidf = TfidfTransformer()

X_train = tfidf.fit_transform(vectorizer.fit_transform(X_train))
X_test  = tfidf.transform(vectorizer.transform(X_test))

# Logistic Regression
with mlflow.start_run(run_name="Logistic_Regression"):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    mlflow.log_param("model","LogisticRegression")
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "model")

# Naive Bayes
with mlflow.start_run(run_name="Multinomial_NB"):
    model = MultinomialNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    mlflow.log_param("model","MultinomialNB")
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "model")
