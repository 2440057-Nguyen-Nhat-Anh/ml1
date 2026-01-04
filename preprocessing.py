import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from textblob import Word

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

def load_and_preprocess(path):
    df = pd.read_csv(path)
    df['text'] = df['text'].fillna("")

    df['lower'] = df['text'].str.lower().str.replace('\n',' ').str.replace('\r',' ')
    df['clean'] = df['lower'].apply(lambda x: re.sub(r'[^a-zA-Z\']',' ',x))

    tokenizer = RegexpTokenizer(r'\w+')
    df['tokens'] = df['clean'].apply(tokenizer.tokenize)

    stop = stopwords.words('english')
    df['tokens'] = df['tokens'].apply(lambda x: [w for w in x if w not in stop and len(w) > 2])

    df['text_final'] = df['tokens'].apply(
        lambda x: " ".join([Word(w).lemmatize() for w in x])
    )

    return df[['text_final','category']]
