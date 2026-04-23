import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load data
df = pd.read_csv('language_data.csv')
df['text'] = df['text'].apply(clean_text)

X = df['text']
y = df['language']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model 1: Naive Bayes
nb = Pipeline([
    ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(2,5))),
    ('clf', MultinomialNB())
])
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)
print('Naive Bayes Accuracy:', accuracy_score(y_test, nb_pred))
print(classification_report(y_test, nb_pred))

# Model 2: Logistic Regression
lr = Pipeline([
    ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(2,5))),
    ('clf', LogisticRegression(max_iter=2000))
])
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print('Logistic Regression Accuracy:', accuracy_score(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

# Save best model
joblib.dump(lr, 'language_model.pkl')
print('Saved language_model.pkl')