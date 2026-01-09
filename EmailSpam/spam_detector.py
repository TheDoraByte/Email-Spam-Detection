import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading libraries...")

# Load dataset
print("Loading dataset...")
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

print("Dataset loaded:", data.shape)

# Custom stopwords (no nltk needed)
stopwords = {
    'the','is','and','to','a','in','of','for','on','with','at','by','this','that',
    'it','be','are','as','was','were','or','from','an','you','your','we','our','they'
}

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.lower().split()
    words = [w for w in words if w not in stopwords]
    return " ".join(words)

data['cleaned'] = data['message'].apply(clean_text)

# Vectorization
print("Vectorizing...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data['cleaned'])
y = data['label'].map({'ham': 0, 'spam': 1})

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
print("Training model...")
model = ComplementNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Prediction
def predict_email(text):
    text = clean_text(text)
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]

    if prediction == 1:
        return f"SPAM 🚨 ({round(prob[1]*100,2)}%)"
    else:
        return f"NOT SPAM ✅ ({round(prob[0]*100,2)}%)"

print("\nSpam Detector Ready!")
while True:
    msg = input("\nEnter email (or type exit): ")
    if msg.lower() == "exit":
        break
    print(predict_email(msg))
