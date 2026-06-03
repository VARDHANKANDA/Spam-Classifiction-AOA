import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Rename columns
data = data.rename(columns={'v1': 'label', 'v2': 'text'})

# Keep only required columns
data = data[['label', 'text']]

# Convert labels to numeric
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['text'], data['label'], test_size=0.2, random_state=42
)

# Convert text into numerical features
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

#Test

sample_messages = [
    "Free entry in a competition, win money now!",
    "Hey, are we meeting today?"
]

sample_vec = vectorizer.transform(sample_messages)
predictions = model.predict(sample_vec)

for msg, pred in zip(sample_messages, predictions):
    print(msg, "->", "Spam" if pred == 1 else "Ham")