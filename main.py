import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

print("📦 Generating self-contained text resume profiles...")

# Mock dictionary containing phrases used to assemble text records dynamically
resume_templates = {
    0: [ # Software Engineer
        "Software Engineer with experience in Python backend development, Java, object oriented architecture, and debugging compiler bugs.",
        "Full stack web developer proficient in React, Node, SQL databases, system design, CI CD pipelines, and cloud APIs.",
        "Data structures and algorithms specialist. Agile software developer building scalable microservices and git workflows."
    ],
    1: [ # Aerospace Engineer
        "Aerospace engineer focusing on rocket propulsion systems, orbital mechanics, satellite telemetry, and aerodynamic fluid simulation.",
        "Aviation systems engineer working with NASA flight software, navigation guidance, autopilot calibrations, and mechanical testing.",
        "Aircraft structural analyst with extensive training in thermal dynamics, propulsion design, and deep space payload integrations."
    ],
    2: [ # Sports Data Analyst
        "Sports data analyst specializing in baseball sabermetrics, athletic team performance tracking, predictive game modeling, and tracking telemetry.",
        "Quantitative analyst creating player draft evaluation algorithms, sports wagering market metrics, and regression trends.",
        "Basketball operations data scientist using Python, stats models, and video coordinate systems to evaluate player efficiency indexes."
    ]
}

X_text = []
y_raw = []

# Generate 900 synthetic text records (300 per profession)
rng = np.random.default_rng(42)
for category_id, sentences in resume_templates.items():
    for _ in range(300):
        # Blend random variations of terms to make it realistic for TF-IDF
        chosen_sentence = rng.choice(sentences)
        X_text.append(chosen_sentence)
        y_raw.append(category_id)

X_text = np.array(X_text)
y_raw = np.array(y_raw)
category_map = {0: "Software Engineer", 1: "Aerospace Engineer", 2: "Sports Data Analyst"}


# Intentionally hide 75% of our resume labels, marking them as -1 for Label Propagation
random_unlabeled_mask = rng.random(y_raw.shape[0]) < 0.75
y_semi = y_raw.copy()
y_semi[random_unlabeled_mask] = -1

print(f" Dataset Loaded & Masked!")
print(f"   - Total Generated Resumes: {len(X_text)}")
print(f"   - Initial Labeled Resumes: {np.sum(y_semi != -1)}")
print(f"   - Masked Unlabeled Resumes (-1): {np.sum(y_semi == -1)}\n")

indices = np.arange(len(X_text))
idx_train, idx_test = train_test_split(indices, test_size=0.2, random_state=42)


print("🔤 Transforming resume strings into numerical TF-IDF matrices...")
vectorizer = TfidfVectorizer(stop_words='english', max_features=100)

X_train_tfidf = vectorizer.fit_transform(X_text[idx_train]).toarray() # Array must be dense for graph matrix models
X_test_tfidf = vectorizer.transform(X_text[idx_test]).toarray()

y_train_semi = y_semi[idx_train]
y_test_true = y_raw[idx_test]


print(" Instantiating Label Propagation Network (KNN Kernel)...")
lp_model = LabelPropagation(kernel='knn', n_neighbors=5, max_iter=1000)
lp_model.fit(X_train_tfidf, y_train_semi)

predictions = lp_model.predict(X_test_tfidf)

print("\n Graph Model Evaluation Metrics:")
print(f"Screener Accuracy Score: {accuracy_score(y_test_true, predictions):.2%}")
print("\nClassification Report:")
print(classification_report(y_test_true, predictions, target_names=list(category_map.values())))

def screen_new_resume(resume_text):
    transformed = vectorizer.transform([resume_text]).toarray()
    pred_idx = lp_model.predict(transformed)[0]
    probabilities = lp_model.predict_proba(transformed)[0]
    
    print("\n---  Incoming Application Screened ---")
    print(f" Text Snapshot: \"{resume_text.strip()[:80]}...\"")
    print(f" Recommended Routing: **{category_map[pred_idx]}**")
    print(f" Proximity Confidence Vector -> SE: {probabilities[0]:.1%}, AE: {probabilities[1]:.1%}, SDA: {probabilities[2]:.1%}")

# Live test scenarios
screen_new_resume("Seeking an algorithmic backend software role. Experience includes object oriented system pipelines, microservices, and debugging Python programs.")
screen_new_resume("Experienced orbital mechanic designer tracking satellite telemetry matrix structures, aircraft aerodynamics, and propulsion hardware.")