<div align="center">

# 📄 ResumeRank AI

### Intelligent Resume Classification using Semi-Supervised Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green?style=for-the-badge)
![Label Propagation](https://img.shields.io/badge/Semi--Supervised-Learning-red?style=for-the-badge)

An end-to-end Machine Learning project that automatically classifies resumes into different job domains using **Natural Language Processing (NLP)** and **Label Propagation**, enabling accurate predictions even when most training samples are unlabeled.

</div>

---

# 📌 Project Overview

Recruitment teams receive thousands of resumes every day, making manual screening slow and inefficient.

This project demonstrates how **Semi-Supervised Learning** can classify resumes into multiple career domains while requiring only a small portion of labeled training data.

Instead of relying on fully labeled datasets, the model learns relationships between resumes using graph-based learning, making it practical for real-world recruitment systems where labeled data is limited.

---

# 🚀 Features

- 📄 Automated Resume Classification
- 🧠 Semi-Supervised Learning using Label Propagation
- 🔍 TF-IDF Text Vectorization
- 📊 K-Nearest Neighbor Graph Construction
- ⚡ Classification with only 25% labeled data
- 📈 Interactive Performance Evaluation
- 📁 Multi-domain Resume Categorization
- 🌐 Streamlit Dashboard (Optional)

---

# 🧠 Machine Learning Pipeline

- Text Cleaning & Preprocessing
- TF-IDF Feature Extraction
- Label Masking (75% Unlabeled)
- Graph Construction (KNN)
- Label Propagation Training
- Resume Classification
- Performance Evaluation

---

# 🔄 End-to-End Workflow

```text
                   📄 Resume Dataset
                           │
                           ▼
          ┌───────────────────────────┐
          │ Text Cleaning & Processing │
          └───────────────────────────┘
                           │
                           ▼
          ┌───────────────────────────┐
          │ TF-IDF Feature Extraction │
          └───────────────────────────┘
                           │
                           ▼
          ┌───────────────────────────┐
          │ Label Masking (75%)       │
          └───────────────────────────┘
                           │
                           ▼
          ┌───────────────────────────┐
          │ KNN Graph Construction    │
          └───────────────────────────┘
                           │
                           ▼
          ┌───────────────────────────┐
          │ Label Propagation Model   │
          └───────────────────────────┘
                           │
                           ▼
          ┌───────────────────────────┐
          │ Resume Classification     │
          └───────────────────────────┘
                           │
                           ▼
          ┌───────────────────────────┐
          │ Performance Evaluation    │
          └───────────────────────────┘
```

---

# 📁 Project Structure

```text
ResumeRank-AI/
│
├── data/
│   └── resume_dataset.csv
│
├── notebook/
│   └── resume_screening.py
│
├── model/
│   ├── label_propagation.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── confusion_matrix.png
│   ├── classification_report.csv
│   └── prediction_results.csv
│
├── app.py
├── requirements.txt
└── README.md
```

---

# 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Language | Python |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF Vectorizer |
| Algorithm | Label Propagation |
| Graph Learning | K-Nearest Neighbors |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |

---

# 📊 Dataset

The project utilizes text documents representing resumes from multiple career domains.

Example categories include:

- 💻 Software Engineering
- 🚀 Aerospace Engineering
- ⚽ Sports Analytics

To simulate a realistic recruitment scenario:

- Only **25%** of resumes remain labeled.
- **75%** are intentionally unlabeled.
- The model infers missing labels using graph-based propagation.

---

# ⚙️ Installation

```bash
git clone https://github.com/nashrahjaan53-code/resume-rank-ai.git

cd resume-rank-ai

pip install -r requirements.txt
```

---

# ▶️ Run

```bash
python main.py
```

or

```bash
streamlit run app.py
```

---

# 💼 Portfolio Value

- Semi-Supervised Machine Learning
- Natural Language Processing
- Graph-Based Learning
- Resume Screening Automation
- Recruitment Analytics
- Text Classification
- Production-ready ML Pipeline

---

## ⭐ If you found this project useful, consider giving it a star!
