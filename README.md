# 📄 AI Resume Screening System using Label Propagation

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Framework-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Graph-ML](https://img.shields.io/badge/Algorithm-Label%20Propagation-red.svg)](https://scikit-learn.org/stable/modules/semi_supervised.html)

An end-to-end semi-supervised Natural Language Processing (NLP) pipeline designed to automatically sort and route job applications into specific career departments (Software Engineering, Aerospace Engineering, Sports Analytics). This project uses graph-based **Label Propagation** to classify records while leaving 75% of the data initially unlabeled.

---

## 📌 Project Architecture & Problem Statement
Manual resume screening is an operational bottleneck for HR departments. While unlabelled resume text data is abundant, hiring subject-matter experts to annotate records with correct department tags is highly expensive.

This project implements a graph-based semi-supervised framework:
1. **Feature Construction:** Extracts TF-IDF linguistic feature matrices from text payloads via `fetch_20newsgroups`.
2. **The Masking Experiment:** Intentionally hides **75% of true applicant classifications**.
3. **Graph Transduction:** Constructs a $K$-Nearest Neighbors ($K=7$) similarity network. Labeled nodes broadcast their identities across adjacent vectors over iterative matrix walks until convergence.

---

## 📂 Project Directory Structure

```text
ai-resume-screener/
│
├── venv/                   # Isolated environment tracking
├── .gitignore              # Dependency caching boundaries
├── README.md               # Advanced structural overview
├── requirements.txt        # Frozen package metadata
└── main.py                 # Mathematical script execution