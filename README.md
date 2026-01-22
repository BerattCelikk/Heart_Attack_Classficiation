<div align="center">

# 🫀 HeartGuard: Heart Attack Classification System
### *An End-to-End Predictive Analytics Framework for Cardiovascular Risk Assessment*

---

[![Overview](https://img.shields.io/badge/📖_Overview-blue?style=for-the-badge)](#-project-overview)
[![Key Features](https://img.shields.io/badge/✨_Key_Features-6f42c1?style=for-the-badge)](#-key-features)
[![Tech Stack](https://img.shields.io/badge/🛠️_Tech_Stack-success?style=for-the-badge)](#-tech-stack)
[![Architecture](https://img.shields.io/badge/🏗️_Architecture-orange?style=for-the-badge)](#-technical-architecture)
[![Installation](https://img.shields.io/badge/🚀_Installation-red?style=for-the-badge)](#-installation--getting-started)
[![Contact](https://img.shields.io/badge/📩_Contact-lightgrey?style=for-the-badge)](#-contact)

---

[![Python Version](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Medical AI](https://img.shields.io/badge/Healthcare-AI-FF4B4B?style=flat-square)](https://en.wikipedia.org/wiki/Artificial_intelligence_in_healthcare)
[![License: MIT](https://img.shields.io/badge/License-MIT-4caf50?style=flat-square)](https://opensource.org/licenses/MIT)

**Harnessing clinical data to predict cardiac risks with high-fidelity Machine Learning.**

</div>

---

## 📖 Project Overview

The **HeartGuard Classification System** is a diagnostic-focused machine learning solution designed to identify heart attack risks based on physiological indicators. Developed as part of the **Codiom** initiative, this project implements a rigorous pipeline—from raw clinical data processing to production-ready model deployment.

By analyzing critical medical markers such as blood pressure, cholesterol levels, and heart rate, the system categorizes patients into risk tiers, providing healthcare professionals with a data-driven secondary opinion.

---

## ✨ Key Features

* **🔍 Clinical EDA Pipeline:** Visualizing feature distributions (age, sex, chest pain type) and their direct impact on cardiac health outcomes.
* **🛠️ Advanced Medical Data Preprocessing:**
    * **Handling Imbalance:** Strategies to ensure fair prediction across different patient demographics.
    * **Statistical Scaling:** Robust standardization of skewed medical metrics using `StandardScaler`.
    * **Feature Selection:** Identifying the most significant clinical predictors to reduce model noise.
* **🤖 Optimized Classification Engine:** Utilizing a suite of algorithms (Logistic Regression, Random Forest, or SVM) optimized for high **Recall**—crucial in medical diagnostics.
* **💾 Model Persistence:** Automated serialization of the trained classifier for real-time risk assessment in clinical environments.
* **📊 Error Analysis:** Comprehensive evaluation through confusion matrices to minimize false negatives in cardiac risk detection.

---

## 🛠️ Tech Stack

| Category | Technology | Usage |
| :--- | :--- | :--- |
| **Development** | **Python 3.9+** | Mathematical logic and framework orchestration. |
| **Data Engine** | **Pandas / NumPy** | Clinical data manipulation and cleaning. |
| **ML Framework** | **Scikit-Learn** | Model training, cross-validation, and metrics. |
| **Visualization** | **Matplotlib / Seaborn** | Clinical trend analysis and performance plotting. |
| **Deployment** | **Joblib / Pickle** | Fast serialization for inference ready models. |

---

## 🏗️ Technical Architecture

The system utilizes a structured **Classification Pipeline** to ensure deterministic and reproducible diagnostic results.



### Mathematical Validation (Metrics)

In medical AI, precision and sensitivity are paramount. The model is strictly validated using:

* **Accuracy Score:** Overall percentage of correct classifications.
* **Recall (Sensitivity):** Critical metric for minimizing missed cardiac events.
  $$Recall = \frac{TP}{TP + FN}$$
* **F1-Score:** Harmonic mean of precision and recall for balanced evaluation.
  $$F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$

---

## 📂 Project Structure

```bash
.
├── 📁 data/
│   └── Heart.csv            # Anonymized clinical dataset
├── 📄 main.py               # Classification Pipeline (EDA -> Train -> Export)
├── 📄 test_model.py         # Script for individual risk predictions
├── 📁 models/
│   ├── classifier.pkl       # Serialized Intelligence Engine
│   └── scaler.pkl           # Pre-fitted Clinical Parameters
├── 📄 requirements.txt      # System dependencies
└── 📄 README.md             # Documentation
```

## 🚀 Installation & Getting Started

### 1. Environment Setup

```bash
# Clone the repository
git clone [https://github.com/BerattCelikk/Heart_Attack_Classficiation.git](https://github.com/BerattCelikk/Heart_Attack_Classficiation.git)
cd Heart_Attack_Classficiation

# Initialize environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Execution
Train the model from scratch:
```bash
python main.py

```
Test the model on new data:
```bash
python test_model.py
```

## 🗺️ Roadmap

- [ ] Explainable AI (XAI): Integrating SHAP/LIME to explain why the model predicts a specific risk level for a patient.
- [ ] Deep Learning Integration: Implementing ANN (Artificial Neural Networks) for potentially higher accuracy in complex patterns.
- [ ] Web Integration: Developing a patient dashboard using FastAPI and React for remote monitoring.
- [ ] API Documentation: Full Open API specification for laboratory integrations.

---

<div align="center" id="contact">

Architected with precision by Berat Erol Çelik Founder of Codiom

Software Engineering @ Istanbul Aydın University

</div>


















