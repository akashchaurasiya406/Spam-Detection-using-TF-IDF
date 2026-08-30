# 📬 SMS Spam Detection using TF-IDF and Machine Learning

This project implements a complete Natural Language Processing (NLP) pipeline to accurately classify text messages as either **spam** or **ham** using **TF-IDF (Term Frequency-Inverse Document Frequency)** feature extraction and Machine Learning classification algorithms.

---

## 📂 Dataset Overview
* **Source Data:** `SMSSpamCollection.txt`[cite: 1]
* **Structure:** Consists of 5,572 text message rows labeled with their respective categories (`ham` or `spam`)[cite: 1].

---

## 🛠️ Dependencies & Libraries
To run this project, ensure you have the following Python libraries installed:
* `pandas` & `numpy` — For data handling, matrix formatting, and numerical operations[cite: 1].
* `nltk` — For text tokenization, corpus stopwords, and stemming workflows[cite: 1].
* `scikit-learn` — For TF-IDF vectorization, model training pipelines, and evaluation metrics[cite: 1].
* `re` — Regular expression operations for cleaning text strings[cite: 1].

---

## ⚙️ Project Workflow & Methodology

### 1. Data Cleaning & Text Preprocessing
* Strips non-alphabetic characters using regular expressions (`re`)[cite: 1].
* Normalizes text by converting all characters to lowercase[cite: 1].
* Splits reviews into individual tokens and filters out common English stopwords utilizing the `nltk` corpus[cite: 1].
* Applies the `PorterStemmer` algorithm to scale down words to their root or stem forms[cite: 1].

### 2. Feature Extraction via TF-IDF
* Converts preprocessed text documents into weighted numerical feature matrices using `TfidfVectorizer` (capturing term frequency and inverse document frequency importance across the corpus).
* Controls vocabulary complexity by limiting to optimal feature parameters and n-gram ranges (unigrams and bigrams).

### 3. Data Splitting & Model Training
* Encodes categorical text labels into numerical/boolean values[cite: 1].
* Partitions the dataset into training and testing subsets (e.g., an 80/20 split)[cite: 1].
* Trains a robust classification algorithm (such as Multinomial Naive Bayes or alternative machine learning models) on the TF-IDF feature space[cite: 1].

### 4. Evaluation & Results
* Validates model predictions using test set features[cite: 1].
* Evaluates performance through accuracy scores, precision, recall, and F1-score metrics generated via classification reports[cite: 1].
