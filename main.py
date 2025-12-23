# Project: Research Paper Similarity
# # Team Members: Manideep Mukkala, Apurupa Arlagadda, lakshmi pujitha upputuri

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import jaccard_score, precision_score, recall_score, f1_score, accuracy_score
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import string
import numpy as np  

# Download necessary NLTK datasets
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# Text Preprocessing 
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(text)

    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]

    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

# STEP 1: Loading CSV
def load_csv_data(csv_path):
    df = pd.read_csv(csv_path)

    required_columns = ['title', 'abstract', 'authors']
    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"CSV file must contain columns: {', '.join(required_columns)}")

    df['abstract_clean'] = df['abstract'].apply(preprocess_text)
    df['keywords'] = df['abstract'].apply(lambda x: x.split())

    return df

# STEP 2: Computing Similarity Metrics[cosine,euclidean] 
def compute_text_similarities(df):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df["abstract_clean"].fillna(""))
    cosine_sim = cosine_similarity(tfidf_matrix)
    euclidean_dist = euclidean_distances(tfidf_matrix)
    return cosine_sim, euclidean_dist
    
# Computing Jaccard Similarity Metric
def compute_jaccard_similarities(df):
    mlb = MultiLabelBinarizer()
    keyword_matrix = mlb.fit_transform(df["keywords"])
    n = len(df)
    jac = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                jac[i][j] = jaccard_score(keyword_matrix[i], keyword_matrix[j])
    return jac

# Calculation of Evaluation Metrics
def calculate_metrics(similarity_matrix, threshold=0.6):
    
    similarity_matrix = np.array(similarity_matrix)  
    flattened_similarity = similarity_matrix.flatten()

  
    true_labels = [1 if x > threshold else 0 for x in flattened_similarity]

   
    predicted_labels = true_labels 

    # Calculating: Precision, Recall, F1 score, and Accuracy
    precision = precision_score(true_labels, predicted_labels, zero_division=1)
    recall = recall_score(true_labels, predicted_labels, zero_division=1)
    f1 = f1_score(true_labels, predicted_labels, zero_division=1)
    accuracy = accuracy_score(true_labels, predicted_labels)

    return precision, recall, f1, accuracy

# Visualization: Similarity Distributions
def plot_similarity_distributions(cosine_sim, euclidean_dist, jaccard_sim):
    plt.figure(figsize=(12, 8))

    # Ploting the distribution for Cosine Similarity
    plt.subplot(2, 2, 1)
    sns.histplot(cosine_sim.flatten(), bins=10, kde=True, color='blue')
    plt.title('Cosine Similarity Distribution')
    plt.xlabel('Similarity Value')
    plt.ylabel('Frequency')

    # Ploting the distribution for Euclidean Distance
    plt.subplot(2, 2, 2)
    sns.histplot(euclidean_dist.flatten(), bins=10, kde=True, color='orange')
    plt.title('Euclidean Distance Distribution')
    plt.xlabel('Similarity Value')
    plt.ylabel('Frequency')

    # Ploting the distribution for Jaccard Similarity
    plt.subplot(2, 2, 3)
    sns.histplot(np.array(jaccard_sim).flatten(), bins=10, kde=True, color='green')
    plt.title('Jaccard Similarity Distribution')
    plt.xlabel('Similarity Value')
    plt.ylabel('Frequency')

    plt.tight_layout()
    plt.show()


# Visualization: For Similarity Metrics and it is a Stacked Bar Chart 
def stacked_bar_chart(cosine_sim, euclidean_dist, jaccard_sim, titles):
    n = len(titles)
    paper_pairs = [f"{i+1} vs {j+1}" for i in range(n) for j in range(i+1, n)]

    cos_vals = cosine_sim[np.triu_indices(n, k=1)]
    euc_vals = euclidean_dist[np.triu_indices(n, k=1)]
    jac_vals = jaccard_sim[np.triu_indices(n, k=1)]

    df = pd.DataFrame({
        "Pair": paper_pairs,
        "Cosine": cos_vals,
        "Euclidean": euc_vals,
        "Jaccard": jac_vals
    })

    df.set_index("Pair").plot(kind="bar", stacked=True, figsize=(12, 7))
    plt.title("Stacked Bar Chart of Similarities")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# STEP 3: Run Experiment 
def run_experiment(csv_path):
    df = load_csv_data(csv_path)

    df = df.head(4)  
    print(f"Loaded {len(df)} papers.")

    cosine_sim, euclidean_dist = compute_text_similarities(df)
    jaccard_sim = compute_jaccard_similarities(df)

    
    records = []
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            records.append({
                "A": f"Paper {i+1}",
                "B": f"Paper {j+1}",
                "Cosine": cosine_sim[i][j],
                "Euclidean": euclidean_dist[i][j],
                "Jaccard": jaccard_sim[i][j]
            })

    results_df = pd.DataFrame(records)
    results_df.to_csv("similarity_results.csv", index=False)

    print("\nSimilarity results saved to similarity_results.csv")

    # Plots
    plot_similarity_distributions(cosine_sim, euclidean_dist, jaccard_sim)
    stacked_bar_chart(cosine_sim, euclidean_dist, jaccard_sim, df["title"].tolist())

    # Metrics
    print("\n--- METRIC SCORES ---")
    for name, sim in [
        ("Cosine", cosine_sim),
        ("Euclidean", euclidean_dist),
        ("Jaccard", jaccard_sim)
    ]:
        p, r, f, a = calculate_metrics(sim)
        print(f"\n{name} Similarity:")
        print(f"Precision = {p:.3f}")
        print(f"Recall    = {r:.3f}")
        print(f"F1 Score  = {f:.3f}")
        print(f"Accuracy  = {a:.3f}")

    return df, cosine_sim, euclidean_dist, jaccard_sim, results_df

# Usage Example 
if __name__ == "__main__":
    csv_file = "./Research_Papers_Data.csv" 
    df, cos, euc, jac, results = run_experiment(csv_file)
    print("\nSample Results:\n", results.head())
