import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.datasets import load_iris

# Load dataset Iris
data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
df['species'] = df['target'].apply(lambda x: data.target_names[x])

# EDA - Lihat data pertama
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# EDA - Statistik deskriptif
print("\nDescriptive Statistics:")
print(df.describe())

# EDA - Cek missing values
print("\nMissing Values:")
print(df.isnull().sum())

# EDA - Visualisasi distribusi
plt.figure(figsize=(12, 8))
for i, feature in enumerate(data.feature_names):
    plt.subplot(2, 2, i+1)
    for target in range(3):
        plt.hist(df[df['target'] == target][feature], alpha=0.7, label=data.target_names[target])
    plt.title(f'Distribution of {feature}')
    plt.legend()
plt.tight_layout()
plt.show()

# EDA - Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df[data.feature_names].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Pisahkan features dan target
X = df[data.feature_names]
y = df['target']

# Split data training & testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Standardisasi features (penting untuk SVM dan KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Inisialisasi model
models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Support Vector Machine': SVC(probability=True, random_state=42)
}

# Dictionary untuk menyimpan hasil
results = {}

# Training semua model
for name, model in models.items():
    if name in ['K-Nearest Neighbors', 'Support Vector Machine']:
        # Gunakan data yang sudah di-scale untuk KNN dan SVM
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)
    else:
        # Gunakan data original untuk yang lain
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
    
    # Simpan hasil
    results[name] = {
        'model': model,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'accuracy': accuracy_score(y_test, y_pred)
    }
    print(f"{name} Accuracy: {results[name]['accuracy']:.4f}")

    # Fungsi untuk plot confusion matrix
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=data.target_names, 
                yticklabels=data.target_names)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

# Evaluasi setiap model
for name in models.keys():
    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS - {name}")
    print(f"{'='*50}")
    
    y_pred = results[name]['predictions']
    
    # Confusion Matrix
    plot_confusion_matrix(y_test, y_pred, name)
    
    # Classification Report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))
    
    # Accuracy
    print(f"Accuracy: {results[name]['accuracy']:.4f}")

# ROC Curve untuk multiclass (one-vs-rest)
from sklearn.preprocessing import label_binarize

# Binarize output
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
n_classes = y_test_bin.shape[1]

plt.figure(figsize=(10, 8))
for name in models.keys():
    if name in ['K-Nearest Neighbors', 'Support Vector Machine']:
        y_score = results[name]['probabilities']
    else:
        y_score = results[name]['probabilities']
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Plot ROC curves
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f'{name} - {data.target_names[i]} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves for Multiclass Classification')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.show()

# Buat dataframe untuk perbandingan
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[name]['accuracy'] for name in results.keys()]
}).sort_values('Accuracy', ascending=False)

print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
print(comparison_df)

# Visualisasi perbandingan akurasi
plt.figure(figsize=(10, 6))
plt.barh(comparison_df['Model'], comparison_df['Accuracy'], color='skyblue')
plt.xlabel('Accuracy')
plt.title('Model Accuracy Comparison')
plt.xlim(0, 1)
for i, v in enumerate(comparison_df['Accuracy']):
    plt.text(v + 0.01, i, f'{v:.4f}', va='center')
plt.tight_layout()
plt.show()

# Kesimpulan
best_model = comparison_df.iloc[0]['Model']
best_accuracy = comparison_df.iloc[0]['Accuracy']
print(f"\n🎯 KESIMPULAN:")
print(f"Model terbaik adalah: {best_model} dengan akurasi {best_accuracy:.4f}")