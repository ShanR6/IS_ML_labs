import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve, roc_curve, auc
from sklearn.preprocessing import LabelEncoder

pd.set_option('display.max_columns', None)
plt.style.use('seaborn-v0_8-darkgrid')

df = pd.read_csv('titanic.csv')
original_size = len(df)

missing_before = df.isnull().sum()
df_clean = df.dropna()
rows_removed_11 = len(df) - len(df_clean)

columns_to_drop = []
for col in df_clean.columns:
    if df_clean[col].dtype == 'object' and col not in ['Sex', 'Embarked']:
        columns_to_drop.append(col)

df_clean = df_clean.drop(columns=columns_to_drop)

sex_mapping = {'male': 0, 'female': 1}
df_clean['Sex'] = df_clean['Sex'].map(sex_mapping)
embarked_mapping = {'C': 1, 'Q': 2, 'S': 3}
df_clean['Embarked'] = df_clean['Embarked'].map(embarked_mapping)

if 'PassengerId' in df_clean.columns:
    df_clean = df_clean.drop(columns=['PassengerId'])

final_size = len(df_clean)
data_loss = (original_size - final_size) / original_size * 100

X = df_clean.drop('Survived', axis=1)
y = df_clean['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"{model_name}:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-score:  {f1:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Погиб', 'Выжил'],
                yticklabels=['Погиб', 'Выжил'])
    plt.ylabel('Истинный класс')
    plt.xlabel('Предсказанный класс')
    plt.title(f'Матрица ошибок - {model_name}')
    plt.show()

    if y_pred_proba is not None:
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.plot(recall_vals, precision_vals, color='darkorange', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'PR-кривая - {model_name}')
        plt.grid(True)

        plt.subplot(1, 3, 2)
        plt.plot(fpr, tpr, color='darkgreen', lw=2, label=f'AUC = {roc_auc:.3f}')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC-кривая - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    return accuracy, precision, recall, f1


print("=" * 60)
print("ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ")
print("=" * 60)
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_metrics = evaluate_model(lr_model, X_train, X_test, y_train, y_test, "Логистическая регрессия")

print("\n" + "=" * 60)
print("МЕТОД ОПОРНЫХ ВЕКТОРОВ (SVM)")
print("=" * 60)
svm_model = SVC(probability=True, random_state=42)
svm_metrics = evaluate_model(svm_model, X_train, X_test, y_train, y_test, "Метод опорных векторов")

print("\n" + "=" * 60)
print("МЕТОД БЛИЖАЙШИХ СОСЕДЕЙ (KNN)")
print("=" * 60)
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_metrics = evaluate_model(knn_model, X_train, X_test, y_train, y_test, "Метод ближайших соседей")

results = pd.DataFrame({
    'Модель': ['Логистическая регрессия', 'Метод опорных векторов', 'Метод ближайших соседей'],
    'Accuracy': [lr_metrics[0], svm_metrics[0], knn_metrics[0]],
    'Precision': [lr_metrics[1], svm_metrics[1], knn_metrics[1]],
    'Recall': [lr_metrics[2], svm_metrics[2], knn_metrics[2]],
    'F1-score': [lr_metrics[3], svm_metrics[3], knn_metrics[3]]
})

print("\n" + "=" * 60)
print("СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)
print(results.to_string(index=False))

plt.figure(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
x = np.arange(len(results['Модель']))
width = 0.2

for i, metric in enumerate(metrics):
    plt.bar(x + i * width, results[metric], width, label=metric)

plt.xlabel('Модели')
plt.ylabel('Значение метрики')
plt.title('Сравнение моделей классификации')
plt.xticks(x + width * 1.5, results['Модель'], rotation=15)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

best_model_idx = results['Accuracy'].idxmax()
print(f"\nНаилучшая модель по Accuracy: {results.loc[best_model_idx, 'Модель']}")
print(f"Accuracy: {results.loc[best_model_idx, 'Accuracy']:.4f}")
print(f"Precision: {results.loc[best_model_idx, 'Precision']:.4f}")
print(f"Recall: {results.loc[best_model_idx, 'Recall']:.4f}")
print(f"F1-score: {results.loc[best_model_idx, 'F1-score']:.4f}")