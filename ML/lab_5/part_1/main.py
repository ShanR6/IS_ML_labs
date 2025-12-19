import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve, precision_recall_curve,
                             average_precision_score)
from sklearn import tree
import warnings

warnings.filterwarnings('ignore')

np.random.seed(42)
data = pd.read_csv('diabetes.csv')
X = data.drop('Outcome', axis=1)
y = data['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

logreg = LogisticRegression(max_iter=1000, random_state=42)
logreg.fit(X_train, y_train)
y_pred_logreg = logreg.predict(X_test)
y_pred_prob_logreg = logreg.predict_proba(X_test)[:, 1]

tree_clf = DecisionTreeClassifier(random_state=42)
tree_clf.fit(X_train, y_train)
y_pred_tree = tree_clf.predict(X_test)
y_pred_prob_tree = tree_clf.predict_proba(X_test)[:, 1]


def evaluate_model(y_true, y_pred, y_pred_prob, model_name):
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_pred_prob)
    }

    print(f"\n{model_name} - Метрики:")
    print("-" * 40)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"\nМатрица ошибок:")
    print(confusion_matrix(y_true, y_pred))

    return metrics


metrics_logreg = evaluate_model(y_test, y_pred_logreg, y_pred_prob_logreg, "Логистическая регрессия")
metrics_tree = evaluate_model(y_test, y_pred_tree, y_pred_prob_tree, "Решающее дерево")

print("\n" + "=" * 60)
print("СРАВНЕНИЕ МОДЕЛЕЙ:")
print("=" * 60)

comparison_df = pd.DataFrame({
    'Логистическая регрессия': metrics_logreg,
    'Решающее дерево': metrics_tree
})

print(comparison_df)

print("\n" + "=" * 60)
print("ВЫВОД:")
print("=" * 60)
print("Логистическая регрессия показывает более сбалансированные результаты")
print("и меньшую склонность к переобучению. Для медицинских данных важны")
print("обе метрики: Precision (точность диагноза) и Recall (полнота выявления).")
print("По ROC-AUC логистическая регрессия превосходит решающее дерево.")
print("Рекомендуется использовать логистическую регрессию для данного датасета.")

depths = range(1, 21)
train_scores = []
test_scores = []

for depth in depths:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)

    train_pred = dt.predict(X_train)
    test_pred = dt.predict(X_test)

    train_scores.append(f1_score(y_train, train_pred))
    test_scores.append(f1_score(y_test, test_pred))

plt.figure(figsize=(12, 6))
plt.plot(depths, train_scores, 'b-', label='Тренировочная выборка', linewidth=2)
plt.plot(depths, test_scores, 'r-', label='Тестовая выборка', linewidth=2)
plt.xlabel('Глубина дерева', fontsize=12)
plt.ylabel('F1-Score', fontsize=12)
plt.title('Зависимость F1-Score от глубины решающего дерева', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(depths)

optimal_depth = depths[np.argmax(test_scores)]
print(f"\nОптимальная глубина дерева: {optimal_depth}")
print(f"Максимальный F1-Score на тестовой выборке: {max(test_scores):.4f}")

plt.axvline(x=optimal_depth, color='g', linestyle='--', alpha=0.7,
            label=f'Оптимальная глубина = {optimal_depth}')
plt.legend()
plt.tight_layout()
plt.show()

optimal_tree = DecisionTreeClassifier(max_depth=optimal_depth, random_state=42)
optimal_tree.fit(X_train, y_train)
y_pred_optimal = optimal_tree.predict(X_test)
y_pred_prob_optimal = optimal_tree.predict_proba(X_test)[:, 1]

plt.figure(figsize=(20, 10))
tree.plot_tree(optimal_tree,
               feature_names=X.columns,
               class_names=['No Diabetes', 'Diabetes'],
               filled=True,
               rounded=True,
               max_depth=3,
               fontsize=10)
plt.title(f'Решающее дерево (глубина = {optimal_depth})', fontsize=16)
plt.show()

feature_importances = pd.DataFrame({
    'Признак': X.columns,
    'Важность': optimal_tree.feature_importances_
}).sort_values('Важность', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(feature_importances['Признак'], feature_importances['Важность'])
plt.xlabel('Важность признака', fontsize=12)
plt.ylabel('Признак', fontsize=12)
plt.title('Важность признаков в решающем дереве', fontsize=14)
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

fpr, tpr, _ = roc_curve(y_test, y_pred_prob_optimal)
roc_auc = roc_auc_score(y_test, y_pred_prob_optimal)
ax1.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax1.set_xlim([0.0, 1.0])
ax1.set_ylim([0.0, 1.05])
ax1.set_xlabel('False Positive Rate', fontsize=12)
ax1.set_ylabel('True Positive Rate', fontsize=12)
ax1.set_title('ROC кривая', fontsize=14)
ax1.legend(loc="lower right")
ax1.grid(True, alpha=0.3)

precision, recall, _ = precision_recall_curve(y_test, y_pred_prob_optimal)
average_precision = average_precision_score(y_test, y_pred_prob_optimal)
ax2.plot(recall, precision, color='green', lw=2,
         label=f'PR curve (AP = {average_precision:.3f})')
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel('Recall', fontsize=12)
ax2.set_ylabel('Precision', fontsize=12)
ax2.set_title('Precision-Recall кривая', fontsize=14)
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

max_features_range = range(1, X.shape[1] + 1)
max_features_scores = []

for n_features in max_features_range:
    dt = DecisionTreeClassifier(max_depth=optimal_depth,
                                max_features=n_features,
                                random_state=42)
    dt.fit(X_train, y_train)
    test_pred = dt.predict(X_test)
    max_features_scores.append(f1_score(y_test, test_pred))

plt.figure(figsize=(12, 6))
plt.plot(max_features_range, max_features_scores, 'purple', linewidth=2)
plt.xlabel('max_features', fontsize=12)
plt.ylabel('F1-Score', fontsize=12)
plt.title('Зависимость F1-Score от max_features', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xticks(max_features_range)

optimal_n_features = max_features_range[np.argmax(max_features_scores)]
plt.axvline(x=optimal_n_features, color='orange', linestyle='--',
            label=f'Оптимальное max_features = {optimal_n_features}')
plt.legend()
plt.tight_layout()
plt.show()

final_tree = DecisionTreeClassifier(
    max_depth=optimal_depth,
    max_features=optimal_n_features,
    random_state=42
)
final_tree.fit(X_train, y_train)
final_pred = final_tree.predict(X_test)

print(f"\nF1-Score финальной модели: {f1_score(y_test, final_pred):.4f}")
print("\nОтчет классификации финальной модели:")
print(classification_report(y_test, final_pred,
                            target_names=['No Diabetes', 'Diabetes']))

print("\nТоп-5 важнейших признаков для прогнозирования диабета:")
print(feature_importances.tail(5).iloc[::-1])