import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_classification

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['species'] = y
df['species_name'] = [target_names[i] for i in y]

print("Датасет Iris загружен. Размер:", X.shape)
print("Классы:", target_names)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for i, species in enumerate(target_names):
    plt.scatter(X[y == i, 0], X[y == i, 1], label=species, alpha=0.7)
plt.xlabel('sepal length (cm)')
plt.ylabel('sepal width (cm)')
plt.title('Зависимость: sepal length - sepal width')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
for i, species in enumerate(target_names):
    plt.scatter(X[y == i, 2], X[y == i, 3], label=species, alpha=0.7)
plt.xlabel('petal length (cm)')
plt.ylabel('petal width (cm)')
plt.title('Зависимость: petal length - petal width')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n2. Построение pairplot с использованием seaborn...")
sns.pairplot(df, hue='species_name', palette='Set1', diag_kind='kde')
plt.suptitle('Pairplot датасета Iris', y=1.02)
plt.show()

print("\n3. Подготовка двух датасетов...")

mask1 = (y == 0) | (y == 1)
X1 = X[mask1]
y1 = y[mask1]

mask2 = (y == 1) | (y == 2)
X2 = X[mask2]
y2 = y[mask2]

print(f"Первый датасет (setosa + versicolor): {X1.shape}")
print(f"Второй датасет (versicolor + virginica): {X2.shape}")


def perform_logistic_regression(X_data, y_data, dataset_name):
    print(f"\n{'=' * 60}")
    print(f"Логистическая регрессия для {dataset_name}")
    print('=' * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X_data, y_data, test_size=0.3, random_state=42, stratify=y_data
    )

    print(f"Размер обучающей выборки: {X_train.shape}")
    print(f"Размер тестовой выборки: {X_test.shape}")

    clf = LogisticRegression(random_state=0, max_iter=200)

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    accuracy = clf.score(X_test, y_test)
    print(f"Точность модели на тестовых данных: {accuracy:.4f}")

    print(f"Коэффициенты модели: {clf.coef_}")
    print(f"Пересечение: {clf.intercept_}")

    return clf, X_train, X_test, y_train, y_test, y_pred, accuracy


clf1, X_train1, X_test1, y_train1, y_test1, y_pred1, acc1 = perform_logistic_regression(
    X1, y1, "первого датасета (setosa + versicolor)"
)

clf2, X_train2, X_test2, y_train2, y_test2, y_pred2, acc2 = perform_logistic_regression(
    X2, y2, "второго датасета (versicolor + virginica)"
)

print("\n" + "=" * 60)
print("Сравнение результатов классификации:")
print(f"Точность для первого датасета (setosa + versicolor): {acc1:.4f}")
print(f"Точность для второго датасета (versicolor + virginica): {acc2:.4f}")
print("=" * 60)

print("\n\n9. Генерация синтетического датасета и бинарная классификация")

X_synth, y_synth = make_classification(
    n_samples=1000,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    random_state=1,
    n_clusters_per_class=1
)

print(f"Сгенерированный датасет: {X_synth.shape}")
print(f"Метки классов: {np.unique(y_synth)}")

plt.figure(figsize=(8, 6))
plt.scatter(X_synth[:, 0], X_synth[:, 1], c=y_synth, cmap='viridis', alpha=0.7, edgecolors='k')
plt.xlabel('Признак 1')
plt.ylabel('Признак 2')
plt.title('Сгенерированный датасет для бинарной классификации')
plt.colorbar(label='Класс')
plt.grid(True, alpha=0.3)
plt.show()

clf_synth, X_train_synth, X_test_synth, y_train_synth, y_test_synth, y_pred_synth, acc_synth = perform_logistic_regression(
    X_synth, y_synth, "синтетического датасета"
)


def plot_decision_boundary(X, y, model, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap='viridis')
    plt.xlabel('Признак 1')
    plt.ylabel('Признак 2')
    plt.title(title)
    plt.colorbar(label='Класс')
    plt.grid(True, alpha=0.3)
    plt.show()


print("\nВизуализация разделяющей границы для синтетического датасета...")
plot_decision_boundary(X_test_synth, y_test_synth, clf_synth,
                       "Разделяющая граница логистической регрессии (тестовые данные)")

print("\n" + "=" * 60)
print("ИТОГОВЫЙ ОТЧЕТ")
print("=" * 60)
print("1. Первый датасет (setosa + versicolor):")
print(f"   - Точность: {acc1:.4f}")
print(f"   - Setosa хорошо отделяется от versicolor")

print("\n2. Второй датасет (versicolor + virginica):")
print(f"   - Точность: {acc2:.4f}")
print(f"   - Классы сложнее разделить, точность ниже")

print("\n3. Синтетический датасет:")
print(f"   - Точность: {acc_synth:.4f}")
print(f"   - Логистическая регрессия эффективно работает")

print("\nВыводы:")
print("- Класс setosa хорошо отделим от других классов")
print("- Классы versicolor и virginica частично перекрываются")
print("- Логистическая регрессия хорошо справляется с бинарной классификацией")
print("=" * 60)