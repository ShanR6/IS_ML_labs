import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

feature_names = diabetes.feature_names
correlations = []

for i in range(X.shape[1]):
    correlation = np.corrcoef(X[:, i], y)[0, 1]
    correlations.append(abs(correlation))

selected_feature_index = np.argmax(correlations)
X_selected = X[:, selected_feature_index].reshape(-1, 1)
selected_feature_name = feature_names[selected_feature_index]

X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)

sklearn_model = LinearRegression()
sklearn_model.fit(X_train, y_train)
sklearn_y_pred = sklearn_model.predict(X_test)

X_train_flat = X_train.flatten()
X_mean = np.mean(X_train_flat)
y_mean = np.mean(y_train)

numerator = np.sum((X_train_flat - X_mean) * (y_train - y_mean))
denominator = np.sum((X_train_flat - X_mean) ** 2)
custom_coef = numerator / denominator
custom_intercept = y_mean - custom_coef * X_mean

custom_y_pred = custom_intercept + custom_coef * X_test.flatten()

print("Выбранный признак:", selected_feature_name)
print("Scikit-Learn коэффициент:", sklearn_model.coef_[0])
print("Scikit-Learn интерсепт:", sklearn_model.intercept_)
print("Пользовательский коэффициент:", custom_coef)
print("Пользовательский интерсепт:", custom_intercept)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(X_train, y_train, color='blue', alpha=0.5)
plt.scatter(X_test, y_test, color='green', alpha=0.5)
x_line = np.linspace(X_selected.min(), X_selected.max(), 100).reshape(-1, 1)
y_line_sklearn = sklearn_model.predict(x_line)
plt.plot(x_line, y_line_sklearn, color='red', linewidth=2)
plt.xlabel(selected_feature_name)
plt.ylabel('Disease Progression')
plt.title('Scikit-Learn')

plt.subplot(1, 3, 2)
plt.scatter(X_train, y_train, color='blue', alpha=0.5)
plt.scatter(X_test, y_test, color='green', alpha=0.5)
y_line_custom = custom_intercept + custom_coef * x_line.flatten()
plt.plot(x_line, y_line_custom, color='orange', linewidth=2)
plt.xlabel(selected_feature_name)
plt.ylabel('Disease Progression')
plt.title('Пользовательская реализация')

plt.subplot(1, 3, 3)
plt.scatter(X_train, y_train, color='blue', alpha=0.5, label='Train')
plt.scatter(X_test, y_test, color='green', alpha=0.5, label='Test')
plt.plot(x_line, y_line_sklearn, color='red', linewidth=2, label='Scikit-Learn')
plt.plot(x_line, y_line_custom, color='orange', linewidth=2, label='Custom')
plt.xlabel(selected_feature_name)
plt.ylabel('Disease Progression')
plt.title('Сравнение')
plt.legend()

plt.tight_layout()
plt.show()

results_df = pd.DataFrame({
    'True Value': y_test,
    'Scikit-Learn Prediction': sklearn_y_pred,
    'Custom Prediction': custom_y_pred,
    'Scikit-Learn Error': y_test - sklearn_y_pred,
    'Custom Error': y_test - custom_y_pred
})

print("\nТаблица предсказаний:")
print(results_df.head(10).to_string())