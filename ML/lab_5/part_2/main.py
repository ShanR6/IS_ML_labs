import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import time
from xgboost import XGBClassifier

# Настройка отображения русских шрифтов в matplotlib
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

data = pd.read_csv('diabetes.csv')
X = data.drop('Outcome', axis=1)
y = data['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 1. Анализ влияния глубины дерева на точность Random Forest
rf_depth_results = []
depth_values = range(1, 31)
for depth in depth_values:
    model = RandomForestClassifier(max_depth=depth, random_state=42, n_estimators=100)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rf_depth_results.append(accuracy_score(y_test, pred))

plt.figure(figsize=(10,5))
plt.plot(depth_values, rf_depth_results, marker='o')
plt.title('Random Forest: Зависимость точности от максимальной глубины')
plt.xlabel('Максимальная глубина')
plt.ylabel('Точность')
plt.grid()
plt.show()

# 2. Анализ влияния количества признаков на точность Random Forest
rf_features_results = []
feature_values = range(1, len(X.columns)+1)
for features in feature_values:
    model = RandomForestClassifier(max_features=features, random_state=42, n_estimators=100)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rf_features_results.append(accuracy_score(y_test, pred))

plt.figure(figsize=(10,5))
plt.plot(feature_values, rf_features_results, marker='o')
plt.title('Random Forest: Зависимость точности от количества признаков')
plt.xlabel('Максимальное количество признаков')
plt.ylabel('Точность')
plt.grid()
plt.show()

# 3. Анализ влияния количества деревьев на точность и время обучения
rf_trees_results = []
time_results = []
tree_values = [1, 5, 10, 50, 100, 150, 200, 250, 300]
for trees in tree_values:
    start = time.time()
    model = RandomForestClassifier(n_estimators=trees, random_state=42)
    model.fit(X_train, y_train)
    end = time.time()
    pred = model.predict(X_test)
    rf_trees_results.append(accuracy_score(y_test, pred))
    time_results.append(end - start)

fig, ax1 = plt.subplots(figsize=(10,5))
ax1.plot(tree_values, rf_trees_results, 'b-', marker='o')
ax1.set_xlabel('Количество деревьев')
ax1.set_ylabel('Точность', color='b')
ax1.tick_params('y', colors='b')
ax2 = ax1.twinx()
ax2.plot(tree_values, time_results, 'r-', marker='s')
ax2.set_ylabel('Время обучения (сек)', color='r')
ax2.tick_params('y', colors='r')
plt.title('Random Forest: Зависимость точности и времени обучения от количества деревьев')
plt.grid()
plt.show()

# 4. Сравнение XGBoost и Random Forest
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
start_xgb = time.time()
xgb_model.fit(X_train, y_train)
end_xgb = time.time()
xgb_pred = xgb_model.predict(X_test)
xgb_accuracy = accuracy_score(y_test, xgb_pred)
xgb_time = end_xgb - start_xgb

rf_final_model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
start_rf = time.time()
rf_final_model.fit(X_train, y_train)
end_rf = time.time()
rf_pred = rf_final_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_time = end_rf - start_rf

print(f'XGBoost - Точность: {xgb_accuracy:.4f}, Время обучения: {xgb_time:.2f} сек')
print(f'Random Forest - Точность: {rf_accuracy:.4f}, Время обучения: {rf_time:.2f} сек')