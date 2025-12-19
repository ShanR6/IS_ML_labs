import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def read_data(filepath):
    df = pd.read_csv(filepath)
    return df


def select_columns(df):
    print("Доступные данные:")
    for i, col in enumerate(df.columns):
        print(f"{i + 1}. {col}")

    while True:
        try:
            x_choice = int(input(f"\nВыбери номер столбца для X (1-{len(df.columns)}): ")) - 1
            if 0 <= x_choice < len(df.columns):
                X_column = df.columns[x_choice]
                break
            else:
                print("Неверный номер. Попробуй ещё")
        except ValueError:
            print("Введи число")

    while True:
        try:
            y_choice = int(input(f"Выбери номер столбца для y (1-{len(df.columns)}): ")) - 1
            if 0 <= y_choice < len(df.columns) and y_choice != x_choice:
                y_column = df.columns[y_choice]
                break
            elif y_choice == x_choice:
                print("Нельзя выбрать один и тот же столбец")
            else:
                print("Неверный номер, попробуй ещё")
        except ValueError:
            print("Введи число")

    X = df[X_column].values.reshape(-1, 1)
    y = df[y_column].values

    print(f"\nВыбрано: X = '{X_column}', y = '{y_column}'")

    return X, y, X_column, y_column


def calculate_statistics(df, X_column, y_column):
    print("\n" + "=" * 50)
    print("Статистическая информация")
    print("=" * 50)

    for col in [X_column, y_column]:
        data = df[col]
        print(f"\nСтолбец: {col}")
        print(f"  Количество: {len(data)}")
        print(f"  Минимум: {data.min():.2f}")
        print(f"  Максимум: {data.max():.2f}")
        print(f"  Среднее: {data.mean():.2f}")
        print(f"  Стандартное отклонение: {data.std():.2f}")


def fit_linear_regression(X, y):
    X_mean = np.mean(X)
    y_mean = np.mean(y)

    numerator = np.sum((X - X_mean) * (y - y_mean))
    denominator = np.sum((X - X_mean) ** 2)

    b1 = numerator / denominator
    b0 = y_mean - b1 * X_mean

    predictions = b0 + b1 * X
    errors = y - predictions.flatten()

    return b0, b1, predictions, errors


def calculate_r2(y, errors):
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - (ss_res / ss_tot)


def visualize_results(X, y, X_column, y_column, b0, b1, predictions, errors):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].scatter(X, y, color='blue', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel(X_column)
    axes[0].set_ylabel(y_column)
    axes[0].set_title('1. Исходные данные')
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(X, y, color='blue', alpha=0.7, edgecolor='black', label='Данные')
    x_range = np.array([X.min(), X.max()])
    y_range = b0 + b1 * x_range
    axes[1].plot(x_range, y_range, color='red', linewidth=3, label=f'y = {b0:.2f} + {b1:.2f}x')
    axes[1].set_xlabel(X_column)
    axes[1].set_ylabel(y_column)
    axes[1].set_title('2. Линейная регрессия')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(X, y, color='blue', alpha=0.7, edgecolor='black')
    axes[2].plot(x_range, y_range, color='red', linewidth=2)

    for xi, yi, y_pred, error in zip(X.flatten(), y, predictions.flatten(), errors):
        left = min(xi, xi)
        bottom = min(yi, y_pred)
        height = abs(error)
        width = 0.2

        rect = patches.Rectangle(
            (left - width / 2, bottom), width, height,
            linewidth=1, edgecolor='orange', facecolor='yellow', alpha=0.3
        )
        axes[2].add_patch(rect)

        axes[2].plot([xi, xi], [yi, y_pred], 'g--', alpha=0.5, linewidth=0.8)

    axes[2].set_xlabel(X_column)
    axes[2].set_ylabel(y_column)
    axes[2].set_title('3. Квадраты ошибок')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


print("Анализ линейной регрессии")

filepath = "student_scores.csv"

try:
    df = read_data(filepath)
    X, y, X_column, y_column = select_columns(df)
    calculate_statistics(df, X_column, y_column)

    b0, b1, predictions, errors = fit_linear_regression(X, y)

    print(f"\nУравнение регрессии: y = {b0:.4f} + {b1:.4f} * x")
    print(f"Коэффициент детерминации (R²): {calculate_r2(y, errors):.4f}")
    print(f"Сумма квадратов ошибок: {np.sum(errors ** 2):.4f}")

    visualize_results(X, y, X_column, y_column, b0, b1, predictions, errors)

except FileNotFoundError:
    print(f"Файл '{filepath}' не найден")
except Exception as e:
    print(f"Ошибка: {e}")