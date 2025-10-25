import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline

# 1. Генерація даних
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.6 * X ** 2 + X + 2 + np.random.randn(m, 1)

# 2. Функція для побудови кривих навчання
def plot_learning_curves(model, X, y, title):
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5, scoring='neg_mean_squared_error', random_state=42
    )
    train_errors = -train_scores.mean(axis=1)
    val_errors = -val_scores.mean(axis=1)

    plt.plot(train_sizes, train_errors, "o-", color="blue", label="Навчальна помилка")
    plt.plot(train_sizes, val_errors, "o-", color="red", label="Перевірочна помилка")
    plt.title(title)
    plt.xlabel("Розмір навчальної вибірки")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)

# 3. Лінійна регресія
plt.figure(figsize=(7, 5))
lin_reg = LinearRegression()
plot_learning_curves(lin_reg, X, y, "Криві навчання — Лінійна регресія (Варіант 2)")
plt.show()

# 4. Поліноміальна регресія (2-й ступінь)
plt.figure(figsize=(7, 5))
poly2_reg = Pipeline([
    ("poly_features", PolynomialFeatures(degree=2, include_bias=False)),
    ("lin_reg", LinearRegression())
])
plot_learning_curves(poly2_reg, X, y, "Криві навчання — Поліноміальна регресія (2-й ступінь)")
plt.show()

# 5. Поліноміальна регресія (10-й ступінь)
plt.figure(figsize=(7, 5))
poly10_reg = Pipeline([
    ("poly_features", PolynomialFeatures(degree=10, include_bias=False)),
    ("lin_reg", LinearRegression())
])
plot_learning_curves(poly10_reg, X, y, "Криві навчання — Поліноміальна регресія (10-й ступінь)")
plt.show()
