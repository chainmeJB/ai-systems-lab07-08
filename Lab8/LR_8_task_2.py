import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# 1. Генерація даних (вар 2)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.6 * X ** 2 + X + 2 + np.random.randn(m, 1)

# 2. Побудова лінійної регресії
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_lin_pred = lin_reg.predict(X)

# 3. Побудова поліноміальної регресії (ступінь 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_poly_pred = poly_reg.predict(X_poly)

# 4. Метрики
print("=== Лінійна регресія ===")
print("MSE:", mean_squared_error(y, y_lin_pred))
print("R2:", r2_score(y, y_lin_pred))
print("=== Поліноміальна регресія (2-й ступінь) ===")
print("MSE:", mean_squared_error(y, y_poly_pred))
print("R2:", r2_score(y, y_poly_pred))

# 5. Коефіцієнти
print("\nКоефіцієнти полінома:", poly_reg.coef_)
print("Перетин:", poly_reg.intercept_)

# 6. Графік
plt.figure(figsize=(7, 5))
plt.scatter(X, y, color='blue', label='Згенеровані дані')
plt.plot(np.sort(X, axis=0), lin_reg.predict(np.sort(X, axis=0)), color='red', label='Лінійна модель')
plt.plot(np.sort(X, axis=0), poly_reg.predict(poly.transform(np.sort(X, axis=0))), color='green', label='Поліноміальна модель (2-й ступінь)')
plt.xlabel("X")
plt.ylabel("y")
plt.title("Лінійна та поліноміальна регресії (Завдання 8.2)")
plt.legend()
plt.show()

# 7. Рівняння моделі
print("\nТеоретична модель:  y = 0.6x² + 1.0x + 2 + шум")
print("Отримана модель:   y = {:.2f}x² + {:.2f}x + {:.2f}".format(
    poly_reg.coef_[0][2], poly_reg.coef_[0][1], poly_reg.intercept_[0]
))