import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn import metrics

# 1. Завантаження даних
data = np.loadtxt("data_multivar_regr.txt", delimiter=",")
X = data[:, :-1]
y = data[:, -1]

# 2. Розбиття на навчальну і тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2)

# 3. Лінійна регресія
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred_lin = lin_reg.predict(X_test)

print("=== Лінійна регресія ===")
print("MAE:", metrics.mean_absolute_error(y_test, y_pred_lin))
print("MSE:", metrics.mean_squared_error(y_test, y_pred_lin))
print("MedAE:", metrics.median_absolute_error(y_test, y_pred_lin))
print("Explained variance:", metrics.explained_variance_score(y_test, y_pred_lin))
print("R2 score:", metrics.r2_score(y_test, y_pred_lin))

# 4. Поліноміальна регресія (ступінь 10)
poly = PolynomialFeatures(degree=10)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)
poly_reg = LinearRegression()
poly_reg.fit(X_poly_train, y_train)
y_pred_poly = poly_reg.predict(X_poly_test)

print("\n=== Поліноміальна регресія (ступінь 10) ===")
print("MAE:", metrics.mean_absolute_error(y_test, y_pred_poly))
print("MSE:", metrics.mean_squared_error(y_test, y_pred_poly))
print("MedAE:", metrics.median_absolute_error(y_test, y_pred_poly))
print("Explained variance:", metrics.explained_variance_score(y_test, y_pred_poly))
print("R2 score:", metrics.r2_score(y_test, y_pred_poly))

# 5. Перевірка на вибірковій точці
test_point = np.array([[7.66, 6.29, 5.66]])
pred_lin = lin_reg.predict(test_point)
pred_poly = poly_reg.predict(poly.transform(test_point))
print(f"\nПрогноз для {test_point}:")
print(f"  Лінійна регресія → {pred_lin[0]:.2f}")
print(f"  Поліноміальна регресія → {pred_poly[0]:.2f}")

# 6. Візуалізація результатів
plt.figure(figsize=(8, 5))
plt.plot(y_test, label="Справжні значення", marker='o')
plt.plot(y_pred_lin, label="Лінійна модель", marker='x')
plt.plot(y_pred_poly, label="Поліноміальна модель", marker='s')
plt.title("Порівняння моделей (Завдання 7.3)")
plt.legend()
plt.show()
