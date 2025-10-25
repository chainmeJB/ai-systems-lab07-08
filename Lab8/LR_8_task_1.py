import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, linear_model, metrics
from sklearn.model_selection import train_test_split

# 1. Завантаження даних про діабет
diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

# 2. Розділення на навчальну та тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=2)

# 3. Лінійна регресія
regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)
y_pred = regr.predict(X_test)

# 4. Метрики
print("Коефіцієнти:", regr.coef_)
print("Перетин:", regr.intercept_)
print("R2:", metrics.r2_score(y_test, y_pred))
print("MAE:", metrics.mean_absolute_error(y_test, y_pred))
print("MSE:", metrics.mean_squared_error(y_test, y_pred))

# 5. Побудова графіка
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, color="blue", label="Передбачення")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         "r--", lw=2, label="Ідеальна лінія")
plt.xlabel("Реальні значення")
plt.ylabel("Передбачені значення")
plt.title("Регресія набору diabetes (Завдання 8.1)")
plt.legend()
plt.show()
