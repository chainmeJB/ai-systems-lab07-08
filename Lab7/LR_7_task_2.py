import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics

data = np.loadtxt("data_regr_2.txt", delimiter=",")
X = data[:, 0].reshape(-1, 1)
y = data[:, 1]

# Розбиття
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Модель
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Метрики
mae = metrics.mean_absolute_error(y_test, y_pred)
mse = metrics.mean_squared_error(y_test, y_pred)
r2 = metrics.r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
print("Коефіцієнти:", model.coef_)
print("Перетин:", model.intercept_)

# Графік
plt.scatter(X, y, color='blue', label='Вихідні дані')
plt.plot(X, model.predict(X), color='red', label='Лінія регресії')
plt.xlabel("X")
plt.ylabel("y")
plt.title("Регресія однієї змінної (Завдання 7.2)")
plt.legend()
plt.show()
