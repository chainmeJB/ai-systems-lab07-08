import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
import joblib

# 1. Завантаження даних
data = np.loadtxt("data_singlevar_regr.txt", delimiter=",")
X = data[:, 0].reshape(-1, 1)
y = data[:, 1]

# 2. Розбиття на навчальну і тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Створення і навчання моделі
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Прогноз
y_pred = model.predict(X_test)

# 5. Метрики якості
mae = metrics.mean_absolute_error(y_test, y_pred)
mse = metrics.mean_squared_error(y_test, y_pred)
r2 = metrics.r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
print("Коефіцієнти:", model.coef_)
print("Перетин (intercept):", model.intercept_)

# 6. Побудова графіка
plt.scatter(X_test, y_test, color='blue', label='Справжні дані')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Прогноз моделі')
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.title("Лінійна регресія однієї змінної (Завдання 7.1)")
plt.show()

# 7. Збереження моделі
joblib.dump(model, "linear_regressor_7_1.pkl")

# 8. Завантаження моделі з файлу
loaded_model = joblib.load("linear_regressor_7_1.pkl")
test_prediction = loaded_model.predict(X_test[:5])
print("Тестове передбачення після завантаження:", test_prediction)
