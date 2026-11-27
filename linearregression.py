
import kagglehub
path = kagglehub.dataset_download("lainguyn123/student-performance-factors")

import pandas as pd

df = pd.read_csv('/kaggle/input/student-performance-factors/StudentPerformanceFactors.csv')

df.head()

df.info()

df.isnull().sum()

df.duplicated().sum()

df.loc[[6, 25, 28, 107]]

df = pd.read_csv('/kaggle/input/student-performance-factors/StudentPerformanceFactors.csv')

limits = {"Hours_Studied": 24,
          "Attendance": 100,
          "Previous_Scores": 100}
for col, top in limits.items():
    df.loc[df[col] > top, col] = None
df.loc[df.Sleep_Hours < 0, "Sleep_Hours"] = None
df = df[df.Exam_Score <= 100]

len(df)

import matplotlib.pyplot as plt
plt.scatter(df.Hours_Studied, df.Exam_Score)
plt.xlabel("Hours_Studied")
plt.ylabel("Exam_Score")
plt.show()

from sklearn.model_selection import train_test_split

x = df[["Hours_Studied", "Attendance", "Previous_Scores", "Sleep_Hours"]]
y = df["Exam_Score"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

medians = x_train.median()
x_train = x_train.fillna(medians)
x_test = x_test.fillna(medians)

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(random_state=42)
model.fit(x_train, y_train)

from sklearn.metrics import mean_squared_error
predictions = model.predict(x_test)
mse = mean_squared_error(y_test, predictions)
print("Mean Squared Error:", round(mse,1))

new_student = pd.DataFrame({
  "Hours_Studied": [6],
  "Attendance": [90],
  "Previous_Scores": [45],
  "Sleep_Hours": [2],
})
score = model.predict(new_student)[0]
print("Predicted Exam Score:", round(score))