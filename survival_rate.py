import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

mydata = pd.read_csv("titanic.csv")
mydata = mydata[["Pclass", "Age", "Sex", "Survived"]].dropna()

sex_encoder = LabelEncoder()
mydata["Sex"] = sex_encoder.fit_transform(mydata["Sex"])

X = mydata[["Pclass", "Age", "Sex"]]
y = mydata["Survived"]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2))

getPclass = float(input("Enter Pclass: "))
getAge = float(input("Enter Age: "))
getSex = int(input("Enter Sex (0=female, 1=male): "))

encoded_prediction = model.predict([[getPclass, getAge, getSex]])[0]
print("Predicted Survived:", encoded_prediction)