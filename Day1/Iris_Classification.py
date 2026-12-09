======================================================Logistic Regression Classifier==========================================================================
import pandas as pd
import matplotlib.pyplot as plt

#importing iris dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
#Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target
#Convert into dataframe
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y
print(df.head())
#Split data into training and testing:
X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.2,random_state = 42, stratify=y)
#4 Feature scaling:
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#5: Train machine learning model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
#6: make predictions
y_pred = model.predict(X_test)
#7: Evaluate model

accuracy = accuracy_score(y_test, y_pred)
print("Model accuracy:" ,accuracy)
print("\nClassification Report:")
print(classification_report(y_test,y_pred,target_names = iris.target_names))

#Step 8: confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm,annot=True,cmap="Blues",fmt="d",xticklabels = iris.target_names,yticklabels = iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris Classification Confusion Matrix")
plt.show()
#9: Predict a fower
new_flower = [[5.1, 3.5, 1.4, 0.2]]
new_flower_scaled = scaler.transform(new_flower)
prediction = model.predict(new_flower_scaled)
print("\nPredicted flower species:",iris.target_names[prediction[0]])

=======================================DecisionTree Classifier=============================================================

#Lets try with Decision Tree
import pandas as pd
import matplotlib.pyplot as plt

#importing iris dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
#Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target
#Convert into dataframe
df = pd.DataFrame(X, columns=iris.feature_names)
df['species']=y
print(df.head())
#Step 3: Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#Step4: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#Step5: Train machine learning model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
#Step6: Make prediction
y_pred = model.predict(X_test)
#Step7: Evaluate Model:
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nDecisionTreeClassifier Report:")
print(classification_report(y_test,y_pred,target_names=iris.target_names))
#Step8: Confusion matrix:
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap='Greens',fmt='d',xticklabels=iris.target_names,yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris classification Confusion Matrix")
plt.show()
#9: Predict a new flower:
new_flower = [[5.1, 3.5, 1.4, 0.2]]
new_flower_scaled = scaler.transform(new_flower)
prediction = model.predict(new_flower_scaled)
print("\nPredicted flower species",iris.target_names[prediction[0]])
===============================================RandomForest Classifier===================================================================
# Step 1: Import libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
#Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target
#Convert into dataframe
df = pd.DataFrame(X, columns=iris.feature_names)
df['species']=y
print(df.head())
#Step 3: Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#Step4: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#Step5: Train machine learning model
model = RandomForestClassifier()
model.fit(X_train, y_train)
#Step6: Make prediction
y_pred = model.predict(X_test)
#Step7: Evaluate Model:
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nRandomForestClassifier Report:")
print(classification_report(y_test,y_pred,target_names=iris.target_names))
#Step8: Confusion matrix:
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap='Reds',fmt='d',xticklabels=iris.target_names,yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris classification Confusion Matrix")
plt.show()
#9: Predict a new flower:
new_flower = [[5.1, 3.5, 1.4, 0.2]]
new_flower_scaled = scaler.transform(new_flower)
prediction = model.predict(new_flower_scaled)
print("\nPredicted flower species",iris.target_names[prediction[0]])

======================================================KNearestNeighbor=========================================================
#Lets try with Decision Tree
import pandas as pd
import matplotlib.pyplot as plt

#importing iris dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
#Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target
#Convert into dataframe
df = pd.DataFrame(X, columns=iris.feature_names)
df['species']=y
print(df.head())
#Step 3: Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#Step4: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#Step5: Train machine learning model
model = KNeighborsClassifier()
model.fit(X_train, y_train)
#Step6: Make prediction
y_pred = model.predict(X_test)
#Step7: Evaluate Model:
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nKNearestNeighbor Report:")
print(classification_report(y_test,y_pred,target_names=iris.target_names))
#Step8: Confusion matrix:
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap='Reds',fmt='d',xticklabels=iris.target_names,yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris classification Confusion Matrix")
plt.show()
#9: Predict a new flower:
new_flower = [[9.1, 3.5, 1.23, 0.2]]
new_flower_scaled = scaler.transform(new_flower)
prediction = model.predict(new_flower_scaled)
print("\nPredicted flower species",iris.target_names[prediction[0]])
==============================================================SVM Classifier===================================================================
#SVM Model Classification
#Lets try with Decision Tree
import pandas as pd
import matplotlib.pyplot as plt

#importing iris dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
#Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target
#Convert into dataframe
df = pd.DataFrame(X, columns=iris.feature_names)
df['species']=y
print(df.head())
#Step 3: Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#Step4: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
#Step5: Train machine learning model
model = svm.SVC()
model.fit(X_train, y_train)
#Step6: Make prediction
y_pred = model.predict(X_test)
#Step7: Evaluate Model:
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nSVM Report:")
print(classification_report(y_test,y_pred,target_names=iris.target_names))
#Step8: Confusion matrix:
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap='viridis',fmt='d',xticklabels=iris.target_names,yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris classification Confusion Matrix")
plt.show()

