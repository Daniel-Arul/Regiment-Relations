import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("pose_analysis.csv")


X = df.loc[:, "NOSE_X":"EXERCISE"]
X = X.to_numpy()

y = df.loc[:, "EXERCISE"]
y = y.to_numpy()

neigh = KNeighborsClassifier(n_neighbors=3)

neigh.fit(X, y)

exercises = {
    0: "Pull up: Down",
    1: "Pull up: Up",
    10: "Push up: Down",
    11: "Push up: Up"
}

ex_class = neigh.predict([X[0]])[0]

print(neigh.predict_proba([X[0]])) 
print(exercises[ex_class]) 