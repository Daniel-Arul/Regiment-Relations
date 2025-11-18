import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("pose_analysis.csv")


X = df.loc[:, :"EXERCISE"]
X = X.to_numpy()

y = df.loc[:, "EXERCISE"]
y = y.to_numpy()

neigh = KNeighborsClassifier(n_neighbors=3)

neigh.fit(X, y)

print(neigh.predict_proba([X[32]])) 
print(neigh.predict([X[32]])) 