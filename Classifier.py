import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

df = pd.read_csv("pose_analysis.csv")


X = df.loc[:, "Right_Arm_Angle":]
X = X.to_numpy()

y = np.empty((len(df),))
y[::2] = 0
y[1::2] = 1

neigh = KNeighborsClassifier(n_neighbors=3)

neigh.fit(X, y)

print(neigh.predict_proba([X[3]]))





