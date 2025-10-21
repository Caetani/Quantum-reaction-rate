import pandas as pd
from scipy import rand
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

x, y, z, r = [], [], [], []
for i in range(5):
    x_rand, y_rand, z_rand = np.random.rand(), np.random.rand(), np.random.rand()
    x.append(x_rand)
    y.append(y_rand)
    z.append(z_rand)
    r.append([x_rand, y_rand, z_rand])
    #r.append([x_rand, y_rand])
r = np.array(r)
r = r[:, 2:4]
df = pd.read_csv("quantum.csv")


pca = PCA(n_components=1)
#resultado = pca.fit_transform(r.reshape(-1, r.shape[1]))
resultado = pca.fit_transform(r.reshape(-1, r.shape[1]))
print(r)
print(f"Shape do r = {r.reshape(-1, r.shape[1])}")
print(f"Shape {resultado.shape}")
print(resultado)

plt.figure(0)
plt.plot(x, y, 'ro')
plt.grid()

plt.figure(1)
sns.histplot(data=x, kde=False, color="skyblue", bins=40)
plt.figure(2)
sns.histplot(data=y, kde=False, color="red", bins=40)
plt.figure(3)
sns.histplot(data=resultado, kde=False, color="gold", bins=40)

plt.show()
