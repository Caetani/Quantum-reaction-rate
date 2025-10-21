import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split 
import keras
from keras import layers

nro_epocas = 20

# Importação e aleatorização do dataset
df = pd.read_csv("quantum.csv")
df.drop(["index", "dist_au", "alpha_symm", "kQ_rate"], axis=1, inplace=True)
df = df.sample(frac=1).reset_index(drop=True)

# Verificar se não há linhas vazias.
assert df.isnull().values.any() == False, "Valor nulo encontrado!"
#df.info()  
print(df.describe())

# Separação dos dados de entrada e de saída
df = df.to_numpy()
entradas = df[:, :-1]
saida = df[:, -1]
nro_linhas, nro_colunas = entradas.shape[0], entradas.shape[1]
for i in range(nro_colunas):
    minimo, maximo = np.min(entradas[:, i]), np.max(entradas[:, i])
    entradas[:, i] = (entradas[:, i] - minimo) / (maximo - minimo)

pct_train, pct_val, pct_test = 80, 10, 10
pct_train, pct_val, pct_test = pct_train / 100, pct_val / 100, pct_test / 100
assert pct_train + pct_val + pct_test == 1, "Erro na separação dos conjuntos."

x_train, x_test, y_train, y_test = train_test_split(entradas, saida, test_size = pct_test)#, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size = pct_val / (1 - pct_test))

print(f"Tamanho dos arrays de treinamento = {len(y_train)}   -  validação = {len(y_val)}   -    teste = {len(y_test)}")

estrutura = [1]

model = keras.Sequential(name='quantum')
model.add(layers.Dense(10, activation='relu', input_shape=(nro_colunas,)))
model.add(layers.Dense(10, activation='relu'))
model.add(layers.Dense(1))
model.summary()
model.compile(keras.optimizers.Adam(0.001), loss=keras.losses.MeanSquaredError(), metrics=[keras.metrics.MeanAbsoluteError()])

history = model.fit(x_train, y_train, batch_size=64, epochs=nro_epocas, validation_data=(x_val, y_val))

plt.figure(0)
plt.plot(history.history['loss'] , label='train')
plt.plot(history.history['val_loss'] , label='validation')
plt.ylabel('loss')
plt.xlabel('epochs')
plt.legend(loc='upper right')
plt.figure(1)
plt.plot(history.history['mean_absolute_error'] , label='train')
plt.plot(history.history['val_mean_absolute_error'] , label='validation')
plt.ylabel('metrics')
plt.xlabel('epochs')
plt.legend(loc='upper right')

y_pred = model.predict(x_test)
r_2 = r2_score(y_test, y_pred)

plt.figure(2)
plt.plot(y_test, y_pred, 'ro')
plt.xlabel("Taxa de reação")
plt.ylabel("Taxa de reação estimada")
plt.grid()

print(f"R^2 do modelo = {r_2}")
plt.show()