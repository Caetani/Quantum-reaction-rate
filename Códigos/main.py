#import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, r2_score
import matplotlib.pyplot as plt
import seaborn as sb
import tensorflow as tf
from sklearn.model_selection import train_test_split 
import keras
from keras import layers
import os

# Importação e aleatorização do dataset
df = pd.read_csv("quantum.csv")
df.drop(["index", "dist_au", "alpha_symm", "kQ_rate"], axis=1, inplace=True)
df = df.sample(frac=1).reset_index(drop=True)

# Verificar se não há linhas vazias.
assert df.isnull().values.any() == False, "Valor nulo encontrado!"
#df.info()  
print(df.describe())
# Fim

# Separação dos dados de entrada e de saída
df = df.to_numpy()
entradas = df[:, :-1]
saida = df[:, -1]
nro_linhas, nro_colunas = entradas.shape[0], entradas.shape[1]
for i in range(nro_colunas):
    minimo, maximo = np.min(entradas[:, i]), np.max(entradas[:, i])
    entradas[:, i] = (entradas[:, i] - minimo) / (maximo - minimo)

x_train, x_test, y_train, y_test = train_test_split(entradas, saida, test_size=0.8)#, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.8)
# Fim

# 1. Normalizar os dados.
# 2. Separar em treinamento, validação e teste.
# 3. 

# Modelo
model = keras.Sequential(name='model-1')
#model.add(layers.Dense(64, activation='relu', input_shape=(nro_colunas,)))
#model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(10, activation='relu', input_shape=(nro_colunas,)))
model.add(layers.Dense(10, activation='relu'))
model.add(layers.Dense(1))
model.summary()
model.compile(keras.optimizers.Adam(0.001),
              loss=keras.losses.MeanSquaredError(),
              metrics=[keras.metrics.MeanAbsoluteError()])

model_dir = 'exercicio1200-logs/models/'
os.makedirs(model_dir)
log_dir = os.path.join('D:\\UFRGS\\Tópicos Especiais em Instrumentação I\\Bloco 2\\Quantum Reaction Rate\\Resultados', 'model-1')
model_cbk = keras.callbacks.TensorBoard(log_dir=log_dir)
model_mckp = keras.callbacks.ModelCheckpoint(model_dir + '/Best-model-1.h5',
                                             monitor='val_mean_absolute_error',
                                             save_best_only=True,mode='min')

history = model.fit(x_train, y_train, 
    batch_size=64, 
    epochs=3, 
    validation_data=(x_val, y_val),
    callbacks=[model_cbk, model_mckp])
    
history.history.keys()
plt.plot(history.history['loss'] , label='train')
plt.plot(history.history['val_loss'] , label='validation')
plt.ylabel('loss')
plt.xlabel('epochs')
plt.legend(loc='upper right')
plt.plot(history.history['mean_absolute_error'] , label='train')
plt.plot(history.history['val_mean_absolute_error'] , label='validation')
plt.ylabel('metrics')
plt.xlabel('epochs')
plt.legend(loc='upper right')
model.load_weights('exercicio1200-logs/models/Best-model-1.h5')
#y_test = np.array(test_data['price'])
#test_data = (test_data - mean) / std
#x_test = np.array(test_data.drop('price', axis='columns'))
y_pred = model.predict(x_test)
r_2 = r2_score(y_test, y_pred)
print(f"R^2 do modelo = {r_2}")