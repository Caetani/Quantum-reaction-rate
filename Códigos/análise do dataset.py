import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

def index(txt):
    ''' Retorna o índice de determinada coluna de entrada
    visando utilização da matriz de entradas em numpy. '''
    global col
    for i in range(len(col)):
        if col[i][0] == txt:
            return i
    print(f"Coluna não encontrada. Value = {txt}.")
    sys.exit()

#df = pd.read_csv('quantum.csv', names = ['index','mass_au','width_1_au','width_2_au','height_1_au','height_2_au','dist_au','alpha_symm','alpha_double','slope','temp_K','kQ_rate','log_kQ_rate'])
df = pd.read_csv('quantum.csv', dtype = {'index': int,'mass_au': float,'width_1_au': float,'width_2_au': float,'height_1_au': float,'height_2_au': float,
                'dist_au': float,'alpha_symm': float,'alpha_double': float,'slope': float,'temp_K': float,'kQ_rate': float,'log_kQ_rate': float})
df.drop(columns=['index'], inplace=True)

plt.figure(0, figsize=(8, 8))
corr = df.corr(method='pearson').to_numpy()
min, max = corr.min(), corr.max()
heatmap1 = sns.heatmap(df.corr(method='pearson'), vmin=min, vmax=max, annot=True)
heatmap1.set_title("Correlação - Pearson", fontsize=20)
#plt.savefig(f"pearson.png", bbox_inches='tight')

plt.figure(1, figsize=(8, 8))
corr = df.corr(method='spearman').to_numpy()
min, max = corr.min(), corr.max()
heatmap2 = sns.heatmap(df.corr(method='spearman'), vmin=min, vmax=max, annot=True)
heatmap2.set_title("Correlação - Spearman", fontsize=20)
#plt.savefig(f"spearman.png", bbox_inches='tight')

plt.show()
exit()
# Criando "dicionário" para número dos índices.
col = []
cont = 0
for txt in df.columns:
    col.append([txt, cont])
    cont += 1
col.pop(-1)

media = np.mean(df['log_kQ_rate'][:])
std_dev = np.std(df['log_kQ_rate'][:])
print(f"Shape = {df['log_kQ_rate'][:].shape} - Média = {media} - Desvio Padrão = {std_dev}")

fig, axs = plt.subplots(5, 2, figsize=(10, 20))
sns.histplot(data=df, x="mass_au", kde=False, ax=axs[0, 0], bins = 30)
sns.histplot(data=df, x="width_1_au", kde=False, ax=axs[0, 1], bins = 30)
#ax = sns.histplot(data=df, x="log_kQ_rate", kde=False, color="skyblue")#, bins=40)
sns.histplot(data=df, x="width_2_au", kde=False, ax = axs[1, 0], bins = 30)
sns.histplot(data=df, x="height_1_au", kde=False, ax=axs[1, 1], bins = 30)
sns.histplot(data=df, x="height_2_au", kde=False, ax=axs[2, 0], bins = 30)
sns.histplot(data=df, x="dist_au", kde=False, ax=axs[2, 1], bins = 30)
sns.histplot(data=df, x="alpha_symm", kde=False, ax=axs[3, 0], bins = 30)
sns.histplot(data=df, x="alpha_double", kde=False, ax=axs[3, 1], bins = 30)
sns.histplot(data=df, x="slope", kde=False, ax=axs[4, 0], bins = 30)
sns.histplot(data=df, x="temp_K", kde=False, ax=axs[4, 1], bins = 30)

plt.savefig(f"hist.png", bbox_inches='tight')
plt.show()
exit()

s = 0
for p in ax.patches:
    s+= p.get_height()

for p in ax.patches: 
    ax.text(p.get_x() + p.get_width()/2.,
            p.get_height(),
            '{}'.format(f"{float(p.get_height()*100/s):.1f} %"), 
            fontsize=13,
            color='black',
            ha='center',
            va='bottom')

plt.show()
sns.histplot(data=df, x="mass_au", kde=False, color="skyblue", ax=axs[0, 0], bins = 30)
sns.histplot(data=df, x="dist_au", kde=False, color="olive", ax=axs[0, 1], bins = 30)
#ax = sns.histplot(data=df, x="log_kQ_rate", kde=False, color="skyblue")#, bins=40)
sns.histplot(data=df, x="log_kQ_rate", kde=False, color="skyblue", ax = axs[1, 0], bins = 30)
sns.h