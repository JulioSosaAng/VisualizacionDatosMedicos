import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Importa los datos de medical_examination.csv y asígnalos a la variable df.
df = pd.read_csv('medical_examination.csv')

# 2. Agrega una columna de overweight. 
# IMC = peso(kg) / (altura(m))^2. Nota: la altura está en cm, así que dividimos por 100.
df['overweight'] = (df['weight'] / ((df['height'] / 100) ** 2)).apply(lambda x: 1 if x > 25 else 0)

# 3. Normaliza los datos haciendo 0 siempre bueno y 1 siempre malo.
# Si el valor de cholesterol o gluc es 1, haz el valor 0. Si es > 1, ajústalo a 1.
df['cholesterol'] = df['cholesterol'].apply(lambda x: 0 if x == 1 else 1)
df['gluc'] = df['gluc'].apply(lambda x: 0 if x == 1 else 1)


# 4. Dibuja el Gráfico Categórico en la función draw_cat_plot.
def draw_cat_plot():
    # 5. Crea un DataFrame para la gráfica usando pd.melt
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])
    
    # 6. Agrupa y reforma los datos en df_cat para dividirlos por cardio. 
    # Mostramos los recuentos de cada característica. Renombramos la columna para que catplot funcione.
    df_cat = df_cat.groupby(['cardio', 'variable', 'value'], as_index=False).size().rename(columns={'size': 'total'})
    
    # 7. Convierte los datos al formato long y crea un gráfico usando sns.catplot()
    # 8. Obtén la figura para la salida y guárdala en la variable fig.
    fig = sns.catplot(x="variable", y="total", hue="value", col="cardio", data=df_cat, kind="bar").fig
    
    # 9. No modifiques las siguientes dos líneas.
    plt.savefig('catplot.png')
    return fig


# 10. Dibuja el Mapa de Calor en la función draw_heat_map.
def draw_heat_map():
    # 11. Limpia los datos en la variable df_heat filtrando segmentos incorrectos:
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) & # la presión diastólica es más baja o igual que la sistólica
        (df['height'] >= df['height'].quantile(0.025)) & # altura >= percentil 2.5
        (df['height'] <= df['height'].quantile(0.975)) & # altura <= percentil 97.5
        (df['weight'] >= df['weight'].quantile(0.025)) & # peso >= percentil 2.5
        (df['weight'] <= df['weight'].quantile(0.975))    # peso <= percentil 97.5
    ]
    
    # 12. Calcula la matriz de correlación y guárdala en la variable corr.
    corr = df_heat.corr()
    
    # 13. Genera una máscara para el triángulo superior y guárdala en la variable mask.
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # 14. Configura la figura de matplotlib.
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 15. Grafica la matriz de correlación usando sns.heatmap()
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', center=0, square=True, cbar_kws={'shrink': .5})
    
    # 16. No modifiques las siguientes dos líneas.
    plt.savefig('heatmap.png')
    return fig
