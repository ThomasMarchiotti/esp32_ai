import pandas as pd
import numpy as np

df = pd.read_csv('data/meteo_mede_orario.csv', skiprows=3)

df.columns = ['time', 'temp', 'umid', 'rugiada', 'press', 'press_suolo', 'prec', 'pioggia', 'nuvole', 'vento', 'vento_dir', 'codice']
df['time'] = pd.to_datetime(df['time'])
df = df.set_index('time')

giorni = df.resample("D").agg(
    temp_min=("temp", "min"),
    temp_max=("temp", "max"),
    temp_media=("temp", "mean"),
    umid_media=("umid", "mean"),
    rugiada_media=("rugiada", "mean"),
    press_media=("press", "mean"),
    nuvole_media=("nuvole", "mean"),
    prec_tot=("prec", "sum"),
    vento_medio=("vento", "mean"),
    press_inizio=("press", "first"),
    press_fine=("press", "last"),
)
giorni["press_var"] = giorni["press_fine"] - giorni["press_inizio"]
giorno = giorni.index.dayofyear
giorni["giorno_sin"] = np.sin(2 * np.pi * giorno/365.25)
giorni["giorno_cos"] = np.cos(2 * np.pi * giorno/365.25)

giorni["categoria"] = np.select(
    [
        giorni["prec_tot"] >= 1,
        giorni["nuvole_media"] < 30,
        giorni["nuvole_media"] < 60,
    ],
    [3, 0, 1],
    default = 2,
)

giorni["domani"] = giorni["categoria"].shift(-1)

giorni = giorni.dropna()
giorni["domani"] = giorni["domani"].astype(int)

giorni = giorni.drop(columns=["press_inizio", "press_fine"])

accuratezza = (giorni["categoria"] == giorni["domani"]).mean()
print("Previsione 'domani come oggi':", accuratezza)

giorni.to_csv("data/dataset_giornaliero.csv")
print(giorni.shape)