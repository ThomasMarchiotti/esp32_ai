import pandas as pd

df = pd.read_csv('data/meteo_mede_orario.csv', skiprows=3)

df.columns = ['time', 'temp', 'umid', 'rugiada', 'press', 'press_suolo', 'prec', 'pioggia', 'nuvole', 'vento', 'vento_dir', 'codice']
df['time'] = pd.to_datetime(df['time'])
df = df.set_index('time')

#print(df.head())
#print(df.shape)
#print(df.index.dtype)

print(df.describe())

print(df.loc['2020-12'])

print(df["temp"].max())
print(df["temp"].idxmax())

print(df.loc['2000':'2025']['prec'].resample('YE').sum().mean())
mensile = df.loc['2000':'2025']['prec'].resample('ME').sum()

print(mensile.groupby(mensile.index.month).mean())