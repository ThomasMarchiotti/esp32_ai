import pandas as pd
import numpy as np

df = pd.read_csv('data/dataset_giornaliero.csv', index_col='time', parse_dates=True)

train = df.loc['2000':'2020']
val = df.loc['2021':'2023']
test = df.loc['2024':'2026']

X_train = train.drop(columns='domani')
y_train = train['domani']

X_val = val.drop(columns='domani')
y_val = val['domani']

X_test = test.drop(columns='domani')
y_test = test['domani']

media = X_train.mean()
dev = X_train.std()

X_train_n = (X_train - media) / dev
X_val_n = (X_val - media) / dev
X_test_n = (X_test - media) /dev

print(X_train_n.mean().round(2))
print(X_train_n.std().round(2))

print(X_val_n.mean().round(2))
print(X_val_n.std().round(2))

print(media)
print(dev)

print(X_train.shape)
print(y_train.shape)

print(X_val.shape)
print(y_val.shape)

print(X_test.shape)
print(y_test.shape)

norm = pd.DataFrame({'media': media, 'dev': dev})
norm.to_csv('data/normalizzazione.csv')

np.savez('data/preparati.npz',
         X_train=X_train_n.to_numpy(), y_train=y_train.to_numpy(),
         X_val=X_val_n.to_numpy(), y_val=y_val.to_numpy(),
         X_test=X_test_n.to_numpy(), y_test=y_test.to_numpy())