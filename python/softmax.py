import numpy as np

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

# --- dati ---
d = np.load('data/preparati.npz')

X_train = d['X_train']
y_train = d['y_train']
X_val = d['X_val']
y_val = d['y_val']

# --- preparazione (una volta sola) ---
np.random.seed(0)

W = np.random.randn(13, 4) * 0.01
b = np.zeros(4)

n = len(y_train)
Y = np.zeros((n, 4))
Y[np.arange(n), y_train] = 1

passo = 0.5

# --- addestramento ---
for epoca in range(1001):
    punteggi = X_train @ W + b
    prob = softmax(punteggi)

    p_giusta = prob[np.arange(n), y_train]
    loss = -np.log(p_giusta).mean()

    errore = (prob - Y) / n
    dW = X_train.T @ errore
    db = errore.sum(axis=0)

    W = W - passo * dW
    b = b - passo * db

    if epoca % 100 == 0:
        print(epoca, loss)


prev_train = softmax(X_train @ W + b).argmax(axis=1)
prev_val = softmax(X_val @ W + b).argmax(axis=1)

acc_train = (prev_train == y_train).mean()
acc_val = (prev_val == y_val).mean()

print('accuratezza train:', acc_train)
print('accuratezza val:  ', acc_val)