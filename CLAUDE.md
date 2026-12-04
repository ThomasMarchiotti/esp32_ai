# esp32-ai — Previsione del meteo di domani su ESP32

Progetto per **imparare** il machine learning e il TinyML: un modello creato da zero,
addestrato sui dati meteo storici di **Mede (PV)**, che prevede che tempo farà domani
e alla fine gira su un ESP32 con schermo.

## Regole di collaborazione (IMPORTANTE)
- **Rispondi sempre in italiano.**
- **Il codice (Python e C) lo scrive l'utente.** Claude fa da guida passo passo: spiega i concetti,
  dà esempi su dati diversi, indica i metodi da cercare, controlla il codice e spiega gli errori.
  Non creare né modificare i file `.py` o `.c` dell'utente.
- Se l'utente **chiede esplicitamente** il codice di un pezzo, si può darglielo in chat,
  spiegando riga per riga cosa fa. Poi fagli una domanda per verificare che abbia capito.
- Procedi **a piccoli pezzi**: un concetto alla volta, con un modo concreto per verificare
  il risultato ("dovresti vedere `(9830, 14)`").
- Claude può fare i lavori di supporto: scaricare i dati, creare l'ambiente, le cartelle, questo file.
- L'utente usa VS Code o vim. Per ora niente Arduino: lo useremo quando l'ESP32 sarà collegato.

## Hardware
- ESP32, più una scheda ESP32 con schermo (modello da verificare). **Nessun sensore**:
  i dati attuali verranno scaricati via WiFi dall'API di Open-Meteo.

## Struttura
```
esp32-ai/
├── CLAUDE.md
├── requirements.txt
├── data/
│   ├── meteo_mede_orario.csv       # dati orari grezzi, 2000-01-01 → 2026-11-30
│   ├── dataset_giornaliero.csv     # creato da python/dataset.py
│   ├── normalizzazione.csv         # media e dev di ogni input (train), creato da prepara.py
│   └── preparati.npz               # X_train/y_train/X_val/y_val/X_test/y_test normalizzati
└── python/
    ├── esplora.py                  # passo 1 (dell'utente)
    ├── dataset.py                  # passo 2 (dell'utente)
    ├── prepara.py                  # passo 3 (dell'utente)
    └── softmax.py                  # passo 4a: regressione softmax (dell'utente, codice dato da Claude)
```

## Configurazione su un altro computer
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python python/dataset.py          # rigenera data/dataset_giornaliero.csv
python python/prepara.py          # rigenera normalizzazione.csv e preparati.npz
```
Gli script vanno lanciati dalla cartella principale `esp32-ai/`: i percorsi sono relativi, tipo `data/...`.

## Dati
- **Fonte:** Open-Meteo Historical Weather API (rianalisi ERA5, griglia di circa 10 km). Gratuita, senza chiave.
- **Mede:** latitudine 45.09678, longitudine 8.73679, circa 97 m di quota.
- Per riscaricare i dati grezzi:
  ```bash
  curl -o data/meteo_mede_orario.csv "https://archive-api.open-meteo.com/v1/archive?latitude=45.09678&longitude=8.73679&start_date=2000-01-01&end_date=2026-11-30&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,pressure_msl,surface_pressure,precipitation,rain,cloud_cover,wind_speed_10m,wind_direction_10m,weather_code&timezone=Europe%2FRome&format=csv"
  ```
- Il CSV grezzo ha **3 righe di metadati** prima dell'intestazione: va letto con `skiprows=3`.
- Nomi brevi delle colonne usati nel codice:
  `time, temp, umid, rugiada, press, press_suolo, prec, pioggia, nuvole, vento, vento_dir, codice`

## Il problema di machine learning
**Classificazione:** dati di oggi → categoria del tempo di **domani**.

| Classe | Nome | Regola sul giorno (nell'ordine di `np.select`) |
|---|---|---|
| 3 | precipitazioni (pioggia + neve) | `prec_tot >= 1` mm |
| 0 | sereno | `nuvole_media < 30` |
| 1 | variabile | `nuvole_media < 60` |
| 2 | nuvoloso | tutto il resto (default) |

Classi bilanciate: 0 → 2705, 3 → 2644, 1 → 2355, 2 → 2127 giorni.
La neve è solo il 2% dei giorni: è inclusa nella classe 3. In futuro si potrà dire
"neve probabile" combinando la classe 3 con una previsione di temperatura bassa.

**Input in `dataset_giornaliero.csv` (12 colonne):**
`temp_min, temp_max, temp_media, umid_media, rugiada_media, press_media, nuvole_media,
prec_tot, vento_medio, press_var` (pressione alle 23 meno quella alle 00),
`giorno_sin, giorno_cos` (stagione codificata su un cerchio, con periodo 365.25).
In più c'è `categoria`, il tempo di oggi, usabile anch'essa come input.

**Risposta da prevedere:** `domani` = `categoria.shift(-1)`.

**Asticelle da superare:**
- tirare a caso: circa 25%
- **"domani come oggi": 43,9%** ← la rete neurale deve fare meglio di così

## Cosa sa già fare l'utente (passi 1–3)
pandas: `read_csv(skiprows=)`, rinominare colonne, `pd.to_datetime`, `set_index`, `describe`,
`loc` con date, `max`/`idxmax`, `resample("YE"/"ME"/"D")`, `.agg()` con named aggregation,
`groupby(index.month)`, colonne calcolate, `np.select`, `shift`, `dropna`, `drop`, `to_csv`,
il trucco `(a == b).mean()` per calcolare un'accuratezza.
Passo 3: `read_csv(index_col=, parse_dates=True)`, `drop(columns=)`, `mean()`/`std()` su tutta la
tabella, operazioni tra DataFrame e Series (allineate per nome di colonna), `pd.DataFrame({...})`,
`.to_numpy()`, `np.savez` (questi ultimi tre li ha avuti da Claude, spiegati riga per riga).
Errori già incontrati: `shape()` con le parentesi (succede spesso), usare una variabile dentro
`.agg()` prima che esista, dimenticare le virgolette nei nomi delle colonne, `df.loc([...])`
con le tonde, copia e incolla senza cambiare i nomi (stampava `X_val` invece di `X_test`),
dimenticare di rilanciare lo script dopo una modifica.
Passo 4a (quasi tutto il codice l'ha chiesto a Claude): `np.load`, slicing `[:5]`,
`np.random.seed`/`randn`, `np.zeros`, `@` e regola delle forme, broadcasting, `def`/`return`,
`axis=`/`keepdims=`, indicizzazione con `[np.arange(n), y]` (per leggere e per scrivere),
one-hot, `.T`, ciclo `for` con `range` e `%`, `argmax(axis=1)`.
Concetti ancora deboli: pensava che `drop` modificasse la tabella originale (invece
restituisce una copia). Chiarito il data leakage, ma conviene ripassarlo.
Non ha risposto (ha detto "non lo so") alle domande su: perché il segno meno in `W - passo * dW`,
cosa vuol dire la deviazione piccola della pressione. Il gradiente gli è sembrato complicato:
gli basta l'idea "dW dice da che parte spostare ogni peso". Riprendere i concetti con esempi semplici.
Quando le cose si fanno difficili chiede subito il codice: va bene darglielo (spiegato riga per riga),
ma tenere le domande di verifica brevi e facili.

Risultati dall'esplorazione: massima di 43,1 °C il 27/06/2019, pioggia media di 833 mm all'anno
(2000–2025), mese più piovoso novembre (115 mm), più secco luglio (44 mm).

## Avanzamento
- [x] **Passo 1:** esplorare i dati (`python/esplora.py`). Manca solo il grafico facoltativo della temperatura.
- [x] **Passo 2:** costruire il dataset giornaliero (`python/dataset.py` → `data/dataset_giornaliero.csv`, 9830 righe × 14 colonne)
- [x] **Passo 3:** preparare i dati (`python/prepara.py` → `data/normalizzazione.csv` + `data/preparati.npz`)
  - divisione per anni: train 2000–2020 (7671 giorni), val 2021–2023 (1095), test 2024–2026 (1064).
    Il test si usa solo alla fine.
  - 13 input (le 12 colonne più `categoria`), normalizzati con la media e la dev del train.
    L'ordine delle colonne in `normalizzazione.csv` è quello che si dovrà usare anche in C.
  - osservazioni: sulla validazione le temperature normalizzate hanno media tra +0,09 e +0,12
    (2021–2023 più caldi di circa 0,8 °C) e `vento_medio` ha media +0,34. Il 31/12/2020 è
    l'unica riga del train con `domani` nella validazione (trascurabile).
  - da rivedere nel passo 4: `categoria` per ora è normalizzata come un numero (0–3).
    Sarebbe meglio usare il one-hot, con 4 colonne da 0/1.
  - idea per dopo: aggiungere i dati di ieri (D-1) come input in più
- [ ] **Passo 4:** rete neurale **da zero in NumPy** (niente TensorFlow o PyTorch)
  - [x] **4a, regressione softmax** (`python/softmax.py`): W (13, 4) con `randn * 0.01` e seed 0, b zeri,
    cross-entropy, gradiente `(prob - Y) / n`, passo 0.5, 1001 epoche, addestramento su tutto il train (full batch).
    Loss da 1,3886 a 1,1937. **Accuratezza: train 46,3%, validazione 47,9%** (batte il 43,9%).
    Val > train: modello semplice, nessun overfitting, e validazione piccola (1095 giorni).
  - [ ] **4b, matrice di confusione** sulla validazione ← **SI RIPARTE DA QUI**
    (dove sbaglia? confonde variabile e nuvoloso? prevede bene la pioggia?)
  - [ ] **4c, MLP** 13 → 16 → 4 con ReLU e softmax, backpropagation scritta a mano.
    Controllare che la validazione salga insieme al train (overfitting).
  - [ ] eventuale: `categoria` in one-hot invece che come numero, dati di ieri (D-1)
- [ ] **Passo 5:** esportare pesi, medie e deviazioni in un file `.h`; scrivere l'inferenza in C
  sul PC e controllare che dia gli stessi risultati di NumPy
- [ ] **Passo 6:** ESP32: WiFi → Open-Meteo (dati di oggi) → calcolo degli input → rete → schermo
  ("Domani: ☁️ nuvoloso 62%"). Facoltativo: quantizzazione int8.
- [ ] **Idee future:** prevedere anche la temperatura minima e massima di domani (regressione), poi "neve probabile".
