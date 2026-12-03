# M4 — R04 — Ripasso tra cap. 04 e cap. 05

Regola 40. **10 mini-esercizi facili**. Si fa dopo il cap. 04 e prima di
`05_huggingface_pipeline.py`. Niente Hugging Face qui: Python, NumPy,
e il recall del Transformer.

Scrivi le risposte sotto. Le soluzioni stanno in fondo.

---

## Parte A — Python / NumPy

### 1 · Prevedi output

```python
import numpy as np
riga = np.array([0.2, 0.5, 0.3])
print(round(float(riga.sum()), 1))
```

**RISPOSTA:**

1.0

### 2 · Trova l'errore

```python
import numpy as np
P = np.array([[1.0, 2.0], [0.0, 3.0]])
massimi = P.max()  # volevi il massimo di ogni riga
```

**RISPOSTA:**

massimi = P.max(axis=1)

### 3 · Completa

```python
import numpy as np
z = punteggi - punteggi.max(axis=1, keepdims=True)
e = np.exp(z)
pesi = e / e.sum(axis=1, ________)
```

**RISPOSTA:**

pesi = e / e.sum(axis=1, keepdims=True)

## Parte B — Recall cap. 04

### 4 · Definizione

Query, chiave, valore: una frase ciascuno.

**RISPOSTA:**

Query = e' il vettore che definisce "cosa cerca" il token.
Key = e' il vettore che definisce "quale ricerca soddisca" il token.
Value = e' il vettore che difinisce "cosa effettivamente offre" il token.

### 5 · Vero o Falso

Senza codifica di posizione, scambiare due token non cambia i punteggi
se Q, K e V non contengono la posizione.

**RISPOSTA:**

Vero

### 6 · Completa

`contesto = ________ @ X`

**RISPOSTA:**

`contesto = pesi @ X`

### 7 · Scelta

Vicini semantici di una busta paga: encoder, decoder o encoder-decoder?

**RISPOSTA:**

encoder

### 8 · Trova l'errore

```python
punteggi = (X @ X.T) / np.sqrt(X.shape[0])
```

**RISPOSTA:**

punteggi = (X @ X.T) / np.sqrt(X.shape[1]) -> dobbiamo normalizzare a partire dal numero di elementi del singolo vettore, non a partire dal numero di righe.

## Parte C — Il buco ancora aperto

### 9 · Assert

Il docstring dice: CF diversi → `"diversi"`.
Quale assert è quello giusto?s

- `assert esito != "coerenti"`
- `assert esito == "diversi"`

**RISPOSTA:**

`assert esito == "diversi"`

### 10 · Una riga

Perché due teste non sono la stessa cosa di una testa sola più larga?

**RISPOSTA:**

Permettono di contestualizzare un token da due punti vista invece che uno, spezzando l'attention in due invece di averne solo una monolitica.

---

## Soluzioni

1. `1.0`
2. Manca `axis=1` (e di solito `keepdims=True` se poi sottrai).
3. `keepdims=True`
4. Cosa cerco / cosa offro / cosa consegno.
5. Vero.
6. `pesi`
7. encoder
8. `shape[0]` è il numero di token. La scala è `sqrt(shape[1])`, la dimensione.
9. `assert esito == "diversi"`
10. Due bilanci di pesi separati, non un solo compromesso.
