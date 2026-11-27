# M4 — R03 — Ripasso tra cap. 03 e cap. 04

Regola 40. **10 mini-esercizi facili**. Si fa dopo il cap. 03 e prima di
`04_transformer_spiegato.py`. Nessun concetto del Transformer: solo Python,
NumPy, il recall del cap. 03 e un filo di M2.

Scrivi le risposte sotto. Le soluzioni stanno in fondo.

---

## Parte A — Python / NumPy

### 1 · Prevedi output

```python
vicini = [(1, 0.9), (2, 0.4)]
print([v for v in vicini if v[1] >= 0.7])
```

**RISPOSTA:**

### 2 · Trova l'errore

```python
vicini = [(1, 0.9), (2, 0.4)]
sopra = [v for v in vicini if v >= 0.7]
```

**RISPOSTA:**

### 3 · Completa

```python
import numpy as np
riga = np.array([1.0, 2.0, 3.0])
riga_stabile = riga - riga.____()
```

**RISPOSTA:** (quale metodo toglie il massimo, e perché prima di una exp)

---

## Parte B — Recall M2

> 🔁 RIPASSO PROPOSITIVO — soglia (M2 cap. 04)
> Alzare la soglia riduce i falsi allarmi e aumenta i "non lo so".
> Precision = fra quelli che hai detto sì, quanti erano giusti.
> Recall = fra quelli giusti, quanti hai detto sì.

### 4 · Vero o Falso

Alzare la soglia di un classificatore fa salire la precision e scendere la recall, in genere.

**RISPOSTA:**

### 5 · Definizione

In una frase: che cos'è un falso positivo.

**RISPOSTA:**

---

## Parte C — Recall cap. 03

### 6 · Prevedi

`E` ha shape `(30, 384)`, righe a norma 1. `q` ha shape `(384,)` e norma 1.
Che shape ha `E @ q`? `s[7]` che cos'è?

**RISPOSTA:**

### 7 · Vero o Falso

`np.argsort(punteggi)[:3]` restituisce i tre punteggi più alti.

**RISPOSTA:**

### 8 · Completa

Due codici fiscali si confrontano con __________ , non con il coseno.
Dopo il confronto si tolgono spazi e si passa a minuscolo: metodo __________ .

**RISPOSTA:**

### 9 · Trova l'errore

```python
for i in indici:                      # indici = posizioni 0..29
    print(note[note["id"] == i])      # la colonna id parte da 1
```

**RISPOSTA:**

### 10 · Spiega con parole tue

Perché, sotto soglia, una lista vuota è meglio del vicino meno lontano?

**RISPOSTA:**

---

## Soluzioni — solo dopo il tentativo

1. `[(1, 0.9)]`
2. `v` è la tupla `(indice, punteggio)`. Si confronta `v[1]`, oppure si spacchetta `i, p`.
3. `.max()`. Si sottrae prima di `exp` così i numeri grandi non vanno a infinito.
4. Vero, come tendenza. Non è una legge su ogni singolo dataset.
5. Hai detto "sì" e il caso era "no". Nel cap. 03: un vicino sopra soglia del tipo sbagliato.
6. `(30,)`. `s[7]` è il coseno fra `q` e la riga 7.
7. Falso. Senza il meno sono i tre più bassi. Serve `argsort(-punteggi)[:3]`.
8. l'uguaglianza (`==` dopo normalizzazione). `.strip()` e `.lower()`.
9. `id == 0` non esiste (DataFrame vuoto). Le posizioni si leggono con `.iloc[i]`.
10. Il top-k restituisce sempre qualcuno, anche spazzatura. Sotto soglia quella spazzatura è un falso positivo sicuro. La lista vuota dice "non lo so" e passa la mano a una persona.
