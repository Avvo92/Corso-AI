# Diario sessione — Capitolo 04 — Transformer spiegato

| Campo | Valore |
|-------|--------|
| **Modulo** | M04 — NLP, Embeddings & Transformers |
| **File capitolo** | `04_transformer_spiegato.py` |
| **File diario** | `M04_C04_transformer_spiegato_sessione.md` |
| **Stato** | chiuso 27/11/2026 (anticipata, su richiesta) |
| **Voto difficoltà** | 6 |

---

## Obiettivi del capitolo (per il mentor)

- Attention su un giocattolo verificato (statico 1.0 → contestuale 0.8251)
- `softmax_righe` scritta dallo studente (Regola 45)
- Tre famiglie per il lavoro della torre; match esatto resta fuori dall'attention
- Mock interview in chat (Regola 27), non nel file
- Quiz ingresso a freddo su #67 (token/sottoparola), #69/#70 (esito e match esatto), #71 (tupla vs punteggio)

---

## Domande durante lo studio

_(nessuna ancora)_

---

## Valutazioni esercizi / quiz / mini-esercizi

> Append-only.

### 2026-11-09 — Quiz ingresso Q1
- **Rif:** `04_transformer_spiegato.py` Q1 (`embedda("cedolino", modello).shape`)
- **Voto (1° tentativo):** 10/10
- Risposta `(1, 384)` corretta: stringa → lista interna → sempre matrice
- Conferma a freddo lacuna **#66** (già 🟢)
- Next: Q2–Q8 (attenzione #67 token/sottoparola, #71 filtro su tupla, #70 esito `"diversi"`)

### 2026-11-09 — Quiz ingresso Q2
- **Rif:** `04_transformer_spiegato.py` Q2 (token / sottoparola)
- **Voto (1° tentativo):** 8/10
- Corretto: No, non è sempre una parola intera; spesso è un frammento
- Manca: definizione di *token* (= pezzo emesso dal tokenizer; la sottoparola è un *tipo* di token)
- Esempio `ventresca → ventre` ok come intuizione; #67 → 🟡
- Next: Mini 3.3 + Q3–Q8

### 2026-11-09 — Quiz ingresso Q3
- **Rif:** `04_transformer_spiegato.py` Q3 (`note["id"] == 0`)
- **Voto (1° tentativo):** 9/10
- Corretto: id 0 non esiste (CSV parte da 1)
- Extra non chiesto ma utile: filtro → DataFrame vuoto; per la prima riga usare `iloc[0]`
- Conferma a freddo lacuna **#68** (già 🟢)

### 2026-11-09 — Quiz ingresso Q4
- **Rif:** `04_transformer_spiegato.py` Q4 (CF e coseno)
- **Voto (1° tentativo):** 10/10
- Falso + match esatto + normalizza/strip: corretto; letterale ≠ coseno
- Lacuna **#69** → 🟢 (chiusura formale a freddo)

### 2026-11-09 — Quiz ingresso Q5
- **Rif:** `04_transformer_spiegato.py` Q5 (filtro su `vicini`)
- **Voto (1° tentativo):** 10/10
- Condizione `p > soglia` corretta (anche `p >= soglia` ok se dichiarata); spacchetta `(i, p)`
- Lacuna **#71** → 🟢 a freddo (non confronta la tupla intera)

### 2026-11-09 — Quiz ingresso Q6
- **Rif:** `04_transformer_spiegato.py` Q6 (match_utils CF uguali, titoli sotto soglia)
- **Voto (1° tentativo):** 10/10
- `"da_rivedere"` corretto (CF uguali ≠ titoli abbastanza vicini)

### 2026-11-25 — Quiz ingresso Q7
- **Rif:** `04_transformer_spiegato.py` Q7 (CF diversi + titoli identici)
- **Voto (1° tentativo):** 6/10
- Ok: non può uscire `"coerenti"`
- Errato: stringa del docstring = `"diversi"`, non `"da_rivedere"` (quel ramo è il bug del codice, lacuna **#70**)
- Next: Mini 3.4 + fix ramo in `match_utils.py`

### 2026-11-25 — Quiz ingresso Q8
- **Rif:** `04_transformer_spiegato.py` Q8 (classifica poi cerca)
- **Voto (1° tentativo):** 10/10
- Classificatore = sottoinsieme; coseno = ranking dentro. Quiz ingresso Q1–Q8 chiuso (media ~9.1; unico buco Q7/#70)

### 2026-11-25 — Mini 1.1
- **Rif:** `04_transformer_spiegato.py` Mini 1.1 (`X_fiume[0]` vs `X_conto[0]`)
- **Voto (1° tentativo):** 10/10
- Sì, uguali: stessa riga statica "banca" `[1,0,0,0]` in entrambe le frasi

### 2026-11-25 — Mini 1.2
- **Rif:** `04_transformer_spiegato.py` Mini 1.2 (perché tabella 3×3 non 3×384)
- **Voto (1° tentativo):** 9.5/10
- Corretto: celle = relazioni token↔token (anche con sé). 384 = dimensioni del vettore, spariscono nel prodotto scalare

### 2026-11-25 — Mini 2.1 / softmax_righe (1° tentativo)
- **Rif:** `04_transformer_spiegato.py` `softmax_righe`
- **Voto (1° tentativo):** 4/10
- Idea ok (max → exp → normalizza) ma: (1) `return` usa `exp_demo` invece di `exp`; (2) manca `axis=1, keepdims=True` (max/sum per RIGA, non su tutta la matrice)
- Next: fix e rilanciare Mini 2.1

### 2026-11-26 — Mini 2.1 / softmax_righe (post-feedback)
- Fix parziale: `axis=1` ok come idea; manca `keepdims=True` (broadcast sbagliato) e manca `/ sum` → non è ancora softmax
- Voto 1° tentativo resta **4/10**; in corso di correzione

### 2026-11-26 — softmax_righe tentativo successivo
- `max(..., keepdims=True)` ok
- Errato: `-` al posto di `/`; `np.exp(..., axis=...)` non esiste → serve `np.exp(...).sum(axis=1, keepdims=True)`

### 2026-11-26 — softmax_righe (versione corretta, post-feedback)
- Versione: `max keepdims` + `exp / exp.sum(axis=1, keepdims=True)` → **ok** (verificata)
- Voto 1° tentativo resta **4/10**; fix post-feedback **10/10**
- Nota: su disco poteva esserci ancora la versione con `-`; salvare e togliere il `try` in Mini 2.1

### 2026-11-26 — Mini 3.1
- **Rif:** somma pesi + perché cos contestuale < statico
- **Voto (1° tentativo):** 9.5/10
- TODO1: somma 1 ok. TODO2: due "banca" contestualizzate diverse → cos < 1 ok (formulazione "con se stesso" un filo imprecisa ma concetto giusto)

### 2026-11-26 — Mini 3.2
- **Rif:** filtro `(i, p)` su `pesi_fiume[0]` con `p >= 0.30`
- **Voto (1° tentativo):** 10/10
- Resta 1 coppia (~0.45); 0.27 e 0.27 sotto soglia. Unpack corretto (rinforzo #71)

### 2026-11-26 — Mini 3.3
- **Rif:** "sottoparola è un tipo di __________"
- **Voto (1° tentativo):** 10/10
- Completato con **token**. Lacuna **#67** → 🟢

### 2026-11-26 — Mini 4.1
- **Rif:** perché due teste / due cose nella busta paga
- **Voto (1° tentativo):** 9.5/10
- Ok: due punti di vista / aspetti diversi. Extra non obbligatorio: due bilanci softmax indipendenti

### 2026-11-26 — Mini 5.1
- **Rif:** V/F posizione e permute token
- **Voto (1° tentativo):** 10/10
- Vero: senza posizione l'attention è invariante all'ordine (stessi punteggi a permutazione)

### 2026-11-26 — Mini 6.2
- **Rif:** encoder / decoder / enc-dec per 3 compiti
- **Voto (1° tentativo):** 10/10
- a) encoder b) decoder c) encoder-decoder — corretto

### 2026-11-26 — Mini 7.1
- **Rif:** preaddestrato ≠ già giusto sul dominio
- **Voto (1° tentativo):** 9.5/10
- Ok: generale vs dominio specifico; migliorie (fine-tune/LoRA) implicite

### 2026-11-26 — Quiz verifica V1
- **Rif:** softmax riga può sommare a 2?
- **Voto (1° tentativo):** 10/10
- Falso: somma a 1

### 2026-11-26 — Quiz verifica V2
- **Rif:** embedding contestuale "banca" uguale nelle due frasi?
- **Voto (1° tentativo):** 10/10
- Falso + contaminazione dal contesto / spostamento nello spazio — ok

### 2026-11-26 — Quiz verifica V3
- **Rif:** softmax su matrice (3,3) senza axis
- **Voto (1° tentativo):** 8.5/10
- Ok: serve `axis=1` + keepdims. Typo `keepsdim`→`keepdims`. Manca anche max-per-riga (stabilità)

### 2026-11-26 — V3 post-feedback
- Tentativo: max dopo `exp` → ordine errato. Corretto: `punteggi - max`, poi `exp`, poi `/ sum`
- Fix successivo: formula corretta (max sui punteggi → exp → / sum). Post-feedback **10/10**

### 2026-11-26 — Quiz verifica V4
- **Rif:** def query / chiave / valore
- **Voto (1° tentativo):** 8.5/10
- Q e K ok; Value meglio come «cosa consegno» non «cosa sono» (non è identità)
- Fix: «cosa consegno se mi scelgono?» → post-feedback **10/10**

### 2026-11-26 — Quiz verifica V5
- **Rif:** contesto = ______ @ X
- **Voto (1° tentativo):** 3/10
- Risposto `X.T @ X` (punteggi/gram). Serve la matrice dei **pesi** (dopo softmax): `pesi @ X`
- 2° tentativo: `Wk @ X` ancora no (proiezione Key). Blank = **pesi** post-softmax
- 3°: `pesi @ X` corretto. Post-feedback **10/10**

### 2026-11-26 — Quiz verifica V6
- **Rif:** BERT-like o GPT-like per documenti simili
- **Voto (1° tentativo):** 10/10
- BERT-like (encoder / MiniLM) — corretto

### 2026-11-26 — Quiz verifica V8 Feynman
- **Rif:** attention a collega web, 5 righe
- **Voto (1° tentativo):** 9.5/10
- Analogia ingredienti + etichette (Q/K) + mescola + contaminazione = riscrittura. Idea obbligatoria presente

### 2026-11-26 — Quiz verifica V9
- **Rif:** manca scala su (X@X.T)
- **Voto (1° tentativo):** 7/10
- Ok: manca `/sqrt(d)`. Errato: `sqrt(X.shape[0])` (=n) invece di `sqrt(X.shape[1])` (=d). Softmax non "esplode" i pesi: diventa a picco (un peso≈1)

### 2026-11-27 — V9 post-feedback
- `/ np.sqrt(X.shape[1])` + spiegazione softmax a picco → **10/10** post-feedback
- Nit: commento residuo «senza dividere per la scala» sulla riga già corretta

### 2026-11-27 — Quiz verifica V10
- **Rif:** CUD vs Certificazione Unica — quale pezzo avvicina
- **Voto (1° tentativo):** 10/10
- Attention (contesti simili → vettori contestuali vicini); media eredita

### 2026-11-27 — Quiz verifica V11
- **Rif:** perché `E @ q` vuole encoder non decoder
- **Voto (1° tentativo):** 8/10
- Ok: encoder → senso di frase chiusa; decoder non dà quel punto. Manca esplicito: `E @ q` cerca su vettori stabili; decoder predice il token successivo

### 2026-11-27 — E1 refactoring
- **Rif:** ciclo → `(X @ X.T) / sqrt(d)`
- **Voto (1° tentativo):** 10/10
- Riga corretta; shape (n, n) ok

### 2026-11-27 — E2 debug softmax
- **Rif:** overflow exp(1000) → nan
- **Voto (1° tentativo):** 5.5/10
- Idea max→0 ok; codice usa `e` prima di definirla (serve `riga`); spiega "log" ma esplode l'`exp`
- Fix: `riga - riga.max()` + exp + spiegazione exp → post-feedback **10/10** (verificato su [1000,0,0])

### 2026-11-27 — E3 retrieval top_k
- **Rif:** `new_top_k` + `pesi_conto[0]` k=2
- **Voto (1° tentativo):** 10/10
- `argsort(-arr)[:k]` + coppie (i, valore); atteso indici 0 e 2 (sé e "conto")

### 2026-11-27 — E4 interleaving
- **Rif:** coseno embedda vs ctx_fiume[0]/ctx_conto[0]
- **Voto (1° tentativo):** 10/10
- Frase intera (dopo pool) vs stessa parola contestualizzata in due frasi — ok

### 2026-11-27 — E5 colloquio attention 60s
- **Rif:** 4 punti obbligatori + «PUNTI CHE VEDO: 4»
- **Voto (1° tentativo):** 7/10
- Contenuto (1)(2)(3) ok; (4) match esatto ok. Manca riga obbligatoria «PUNTI CHE VEDO: 4» (pattern #6). Troppo lungo per 60s; «ordine» non è il no-go tipico (c’è la posizione)

### 2026-11-27 — E6 pipeline a memoria
- **Rif:** P2→P3→P4 su X_conto + coseno ctx[0] vs banca
- **Voto (1° tentativo):** 9.5/10
- Pipeline ok (scala, softmax_righe, @X); coseno < 1 verificato. Manca solo la riga «cosa avevi dimenticato»
- Aggiunto «nulla» → post-feedback **10/10**

### 2026-11-27 — E7 glossario in codice
- **Rif:** `scheda_attention` chiavi esatte + pipeline Sez.3
- **Voto (1° tentativo):** 10/10
- Q=K=V=X, punteggi/pesi/contesto ok. Nit: print dice «Esercizio 8»

### 2026-11-27 — E8 cross-capitolo
- **Rif:** chi decide stessa persona (CF diversi, titoli uguali)
- **Voto (1° tentativo):** 10/10
- Match esatto sul CF — corretto (attention/coseno non promuovono)

---

## Lacune e dubbi ancora aperti

- #70 resta 🔴: Mini 3.4 non svolto; `match_utils` non allineato al docstring
- Pattern #6: E5 senza «PUNTI CHE VEDO: 4»
- Saltati su richiesta (non sono voti): V7, E9, E10, `scelta_famiglia_torre`, mock

### 2026-11-27 — Chiusura capitolo
- Voto difficoltà **6**/10
- Non si riapre il file del capitolo. Rinforzi #70 e pattern #6 nel cap.05

---

## Note per il capitolo successivo (mentor)

- _
