# Diario sessione — Capitolo 05 — Hugging Face

| Campo | Valore |
|-------|--------|
| **Modulo** | M04 — NLP |
| **File capitolo** | `05_huggingface_pipeline.py` |
| **Stato** | da svolgere (scritto in chiusura cap. 04, 27/11/2026) |
| **Voto difficoltà** | — |

---

## Obiettivi del capitolo (per il mentor)

- Tokenizer MiniLM già in cache (`local_files_only`)
- `conta_token_veri` scritta dallo studente (Regola 45)
- Model card = README del modello
- Rinforzo #70 (assert sulla stringa dichiarata) e pattern #6 (riga «PUNTI CHE VEDO: 3»)

---

## Valutazioni esercizi / quiz / mini-esercizi

> Append-only.

### 2026-11-30 — Bridge R04 es.1
- **Rif:** `M04_R04` A1 — `riga.sum()` arrotondato a 1 decimale
- **Voto (1° tentativo):** 10/10
- `0.2+0.5+0.3 = 1.0` → `round(..., 1)` = `1.0`

### 2026-11-30 — Bridge R04 es.2
- **Rif:** `M04_R04` A2 — `P.max()` vs massimo per riga
- **Voto (1° tentativo):** 10/10
- Corretto: `massimi = P.max(axis=1)` → `[2. 3.]`. Bonus (non richiesto): con sottrazione tipo softmax serve anche `keepdims=True`.

### 2026-11-30 — Bridge R04 es.3
- **Rif:** `M04_R04` A3 — completa `e.sum(axis=1, ________)`
- **Voto (1° tentativo):** 10/10
- Corretto: `keepdims=True` (ha riscritto la riga intera: `pesi = e / e.sum(axis=1, keepdims=True)`).

### 2026-11-30 — Bridge R04 es.4
- **Rif:** `M04_R04` B4 — Q / K / V in una frase ciascuno
- **Voto (1° tentativo):** 8.5/10
- Q ok («cosa cerca»). K ok come idea («quale ricerca soddisfa» ≈ cosa offro al matching). V: ha usato «offre» (linguaggio da Key); in corso V = «cosa consegna/porta». Typos minori: soddisfa, definisce.

### 2026-11-30 — Bridge R04 es.5
- **Rif:** `M04_R04` B5 — V/F codifica di posizione
- **Voto (1° tentativo):** 10/10
- Vero: senza posizione in Q/K/V, scambiare due token non cambia i punteggi.

### 2026-12-01 — Bridge R04 es.6
- **Rif:** `M04_R04` B6 — completa `contesto = ________ @ X`
- **Voto (1° tentativo):** 10/10
- Corretto: `pesi` → `contesto = pesi @ X`.

### 2026-12-01 — Bridge R04 es.7
- **Rif:** `M04_R04` B7 — encoder / decoder / encoder-decoder per vicini semantici
- **Voto (1° tentativo):** 10/10
- Corretto: encoder (punto nello spazio, non generazione).

### 2026-12-01 — Bridge R04 es.8
- **Rif:** `M04_R04` B8 — scala attention `sqrt(shape[0])` vs `shape[1]`
- **Voto (1° tentativo):** 10/10
- Corretto: `sqrt(X.shape[1])` = dimensione del vettore; `shape[0]` = n. token.

### 2026-12-01 — Bridge R04 es.9
- **Rif:** `M04_R04` C9 — assert CF diversi (#70)
- **Voto (1° tentativo):** 10/10
- Corretto: `assert esito == "diversi"` (non `!= "coerenti"`, troppo largo). Concetto #70 ok a freddo; ramo in `match_utils` resta da allineare.

### 2026-12-01 — Bridge R04 es.10 (+ bridge chiuso)
- **Rif:** `M04_R04` C10 — multi-head vs una testa più larga
- **Voto (1° tentativo):** 8.5/10
- Idea ok (due punti di vista / attention spezzata). Manca il pezzo «due bilanci di pesi separati, non un solo compromesso». Bridge R04 completato (media alta; solo 4 e 10 sotto il 10).

### 2026-12-01 — Cap.05 quiz ingresso Q1
- **Rif:** `05_huggingface_pipeline.py` Q1 — riga softmax somma a 2?
- **Voto (1° tentativo):** 10/10
- No: una riga di softmax somma sempre a 1.

### 2026-12-01 — Cap.05 quiz ingresso Q2
- **Rif:** `05_huggingface_pipeline.py` Q2 — contesto = ________ @ X
- **Voto (1° tentativo):** 10/10
- Corretto: `pesi`.

### 2026-12-01 — Cap.05 quiz ingresso Q3
- **Rif:** `05_huggingface_pipeline.py` Q3 — encoder o decoder per documenti simili
- **Voto (1° tentativo):** 10/10
- Corretto: encoder.

### 2026-12-01 — Cap.05 quiz ingresso Q4
- **Rif:** `05_huggingface_pipeline.py` Q4 — scala sqrt(token) vs sqrt(dim)
- **Voto (1° tentativo):** 10/10
- Corretto: dimensione del vettore (`shape[1]`).

### 2026-12-01 — Cap.05 quiz ingresso Q5
- **Rif:** `05_huggingface_pipeline.py` Q5 — sottoparola = parola intera?
- **Voto (1° tentativo):** 10/10
- Falso: sottoparola è un tipo di token (#67 tenuto).

### 2026-12-01 — Cap.05 quiz ingresso Q6 (+ ingresso chiuso)
- **Rif:** `05_huggingface_pipeline.py` Q6 — docstring CF diversi
- **Voto (1° tentativo):** 10/10
- Corretto: `"diversi"` (#70 concetto a freddo). Quiz ingresso Q1–Q6 tutti 10/10.

### 2026-12-01 — Cap.05 Mini 1.1
- **Rif:** tre criteri modello per titoli IT
- **Voto (1° tentativo):** 8/10
- Ok: dimensione, licenza, limite lunghezza. Manca il criterio più specifico della consegna: **lingua** (IT/multilingue). Typo: licensa → licenza.

### 2026-12-01 — Cap.05 Mini 1.1 (post-feedback)
- **Rif:** stessa consegna, risposta rivista
- **Voto (2° tentativo richiesto):** 9.5/10
- Lingua inserita. Nuanza: «solo italiano» non è obbligatorio — basta IT o multilingue che copra l’IT (MiniLM del corso). Typo ancora: licensa → licenza.

### 2026-12-01 — Cap.05 Mini 2.1
- **Rif:** quanti token `mostra_pezzi("cedolino di marzo")`
- **Voto (1° tentativo):** 10/10
- 7 token: `['<s>', '▁ce', 'do', 'lino', '▁di', '▁marzo', '</s>']` (verificato).

### 2026-12-01 — Cap.05 Mini 3.1 + 3.2
- **Rif:** pezzi non interi; perché cedolino vs il
- **Voto (1° tentativo):** Mini 3.1 **5/10** — ha nominato le parole intere spezzate (`certificazione`, `unica`) invece dei pezzi della lista (`zione`, `venta`, …). Mini 3.2 **8.5/10** — idea frequenza/statistica ok; formulazione un po’ circolare.
- Next: riprendere 3.1 nominando 2 token dalla lista stampata.

### 2026-12-01 — Cap.05 Mini 3.1 (post-feedback)
- **Rif:** stessa consegna, pezzi dalla lista
- **Voto (2° tentativo richiesto):** 9.5/10
- `zione` ok; `_certifica` ≈ `▁Certifica` (è lo stesso pezzo: underscore speciale del tokenizer, non `_` ASCII).

### 2026-12-01 — Cap.05 Mini 3.3
- **Rif:** limite 128 conta le parole?
- **Voto (1° tentativo):** 10/10
- Falso: conta i token.

### 2026-12-01 — Chat: padding / maschera
- Ha collegato da solo padding+maschera a `embedda` su più frasi (stessa shape del batch). Allineamento corretto; chiarito che vale per qualsiasi tensore in batch, non solo NumPy. In chat successiva: maschera = mappa 0/1 sui posti (non contiene i vettori).

### 2026-12-01 — Cap.05 Mini 4.1
- **Rif:** perché maschera se padding = zeri?
- **Voto (1° tentativo):** 5/10
- Ha descritto il **padding** (batch / stessa shape), non la **maschera**. Il punto: gli zeri restano posizioni nel tensore; senza maschera l’attention li tratta come pezzi. Pandas non c’entra.

### 2026-12-01 — Cap.05 Mini 4.1 (post-feedback)
- **Rif:** stessa consegna
- **Voto (2° tentativo richiesto):** 9.5/10
- Corretto: distingue token veri vs padding. Bonus implicito (non obbligatorio): così non entrano nell’attention.

### 2026-12-01 — Cap.05 Mini 4.2 `conta_token_veri`
- **Rif:** Regola 45 — somma maschera per riga
- **Voto (1° tentativo):** 10/10
- `attention_mask.sum(axis=1)` → `[5, 3]`, assert ok.

### 2026-12-01 — Cap.05 Mini 4.3
- **Rif:** assert caso C (#70)
- **Voto (1° tentativo):** 10/10
- `assert esito == "diversi"`.

### 2026-12-01 — Cap.05 Mini 5.1
- **Rif:** MiniLM legge oltre 128 pezzi?
- **Voto (1° tentativo):** 10/10
- Falso + nuance 126 contenuto + `<s>`/`</s>` nel tetto 128. (Nota: tokenizer HF grezzo `model_max_length=512`; nel corso/ST MiniLM il tetto operativo è 128.)

### 2026-12-02 — Cap.05 Mini 6.1
- **Rif:** più download = modello giusto per cedolini?
- **Voto (1° tentativo):** 10/10
- Falso: i download non sostituiscono lingua / famiglia / licenza / dimensione.

### 2026-12-02 — Chat: pipeline vs scatola aperta
- Collega `embedda`/ST a scorciatoia tipo `pipeline()`. Conclude da solo: `input_ids` + `attention_mask` utili per debug. Domande: etichette fisse vs zero-shot; model card e altri task di `pipeline()`.

### 2026-12-02 — Cap.05 quiz verifica V1
- **Rif:** `<s>` / `</s>` parole del documento?
- **Voto (1° tentativo):** 10/10
- No: token speciali di inizio/fine.

### 2026-12-02 — Cap.05 quiz verifica V2
- **Rif:** attention_mask = 0 sul padding?
- **Voto (1° tentativo):** 10/10
- Vero.

### 2026-12-02 — Cap.05 quiz verifica V3
- **Rif:** errore assert `!= "coerenti"` (#70)
- **Voto (1° tentativo):** 10/10
- Fix corretto: `assert esito == "diversi"`.

### 2026-12-02 — Cap.05 quiz verifica V4
- **Rif:** definizione model card
- **Voto (1° tentativo):** 10/10
- Scheda/carta d’identità: info d’uso e casi appropriati (= README del modello).

### 2026-12-02 — Cap.05 quiz verifica V5
- **Rif:** testo → token → ________ → embedding
- **Voto (1° tentativo):** 10/10
- Corretto: `input_ids`.

### 2026-12-02 — Cap.05 quiz verifica V6
- **Rif:** shape `tokenizer(["a","a b"], padding=True)`
- **Voto (1° tentativo):** 4/10
- Ha messo `(2, 2)` contando solo le “parole”. Misurato: `(2, 4)` — `<s>`/`</s>` + padding sulla prima (`['<s>','▁a','</s>','<pad>']` vs `['<s>','▁a','▁b','</s>']`).

### 2026-12-02 — Cap.05 quiz verifica V6 (post-feedback)
- **Rif:** stessa consegna
- **Voto (2° tentativo richiesto):** 10/10
- `(2, 4)` corretto.

### 2026-12-02 — Cap.05 quiz verifica V7
- **Rif:** tokenizer garantisce parole intere?
- **Voto (1° tentativo):** 10/10
- Falso: spezza in sottoparole (fusioni statistiche BPE).

### 2026-12-02 — Cap.05 quiz verifica V8 (Feynman)
- **Rif:** padding + maschera (analogia busta)
- **Voto (1° tentativo):** 8/10
- Meccanismo ok (rettangolo, riempimento, maschera 1/0, non influenzano calcolo). Manca l’analogia della **busta** richiesta; un po’ lungo; pandas non c’entra. Quiz verifica chiuso.

### 2026-12-02 — Cap.05 E1
- **Rif:** refactoring `sum(axis=1)`
- **Voto (1° tentativo):** 10/10
- `conteggi = maschera_demo.sum(axis=1)`.

### 2026-12-02 — Cap.05 E2
- **Rif:** debug `split()` vs tokenizer
- **Voto (1° tentativo):** 10/10
- Speciali + sottoparole: 2 parole vs 5 token (`busta paga`).

### 2026-12-02 — Cap.05 E3
- **Rif:** retrieval `softmax_righe`
- **Voto (1° tentativo):** 9.5/10
- Corretto (max keepdims + exp + somma riga). Nota stile: `np.exp(spostati)` calcolato due volte — meglio `e = np.exp(spostati)` poi `e / e.sum(...)`.

### 2026-12-02 — Cap.05 E4
- **Rif:** interleaving — tokenizer per encoder o decoder?
- **Voto (1° tentativo):** 10/10
- Encoder MiniLM; bonus: tokenizer legato al modello.

### 2026-12-02 — Cap.05 E5
- **Rif:** colloquio scelta modello HF — pattern #6
- **Voto (1° tentativo):** 6.5/10
- I 3 punti (lingua, dimensione, licenza) ok. **Manca la riga obbligatoria** `PUNTI CHE VEDO: 3` → pattern #6 ancora attivo. Nuanza: «solo italiano» non obbligatorio (basta IT/multilingue).

### 2026-12-02 — Cap.05 E5 (post-feedback)
- **Rif:** stessa consegna
- **Voto (2° tentativo richiesto):** 10/10
- `PUNTI CHE VEDO: 3` presente; lingua IT o multilingue con IT; dimensione; licenza.

### 2026-12-02 — Cap.05 E6
- **Rif:** pipeline a memoria — pezzi non interi su «cedolino di marzo»
- **Voto (1° tentativo):** 10/10
- Ha stampato la lista; pezzi non interi: `▁ce`, `do`, `lino` (corretti).

### 2026-12-02 — Cap.05 E7
- **Rif:** `scheda_hf` glossario in codice
- **Voto (1° tentativo):** 10/10
- Chiavi ok; `n_token=len(pezzi)`; `ha_speciali = "<s>" in pezzi`.

### 2026-12-02 — Cap.05 E8
- **Rif:** cross-capitolo — chi decide stessa persona?
- **Voto (1° tentativo):** 10/10
- Match esatto sul CF (non tokenizer/attention sui titoli).

### 2026-11-30 — Ampliamento capitolo 05
- Capitolo esteso su richiesta dello studente (teoria + mini + V1–V8 + E1–E10).
- Eseguito end-to-end con venv: exit 0.
- Numeri verificati: `input_ids` "busta paga" = `[0, 373, 590, 27823, 2]`; batch due frasi → shape `(2, 6)`, maschera `[[1 1 1 1 0 0], [1 1 1 1 1 1]]`.
- `conta_token_veri` resta da scrivere (Regola 45).

### 2026-11-30 — Aggiunti 3 blocchi di teoria (richiesta studente)
- Sez. 3.1: meccanismo BPE (analogia corsivo → fusione coppie frequenti → esempio misurato `certificazione unica` → 🔴 errore tipico).
- Sez. 3.2: frammentazione multilingue — IT 8 parole → 13 token vs EN 5 → 9 (misurato); limite 128 pesa di più sull'italiano; link chunking M6.
- Sez. 7: `pipeline()` quando sì / quando no + anti-pattern produzione.
- Mini aggiunti: 3.2, 3.3, 7.2. Eseguito: exit 0.

---

## Lacune e dubbi ancora aperti

- #70 ancora 🔴 in arrivo dal cap. 04

---

## Note per il capitolo successivo (mentor)

- _
