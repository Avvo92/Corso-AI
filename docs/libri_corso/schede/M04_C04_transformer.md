# Scheda mentor — M4 cap.04 `04_transformer_spiegato.py`

> Fonte: **[ALAMMAR]** cap. 1 e The Illustrated Transformer (idea Q/K/V, softmax per riga,
> più teste, posizione). **[NLP-TRANS]** cap. 3 solo come nome delle tre famiglie.
> Riformulato nel capitolo (Regola 44d). Numeri del giocattolo verificati il 09/11/2026.

## Cosa è entrato nel capitolo

1. **Embedding statico vs contestuale** su 3 token e 4 dimensioni, matrici identità
   come Q=K=V. Coseno statico fra le due "banca" = **1.0**. Dopo attention = **0.8251**.
2. **Softmax per riga** con sottrazione del massimo. Pesi "banca del fiume" riga 0:
   `[0.4519, 0.2741, 0.2741]`. "banca del conto": `[0.4392, 0.2664, 0.2944]`.
   Scala = `sqrt(4) = 2`.
3. **Tre famiglie per il lavoro**, non per il paper: encoder = cercare (MiniLM),
   decoder = scrivere (M5), encoder-decoder = leggere e produrre un altro testo.
4. **Posizione** come somma, collegata al limite Bag of Words del cap. 01.
5. **Regola 45:** `softmax_righe` e `scelta_famiglia_torre` le scrive lo studente.
   L'esempio guidato usa `_softmax_inline`, così il file gira prima della sua funzione.

## Cosa è stato scartato

- Multi-head implementato, maschere causali in codice, formule di paper.
- Estrazione dei pesi reali di MiniLM (instabile da spiegare, non serve al meccanismo).
- Training da zero.

## Verifica

`python 04_transformer_spiegato.py` → exit 0. Stampa i tre numeri sopra e il
messaggio che `softmax_righe` è ancora da scrivere.
