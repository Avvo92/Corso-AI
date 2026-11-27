"""
============================================================================
MODULO 4 — CAPITOLO 05
Hugging Face: il registro dei modelli, come npm
============================================================================

DA DOVE VIENI
-------------
Cap. 04: l'attention riscrive i pezzi prima della media. MiniLM è un encoder.
Cap. 02b: carichi già quel modello con sentence-transformers.

COSA IMPARI QUI
---------------
Hugging Face (HF) è il registro pubblico dei modelli, come npm per i pacchetti.
Qui apri la scatola del tokenizer di MiniLM (già in cache): pezzi, id, maschera.
Non scarichiamo un modello nuovo.

ANALOGIA
--------
npm: cerchi un pacchetto, leggi la scheda, controlli licenza e manutenzione.
HF: cerchi un modello, leggi la model card, controlli lingua, dimensione, licenza.

MAPPA
-----
  Quiz d'ingresso
  1. Model card
  2. Tokenizer: id e pezzi
  3. attention_mask
  4. Scegliere un modello
  Quiz di verifica
  Esercizi
  Progetto: scheda di scelta
  Soluzioni

PRIMA: bridge M04_R04.
Hardware: CPU. Tokenizer locale, local_files_only=True.
"""

# =============================================================================
# QUIZ D'INGRESSO (cap. 04, a freddo)
# =============================================================================
# Q1 · Una riga di softmax può sommare a 2?
# RISPOSTA:
#
# Q2 · Completa: contesto = ________ @ X
# RISPOSTA:
#
# Q3 · Per "trova documenti simili" usi encoder o decoder?
# RISPOSTA:
#
# Q4 · La scala dei punteggi è sqrt del numero di token o della dimensione del vettore?
# RISPOSTA:
#
# Q5 · Vero o Falso: una sottoparola è sempre una parola intera.
# RISPOSTA:
#
# Q6 · CF diversi e titoli identici: la stringa dichiarata nel docstring di
#      verifica_coppia_documenti è "da_rivedere" o "diversi"?
# RISPOSTA:

import numpy as np
from numpy.typing import NDArray

from transformers import AutoTokenizer

NOME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
tokenizer = AutoTokenizer.from_pretrained(NOME, local_files_only=True)


# =============================================================================
# SEZIONE 1 — La scheda, non il download
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — preaddestrato (cap. 04)
# MiniLM arriva con pesi già imparati sul linguaggio generale. "Preaddestrato"
# non vuol dire "già giusto sui cedolini della Torre". La model card ti dice
# lingua, dimensione, licenza, limite di lunghezza. La leggi prima di fidarti.
#
# Ponte web: è il README di un pacchetto npm. Stelle e download non bastano:
# guardi manutenzione, licenza, se parla italiano.

# MINI 1.1
# TODO: tre criteri con cui sceglieresti un modello per titoli di documenti italiani.
# RISPOSTA:


# =============================================================================
# SEZIONE 2 — Il tokenizer: da testo a id
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — sottoparola (cap. 02b / 04)
# Un token è il pezzo emesso dal tokenizer. Una sottoparola è un tipo di token
# (un frammento), non il contrario.
#
# MiniLM usa un tokenizer che mette <s> all'inizio e </s> alla fine
# (i token speciali: segnalibri, non parole del testo).

def mostra_pezzi(testo: str) -> list[str]:
    codifica = tokenizer(testo, return_tensors="np")
    ids = codifica["input_ids"][0].tolist()
    return tokenizer.convert_ids_to_tokens(ids)


print("busta paga ->", mostra_pezzi("busta paga"))
# Misurato: ['<s>', '▁bu', 'sta', '▁paga', '</s>']
print("parola inventata ->", mostra_pezzi("CertificazioneUnicaInventata"))
# Misurato: ['<s>', '▁Certifica', 'zione', 'U', 'nica', 'In', 'venta', 'ta', '</s>']

# La parola mai vista non sparisce: si spezza. È lo stesso motivo per cui
# non hai più "parola sconosciuta" come nel Bag of Words del cap. 01.

# MINI 2.1
# TODO: "busta paga" quanti token ha, speciali inclusi? (conta la lista stampata)
# RISPOSTA:


# =============================================================================
# SEZIONE 3 — attention_mask: chi è vero e chi è imbottitura
# =============================================================================
#
# Per mettere più frasi nello stesso blocco, le corte si allungano con padding
# (zeri in coda). La maschera dice 1 = token vero, 0 = imbottitura.
# Il modello non deve "leggere" gli zeri come parole.

def _conta_inline(attention_mask: NDArray[np.int64]) -> NDArray[np.int64]:
    """Solo per l'esempio. Negli esercizi usa la tua funzione."""
    return attention_mask.sum(axis=1)


maschera_demo = np.array(
    [
        [1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0, 0, 0],
    ],
    dtype=np.int64,
)
print("token veri per frase:", _conta_inline(maschera_demo))
# Misurato: [5 3]


# 3.1 · ORA LA SCRIVI TU — conta_token_veri  [REGOLA 45]
# Input: maschera (n_frasi, lunghezza). Output: un intero per frase, la somma
# della riga (quanti 1).


def conta_token_veri(attention_mask: NDArray[np.int64]) -> NDArray[np.int64]:
    raise NotImplementedError("Somma la maschera per riga.")


print("\nMini 3.1")
try:
    ottenuti = conta_token_veri(maschera_demo)
    assert list(ottenuti) == [5, 3]
    print("conta_token_veri ok", ottenuti)
except NotImplementedError:
    print("conta_token_veri ancora da scrivere (Regola 45).")


# -----------------------------------------------------------------------------
# 🔁 RINFORZO MIRATO — lacuna #70 (stringa dichiarata vs stringa eseguita)
# -----------------------------------------------------------------------------
# Nel cap. 03 il docstring dice: CF diversi → "diversi".
# Il ramo del codice, con titoli uguali, scriveva ancora "da_rivedere".
# L'assert `!= "coerenti"` restava verde e non vedeva il bug.
# Stessa disciplina di una model card: ciò che dichiari deve essere ciò che esce.
#
# MINI 3.2
# TODO: scrivi l'assert giusto sul caso C (titoli identici, CF diverso).
#       Una riga. La stringa è "diversi".
# RISPOSTA:


# =============================================================================
# SEZIONE 4 — Quando NON prendi il modello più scaricato
# =============================================================================
#
# Per la Torre, oggi: encoder piccolo multilingue (quello che hai già).
# Non un decoder da 70B. Non un modello solo inglese se i titoli sono italiani.
# Non un modello senza scheda, come un pacchetto npm senza README.

# MINI 4.1
# TODO: Vero o Falso — "più download = modello giusto per i miei cedolini".
# RISPOSTA:


# =============================================================================
# QUIZ DI VERIFICA
# =============================================================================
# V1 · <s> e </s> sono parole del documento?
# RISPOSTA:
#
# V2 · attention_mask vale 0 su un token di padding. Vero o Falso?
# RISPOSTA:
#
# V3 · Trova l'errore: assert esito != "coerenti"  # il docstring dice "diversi"
# RISPOSTA:
#
# V4 · 💬 FEYNMAN — spiega a un collega web cos'è una model card, senza jargon.
# RISPOSTA:


# =============================================================================
# ESERCIZI
# =============================================================================

# E1 · 🔧 [REFACTORING]
# Il ciclo conta i token veri. Riscrivilo in una riga con .sum(axis=1).
#   conteggi = []
#   for riga in maschera_demo:
#       conteggi.append(int(riga.sum()))
# La tua riga:

# E2 · 🔍 [DEBUG]
# tokenizer("busta paga") restituisce anche <s> e </s>.
# Un collega fa len(testo.split()) e si aspetta lo stesso numero dei token.
# Perché i due numeri non coincidono?
# RISPOSTA:

# E3 · 🧠 [RETRIEVAL] — cap. 04
# 🔁 RIPASSO PROPOSITIVO — softmax per riga
# Si toglie il max della riga, si fa exp, si divide per la somma della riga.
# I pesi sommano a 1. Non è la scala √d: quella sta prima, sui punteggi.
# TODO: riscrivi in 3 righe il corpo di softmax_righe, senza aprire il cap. 04.

# E4 · 🔀 [INTERLEAVING]
# 🔁 RIPASSO PROPOSITIVO — encoder
# MiniLM legge tutta la frase e produce un punto. È un encoder.
# TODO: il tokenizer di questo file prepara l'ingresso di quell'encoder
#       o di un decoder che scrive la prossima parola? Una riga.
# RISPOSTA:

# E5 · 🎯 [COLLOQUIO]
# "Come scegli un modello su Hugging Face?"
# Prima riga obbligatoria: PUNTI CHE VEDO: 3
# I 3 punti: (1) lingua, (2) dimensione che entra in macchina, (3) licenza.
# APPUNTI:

# E6 · ⌨️ [PIPELINE A MEMORIA]
# Su "cedolino di marzo" stampa la lista dei pezzi con mostra_pezzi.
# Poi, a parole: quali pezzi NON sono parole intere?
# RISPOSTA:

# E7 · 🔤 [GLOSSARIO IN CODICE]
# Scrivi scheda_hf(testo) -> dict con chiavi esatte:
#   "pezzi", "n_token", "ha_speciali"
# pezzi = mostra_pezzi(testo)
# n_token = len(pezzi)
# ha_speciali = True se "<s>" è nella lista

# E8 · 🌐 [CROSS-CAPITOLO]
# Tre pezzi: tokenizer (questo capitolo), attention (cap. 04), match esatto (cap. 03).
# Due titoli "CU 2025" e "Certificazione Unica 2025", e nel testo un CF.
# TODO: quale pezzo decide se sono la stessa persona? Una riga.
# RISPOSTA:


# =============================================================================
# 🏗️ PROGETTO — scheda di scelta (niente download)
# =============================================================================
# def scelta_modello_torre() -> dict:
#   "compito_ricerca": "encoder"
#   "lingua": "multilingue"   # i titoli sono anche in italiano
#   "perche": str             # una frase
#
# assert scelta_modello_torre()["compito_ricerca"] == "encoder"
# assert scelta_modello_torre()["lingua"] == "multilingue"


def scelta_modello_torre() -> dict:
    """Quale famiglia e quale lingua per la ricerca documenti della torre."""
    raise NotImplementedError("Compila il dict. Gli assert sono nel commento sopra.")


# =============================================================================
# SOLUZIONI
# =============================================================================
# Q1 no, somma 1.
# Q2 pesi
# Q3 encoder
# Q4 dimensione del vettore (shape[1]), non il numero di token.
# Q5 Falso.
# Q6 "diversi"
# busta paga: 5 token, speciali inclusi.
# conta_token_veri: return attention_mask.sum(axis=1)
# Mini 3.2: assert esito == "diversi"
# V1 no, sono segnalibri.
# V2 Vero.
# V3 l'assert è troppo largo: passa anche con "da_rivedere".
# E1: conteggi = maschera_demo.sum(axis=1)
# E2: il tokenizer spezza e aggiunge <s> e </s>; split() conta parole.
# E4: prepara l'ingresso dell'encoder MiniLM.
# E8: il match esatto sul codice fiscale.
# scelta_modello_torre: encoder + multilingue, perché i titoli non sono solo inglesi.
