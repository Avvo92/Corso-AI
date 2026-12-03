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
Apri la scatola del tokenizer di MiniLM (già in cache): pezzi, id, maschera,
batch. Non scarichiamo un modello nuovo.

ANALOGIA
--------
npm: cerchi un pacchetto, leggi il README, guardi licenza e manutenzione.
HF: cerchi un modello, leggi la model card, controlli lingua, dimensione, licenza.

MAPPA
-----
  Quiz d'ingresso
  1. Model card = README del modello
  2. Tokenizer: testo → id
  3. Sottoparole
  4. attention_mask
  5. Padding e batch
  6. Scegliere un modello
  7. pipeline(): la scorciatoia
  Quiz di verifica
  Esercizi
  Progetto: scheda di scelta
  Soluzioni

TERMINI NUOVI
-------------
model card · input_ids · token speciali · attention_mask · padding · batch ·
truncation · pipeline · task

PRIMA: bridge M04_R04.
Hardware: CPU. Tokenizer locale, local_files_only=True.
Privacy: solo testi del corso, mai documenti reali in HF online.
"""

# =============================================================================
# QUIZ D'INGRESSO (cap. 04, a freddo)
# =============================================================================
# Q1 · Una riga di softmax può sommare a 2?
# RISPOSTA:
# No. il softmax somma sempre 1.
#
# Q2 · Completa: contesto = ________ @ X
# RISPOSTA:
# pesi @ X
#
# Q3 · Per "trova documenti simili" usi encoder o decoder?
# RISPOSTA:
# encoder
#
# Q4 · La scala dei punteggi è sqrt del numero di token o della dimensione del vettore?
# RISPOSTA:
# dimensione del vettore
#
# Q5 · Vero o Falso: una sottoparola è sempre una parola intera.
# RISPOSTA:
# Falso. sottoparola è un tipo di token.
#
# Q6 · CF diversi e titoli identici: la stringa dichiarata nel docstring è
#      "da_rivedere" o "diversi"?
# RISPOSTA:
# diversi

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from transformers import AutoTokenizer

from testo_utils import PERCORSO_DATI

NOME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
tokenizer = AutoTokenizer.from_pretrained(NOME, local_files_only=True)


# =============================================================================
# SEZIONE 1 — Model card = README del modello
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — preaddestrato (cap. 04)
# MiniLM arriva con pesi già imparati sul linguaggio generale. "Preaddestrato"
# non vuol dire "già giusto sui cedolini della Torre".
#
# La model card è il foglietto illustrativo del modello. Come il README di un
# pacchetto npm: se manca o è finto, la dipendenza non va in produzione.
#
# Le voci che leggi davvero:
#   • lingua (multilingue ≠ "va bene tutto")
#   • dimensione (entra nella tua macchina?)
#   • licenza (puoi usarla sul lavoro?)
#   • limite di lunghezza (128 pezzi per MiniLM)
#   • come è stata allenata e su cosa
#   • quando NON usarla

# MINI 1.1
# TODO: tre criteri con cui sceglieresti un modello per titoli di documenti
#       italiani (una riga ciascuno).
# RISPOSTA:
# 1)  Lingua: sapendo che lavoreremo solo su documenti italiani, meglio usare un modello specializzato solo sulla lingua italiana.
# 2)  licensa: importante visto che la utilizzeremo in ambito lavorativo, e dobbiamo avere tutti gli opportuni permessi in base al nostro tipo di utilizzo.
# 3)  limite di lunghezza: dobbiamo verificare se la capienza dell'input basta, e come gestire eventuali tagli.


# =============================================================================
# SEZIONE 2 — Il tokenizer: da testo a id
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — token (cap. 02b / 04)
# Un token è il pezzo emesso dal tokenizer. Non è sempre una parola intera.
#
# Il modello non legge lettere: legge id di token. La pipeline mentale è:
#
#   testo → pezzi (token) → numeri (input_ids) → embedding → attention → …
#
# Qui ci fermiamo sui primi due passi. Gli embedding li hai già visti nel 02b.

def mostra_pezzi(testo: str) -> list[str]:
    codifica = tokenizer(testo, return_tensors="np")
    ids = codifica["input_ids"][0].tolist()
    return tokenizer.convert_ids_to_tokens(ids)


print("busta paga ->", mostra_pezzi("busta paga"))
# Misurato: ['<s>', '▁bu', 'sta', '▁paga', '</s>']
print("con input_ids ->", tokenizer("busta paga", return_tensors="np")["input_ids"][0].tolist())
# Misurato: [0, 373, 590, 27823, 2]  (id nel vocabolario di questo tokenizer)

# Gli id sono gli indici nel vocabolario del modello. Tu non li impari:
# li riguardi solo per capire se la frase è stata spezzata come ti aspetti.

# MINI 2.1
# TODO: mostra_pezzi("cedolino di marzo"). Quanti token, speciali inclusi?
# RISPOSTA:

print("\nMini-esercizio 2.1\n")

print(len(mostra_pezzi("cedolino di marzo")))

# 7


# =============================================================================
# SEZIONE 3 — Sottoparole: niente più parola sconosciuta
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — sottoparola (cap. 04 Mini 3.3)
# Una sottoparola è un tipo di token, non il contrario.
#
# Nel Bag of Words del cap. 01, una parola mai vista nel training era un buco.
# Qui la parola inventata si spezza in pezzi conosciuti: il vocabolario non
# ha più quel tipo di buco (OOV).

print("parola inventata ->", mostra_pezzi("CertificazioneUnicaInventata"))
# Misurato: ['<s>', '▁Certifica', 'zione', 'U', 'nica', 'In', 'venta', 'ta', '</s>']

# <s> e </s> sono i token speciali: segnalibri di inizio e fine. Non sono
# parole del documento. Sulla carta sarebbero il timbro "PRATICA" e il timbro
# "FINE" su ogni foglio: il contenuto è in mezzo.

# -----------------------------------------------------------------------------
# 3.1 · COME FA il tokenizer a scegliere i pezzi (meccanismo BPE)
# -----------------------------------------------------------------------------
# ANALOGIA: è come imparare a scrivere in corsivo. All'inizio stacchi ogni
# lettera. Poi noti che "s", "t", "a" compaiono sempre insieme e le unisci
# in un solo gesto: "sta". Il tokenizer ha fatto lo stesso, ma su milioni di
# pagine: ha contato le coppie di pezzi più frequenti e le ha fuse.
#
# MECCANISMO (BPE = Byte Pair Encoding, "fusione delle coppie più frequenti"):
#   1) si parte dai caratteri singoli: c, e, d, o, l, i, n...
#   2) si cerca la coppia che compare più spesso nel corpus: es. "in" + "o"
#   3) quella coppia diventa un pezzo unico nel vocabolario: "lino"
#   4) si ripete finché il vocabolario raggiunge la dimensione voluta
# Risultato: le parole comuni restano intere (costano 1 pezzo), quelle rare
# si scompongono in pezzi noti (costano di più ma non spariscono mai).
#
# ESEMPIO MISURATO (questo tokenizer, cache locale):
#   "certificazione unica" -> ['<s>', '▁certifica', 'zione', '▁unica', '</s>']
# "certificazione" non era nel vocabolario intera: il tokenizer l'ha trovata
# come "▁certifica" + "zione", due pezzi che conosceva.
#
# 🔴 ERRORE TIPICO: pensare che il tokenizer "capisca" le parole. Non capisce:
# applica fusioni statistiche. Per questo "CU" e "Certificazione Unica"
# diventano pezzi diversi anche se per te sono la stessa cosa — il match
# semantico lo fa il modello DOPO (cap. 02b), non il tokenizer.

# MINI 3.1
# TODO: nella lista stampata sopra, quali pezzi NON sono parole intere? (due esempi)
# RISPOSTA:
# zione, _certifica

# MINI 3.2
# TODO: una riga — perché "cedolino" si spezza in 3 pezzi e "il" resta intero?
# RISPOSTA:
# Perchè cedolino per il modello è composto da tre token statisticamente rilevanti, mentre il è già un token statisticamente rilevante così come si presenta.

# -----------------------------------------------------------------------------
# 3.2 · Perché l'italiano si frammenta di più (e perché ti deve interessare)
# -----------------------------------------------------------------------------
# Il vocabolario di questo tokenizer è multilingue: ~250.000 pezzi divisi tra
# ~50 lingue. L'inglese domina i corpus di training, quindi le parole inglesi
# comuni hanno conquistato pezzi interi; quelle italiane si fermano più spesso
# a mezza parola.
#
# NUMERI MISURATI (stessa frase, due lingue, questo tokenizer):
#   IT: "il cedolino di ottobre è arrivato in ritardo"
#       8 parole -> 13 token  (circa 1.6 token per parola, speciali inclusi)
#   EN: "the october paycheck arrived late"
#       5 parole -> 9 token   (circa 1.8, ma la frase è più corta)
# Il punto non è il singolo numero: è che a parità di contenuto l'italiano
# consuma PIÙ pezzi del limite di 128. Un titolo lungo in italiano si avvicina
# al taglio (truncation) prima di quanto ti aspetti guardando i benchmark
# inglesi della model card.
#
# QUANDO TI CAMBIA LA VITA:
#   • titoli documenti (Torre): raramente oltre 128 pezzi → problema lontano
#   • testi interi di pratiche: il limite diventa reale → serve una strategia
#     (spezzare il testo in blocchi, vedrai il chunking nel Modulo 6)
#
# 🔴 ERRORE TIPICO: fidarsi del limite "128 token" leggendo esempi inglesi.
# Conta i pezzi SUI TUOI testi italiani, non su quelli della documentazione.

# MINI 3.3
# TODO: Vero o Falso — "il limite di 128 pezzi conta le parole della frase".
# RISPOSTA:

# Falso: conta i token che compongono la frase.


# =============================================================================
# SEZIONE 4 — attention_mask: vero vs imbottitura
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — tabella dei pezzi (cap. 04)
# La tabella di attention è token × token. Prima che il modello calcoli,
# ogni riga della frase deve avere la stessa lunghezza: si allunga con zeri.
#
# La maschera dice: 1 = token vero, 0 = imbottitura (padding).
# L'attention non deve pesare gli zeri come se fossero parole.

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

# Analogia: due buste della stessa dimensione. La seconda ha solo 3 fogli
# dentro, il resto è carta bianca per riempire. La maschera è l'etichetta
# "leggi solo fino a qui".

# MINI 4.1
# TODO: perché serve la maschera se il padding è solo zeri? Una riga.
# RISPOSTA:
# Per indicare quali token sono veri e quali per l'appunto sono inseriti solo per fare padding.


# 4.1 · ORA LA SCRIVI TU — conta_token_veri  [REGOLA 45]
# Input: maschera (n_frasi, lunghezza). Output: un intero per frase.

print("\nMini-esercizio 4.1\n")

def conta_token_veri(attention_mask: NDArray[np.int64]) -> NDArray[np.int64]:
    return attention_mask.sum(axis=1)


print("\nMini 4.2")
try:
    ottenuti = conta_token_veri(maschera_demo)
    assert list(ottenuti) == [5, 3]
    print("conta_token_veri ok", ottenuti)
except NotImplementedError:
    print("conta_token_veri ancora da scrivere (Regola 45).")


# -----------------------------------------------------------------------------
# 🔁 RINFORZO MIRATO — lacuna #70 (stringa dichiarata vs stringa eseguita)
# -----------------------------------------------------------------------------
# Il docstring del cap. 03 dice: CF diversi → "diversi".
# Il ramo con titoli uguali scriveva "da_rivedere". L'assert `!= "coerenti"`
# passava lo stesso.
# Una model card mentita è lo stesso errore: ciò che dichiari deve essere
# ciò che il codice esegue.
#
# MINI 4.3
# TODO: scrivi l'assert giusto sul caso C (titoli identici, CF diverso).
# RISPOSTA (una riga di assert):

# assert esito == "diversi"


# =============================================================================
# SEZIONE 5 — Padding, batch e limite di lunghezza
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — batch (cap. 02b)
# Embedde molte frasi insieme, non una alla volta: la GPU lavora in parallelo.
#
# Per mettere frasi diverse nello stesso blocco, le corte si allungano:
# padding. Il prezzo è che nessuna frase può superare il limite del modello
# (MiniLM: 128 pezzi). Oltre, si taglia: truncation. Tagliare senza dirlo
# significa perdere la fine del testo.

demo_batch = tokenizer(
    ["busta", "busta paga ottobre"],
    padding=True,
    return_tensors="np",
)
print("shape input_ids in batch:", demo_batch["input_ids"].shape)
# Misurato: (2, 6) — due frasi; la più lunga decide le 6 colonne
print("maschera in batch:\n", demo_batch["attention_mask"])
# Misurato: [[1 1 1 1 0 0]
#            [1 1 1 1 1 1]]   — la prima ha 4 token veri, poi imbottitura

# MINI 5.1
# TODO: Vero o Falso — "se una frase è più lunga di 128 pezzi, MiniLM la
#       legge comunque tutta".
# RISPOSTA:
# Falso. la frase viene troncata a 126 token (considerando anche i token di inizio e fine).


# =============================================================================
# SEZIONE 6 — Scegliere un modello: la checklist della Torre
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — encoder vs decoder (cap. 04)
# MiniLM è un encoder: legge tutta la frase e produce un punto.
# GPT è un decoder: scrive la prossima parola.
#
# Per la ricerca documenti della Torre, oggi: encoder piccolo multilingue.
# Non il modello più scaricato, non il più grande che entra a fatica.

CHECKLIST = [
    "lingua: i titoli sono anche in italiano?",
    "famiglia: encoder per cercare, decoder per scrivere",
    "dimensione: entra in macchina e in cache?",
    "licenza: uso lavoro ok?",
    "lunghezza: 128 pezzi bastano per un titolo? di solito sì",
]
for voce in CHECKLIST:
    print("-", voce)

# MINI 6.1
# TODO: Vero o Falso — "più download = modello giusto per i miei cedolini".
# RISPOSTA:
# Falso

# =============================================================================
# SEZIONE 7 — pipeline(): la scorciatoia (solo a parole)
# =============================================================================
#
# transformers ha anche una scorciatoia: pipeline("sentiment-analysis")
# fa tokenizer + modello + post-processing in una chiamata. Tre righe e hai
# un risultato, senza vedere input_ids né maschera.
#
# QUANDO SÌ:
#   • prototipo usa-e-getta per capire se un'idea sta in piedi
#   • demo veloce da mostrare a qualcuno
#   • task standard (sentiment, traduzione) dove il default basta
#
# QUANDO NO:
#   • quando devi spiegare COSA è successo (debug, colloquio, Torre)
#   • quando il testo è sporco o in italiano e vuoi controllare i pezzi
#   • quando serve privacy: pipeline() scarica il modello di default da HF
#     online — e per la Torre i documenti non escono dalla macchina
#
# 🔴 ERRORE TIPICO (anti-pattern): pipeline() in produzione "perché è tre
# righe". È come spedire un pacco senza sapere chi è il corriere: finché
# funziona tutto bene, al primo problema non sai dove guardare. Qui NON la
# lanciamo per due motivi: scaricherebbe un modello nuovo (rete bloccata,
# vedi nota in testata) e nasconderebbe i pezzi che stai imparando.
#
# Da colloquio: "pipeline() va bene per un prototipo; in produzione apro la
# scatola: tokenizer, modello, maschera." — questa frase da sola ti distingue
# da chi ha solo copiato un tutorial.

# MINI 7.1
# TODO: una riga — perché in questo capitolo non lanciamo pipeline().
# RISPOSTA:
# Perchè stiamo imparando a vedere dentro la scatola, in modo da valutare se la pipeline funziona correttamente. 

# MINI 7.2
# TODO: scenario — un collega deve provare in 10 minuti se il sentiment dei
#       ticket clienti è leggibile. pipeline() sì o no? Perché?
# RISPOSTA:
# Si per vedere se l'idea sta in piedi, e di fatto si riesce ad estrapolare informazioni utili dal data-set. 


# =============================================================================
# QUIZ DI VERIFICA
# =============================================================================
# V1 · <s> e </s> sono parole del documento?
# RISPOSTA:
# No sono token che utilizza il modello in apertura e chiusura della query per indentificare inizio e fine
#
# V2 · attention_mask vale 0 su un token di padding. Vero o Falso?
# RISPOSTA:
# Vero
#
# V3 · Trova l'errore: assert esito != "coerenti"   # il docstring dice "diversi"
# RISPOSTA:
# assert esito == "diversi"
#
# V4 · Definizione in una riga: model card.
# RISPOSTA:
# E' la scheda tecnica del modello, una sorta di carta d'identità del modello con tutte le info per il suo utilizzo e casi d'uso appropriati.
#
# V5 · Completa: testo → token → ________ → embedding.
# RISPOSTA:
# testo → token → input_ids → embedding
#
# V6 · Prevedi: tokenizer(["a", "a b"], padding=True). shape input_ids?
# RISPOSTA:
# (2, 4)
#
# V7 · Vero o Falso: il tokenizer garantisce che ogni parola resti intera.
# RISPOSTA:
# Falso. il tokenizer spezza le parole nei token che il suo addestramento ha stabilito in modo statistico.
#
# V8 · 💬 FEYNMAN — spiega a un collega web cosa sono padding e maschera,
#      con l'analogia della busta. Max 4 righe.
# RISPOSTA:
# immaginiamo una frase di 10 token, una di 4 e una di 6. per poter poter fare operazioni vettorizzate (tipiche della gpu, numpy e pandas), le frasi devono essere sistemate in uno spazio rettangolare. dunque la frase più grande da l'imgombro massimo, e le alte due vengono riempite di segnaposto (vuoti) per arrivare a imgombro 10. insieme vieno prodotta una maschera (una sorta di indice, per ogni frase, dove gli 1 sono i token veri e gli 0 sono i token di padding). in questo modo anche frasi con diverso numero di token possono essere sottoposte a operazioni vettorizzate, ma i token che da indice risultano 0 non influenzano il calcolo.


# =============================================================================
# ESERCIZI
# =============================================================================

# E1 · 🔧 [REFACTORING]
#   conteggi = []
#   for riga in maschera_demo:
#       conteggi.append(int(riga.sum()))
# Riscrivilo in una riga con .sum(axis=1).
# La tua riga:

print("\nEsercizio 1\n")

conteggi = maschera_demo.sum(axis=1)

# E2 · 🔍 [DEBUG]
# tokenizer("busta paga") restituisce anche <s> e </s>.
# Un collega fa len(testo.split()) e si aspetta lo stesso numero dei token.
# Perché i due numeri non coincidono?
# RISPOSTA:
# Il tokeniezer oltre ad aggiungere i token di apertura e chiusura, spezza le parole in token decisi su base statistica nel suo addestramento. Fare len(testo.split()) da come risultato 2 perchè split divide dove vede gli spazi (["busta", "paga"]), mentre il tokenizer spezza le parole e aggiunge anche i token di apertura e chiusura.

# E3 · 🧠 [RETRIEVAL] — cap. 04
# 🔁 RIPASSO PROPOSITIVO — softmax per riga
# Si toglie il max della riga, si fa exp, si divide per la somma della riga.
# TODO: riscrivi in 3 righe il corpo di softmax_righe, senza aprire il cap. 04.

def prova_softmax(x: NDArray[np.float64]):
    spostati = x - x.max(axis=1, keepdims=True)
    return np.exp(spostati) / np.exp(spostati).sum(axis=1, keepdims=True)
    
# E4 · 🔀 [INTERLEAVING]
# 🔁 RIPASSO PROPOSITIVO — encoder
# MiniLM legge tutta la frase e produce un punto. È un encoder.
# TODO: il tokenizer di questo file prepara l'ingresso di quell'encoder
#       o di un decoder che scrive la prossima parola? Una riga.
# RISPOSTA:
# Prepara l'ingresso di quell'encoder. il tokenizer è personale del modello che utilizziamo.

# E5 · 🎯 [COLLOQUIO]
# "Come scegli un modello su Hugging Face?"
# Prima riga obbligatoria: PUNTI CHE VEDO: 3
# I 3 punti: (1) lingua, (2) dimensione che entra in macchina, (3) licenza.
# APPUNTI:

# PUNTI CHE VEDO: 3
# 1) lingua: se dobbiamo processare testo in italiano, prenderemo un modello specializzato in quella sola lingua o un multiligua che preveda anche IT  .
# 2) dimensione che entra in macchina: ovviamente il modello deve essere caricabile sulla macchina (va quindi scelto anche in base alle specifiche tecniche del computer che utilizziamo).
# 3) licenza: dobbiamo vedere che l'utilizzo che noi prevediamo di farne sia compatibile con i casi di uso previsti dalla licenza del modello.

# E6 · ⌨️ [PIPELINE A MEMORIA]
# Su "cedolino di marzo" stampa la lista dei pezzi con mostra_pezzi.
# Poi, a parole: quali pezzi NON sono parole intere?
# RISPOSTA:

print("\nEsercizio 6\n")

print(mostra_pezzi("cedolino di marzo"))

# '▁ce', 'do' e 'lino' non sono parole intere.

# E7 · 🔤 [GLOSSARIO IN CODICE]
# Scrivi scheda_hf(testo) -> dict con chiavi esatte:
#   "pezzi", "n_token", "ha_speciali"
# pezzi = mostra_pezzi(testo); n_token = len(pezzi)
# ha_speciali = True se "<s>" è nella lista

def scheda_hf(testo) -> dict:
    pezzi = mostra_pezzi(testo)
    return {
        "pezzi": pezzi,
        "n_token": len(pezzi),
        "ha_speciali": "<s>" in pezzi
    }

# E8 · 🌐 [CROSS-CAPITOLO]
# Tre pezzi: tokenizer (qui), attention (cap. 04), match esatto (cap. 03).
# Due titoli "CU 2025" e "Certificazione Unica 2025", e nel testo un CF.
# TODO: quale pezzo decide se sono la stessa persona? Una riga.
# RISPOSTA:
# il match esatto: prima vanno selezionati solo quegli elementi del batch in cui compare esattamente il codice fiscale della persona che stiamo selezionando.

# E9 · 📚 [NLP-TRANS cap. 2 riformulato qui]
# 🔁 RIPASSO PROPOSITIVO — perché i modelli si scaricano da un Hub
# Come npm: qualcuno ha già pagato il costo di allenare. Tu scegli e adatti.
# TODO: disegna a parole la tua "model card ideale" per un modello che legge
#       cedolini italiani: 4 voci obbligatorie che non può mancare.
# RISPOSTA:

# E10 · 🌊 [REAL-WORLD]
# Un collega incolla in HF online una frase di una pratica vera "solo per
# provare". Cosa gli dici? Due righe, con la regola del corso.
# RISPOSTA:


# =============================================================================
# MOCK INTERVIEW — si fa in chat, non in questo file
# =============================================================================
# D1 · coding: conta_token_veri + assert sulla somma della maschera
# D2 · teoria: tokenizer, sottoparole, maschera in 60 secondi
# D3 · system design: quando basta pipeline() e quando vuoi il controllo


# =============================================================================
# 🏗️ PROGETTO — scheda di scelta (niente download)
# =============================================================================
# def scelta_modello_torre() -> dict:
#   "compito_ricerca": "encoder"
#   "lingua": "multilingue"
#   "perche": str
#
# assert scelta_modello_torre()["compito_ricerca"] == "encoder"
# assert scelta_modello_torre()["lingua"] == "multilingue"


def scelta_modello_torre() -> dict:
    """Quale famiglia e quale lingua per la ricerca documenti della torre."""
    raise NotImplementedError("Compila il dict. Gli assert sono nel commento sopra.")


# =============================================================================
# SOLUZIONI
# =============================================================================
# Q1 no, somma 1. Q2 pesi. Q3 encoder. Q4 dimensione (shape[1]). Q5 Falso.
# Q6 "diversi"
# Mini 2.1: conta la lista stampata.
# Mini 3.2: "cedolino" è raro nel corpus, "il" è frequentissimo → pezzo intero.
# Mini 3.3: Falso — conta i token (pezzi), non le parole.
# Mini 4.3: assert esito == "diversi"
# Mini 7.2: sì — prototipo usa-e-getta, task standard, 10 minuti.
# V1 no. V2 Vero. V3 troppo largo: passa anche "da_rivedere".
# V5 input_ids (numeri). V6 (2, lunghezza comune dopo padding).
# V7 Falso: spezza in sottoparole.
# E1: conteggi = maschera_demo.sum(axis=1)
# E2: tokenizer spezza e aggiunge <s>, </s>; split() conta parole.
# E4: prepara l'ingresso dell'encoder MiniLM.
# E8: il match esatto sul codice fiscale.
# scelta_modello_torre: encoder + multilingue.
