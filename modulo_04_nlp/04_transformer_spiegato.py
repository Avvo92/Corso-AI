"""
============================================================================
MODULO 4 — CAPITOLO 04
Il Transformer spiegato: perché la parola cambia a seconda di chi le sta intorno
============================================================================

DA DOVE VIENI
-------------
Cap. 03: sai misurare la vicinanza fra due frasi (coseno), prendere i primi k
vicini (top-k), dire "non lo so" sotto soglia, e confrontare un codice fiscale
con l'uguaglianza, mai col coseno.
Cap. 02b: MiniLM assegna a una frase UN punto da 384 numeri. Quel punto è la
media dei pezzi. La parola "banca" dentro la frase conta come gli altri pezzi,
ma il vettore della frase è uno solo.

COSA IMPARI QUI
---------------
Perché quel punto, da solo, non basta quando la STESSA parola cambia senso.
Il Transformer (il "trasformatore": l'architettura che sta sotto GPT e sotto
BERT) risolve il problema facendo parlare i pezzi fra loro prima di produrre
il vettore. Non scriviamo un modello. Capiamo il meccanismo su 3 token e 4
numeri, con i conti verificati.

ANALOGIA GUIDA
--------------
In un contratto c'è scritto "il medesimo". Da sola la parola non dice niente.
Devi tornare indietro e vedere a chi si riferisce. L'attention (l'attenzione:
il peso che un pezzo dà agli altri) è quel ritorno indietro, fatto da ogni
parola verso tutte le altre, in parallelo.

PONTE WEB
---------
È come un tooltip che, sulla parola "questo", non mostra sempre lo stesso
testo: guarda il paragrafo e decide il link. In PHP/JS faresti un ciclo che
per ogni parola cerca il referente. Qui la stessa ricerca è una moltiplicazione
di matrici.

MAPPA
-----
  Quiz d'ingresso (sul cap. 03) ........ Q1–Q8
  1. Embedding statico vs contestuale
  2. Attention: query, chiave, valore
  3. I conti su "banca del fiume" / "banca del conto"
  4. Più teste = più letture in parallelo
  5. Chi tiene l'ordine delle parole
  6. Tre famiglie: encoder, decoder, entrambi
  7. Preaddestrato: perché non alleni da zero
  Quiz di verifica ...................... V1–V8
  Esercizi ............................... E1–E9
  Mock interview (da fare in chat)
  Progetto: quale famiglia per la torre
  Soluzioni

PIPELINE DA TENERE A MEMORIA (Regola 44a)
-----------------------------------------
  P1  ogni token ha un vettore statico X
  P2  punteggi = (X @ X.T) / sqrt(d)     # query·chiave, scalati
  P3  pesi = softmax per riga            # sommano a 1
  P4  contesto = pesi @ X                # miscela dei valori

TERMINI NUOVI (li ritrovi negli esercizi)
-----------------------------------------
  attention · query · chiave · valore · softmax · embedding contestuale ·
  testa (head) · codifica di posizione · encoder · decoder · preaddestrato

REGOLA 45
---------
Dopo l'esempio guidato scrivi tu `softmax_righe`. Il resto del capitolo la
chiama. La versione di riferimento è solo nelle soluzioni.

PREREQUISITI
------------
Cap. 03 chiuso. Prima di questo file: bridge
`quiz_ripasso_tra_capitoli/M04_R03_after_C03_before_C04_similarita_to_transformer.md`.
Hardware: CPU. Solo NumPy. Nessun download.

DEFINITION OF DONE
------------------
[ ] Bridge R03 fatto
[ ] Quiz d'ingresso compilato
[ ] `softmax_righe` scritta da te e Mini 2.1 verde
[ ] Quiz di verifica
[ ] E1–E9
[ ] Mock interview fatto in chat (3 domande, senza leggere le soluzioni)
[ ] `scelta_famiglia_torre` compilata
[ ] Voto difficoltà 1–10

📚 Fonte riformulata qui dentro: [ALAMMAR] cap. 1 e The Illustrated Transformer
(l'idea delle tre matrici e della softmax per riga). [NLP-TRANS] cap. 3 solo
come nome della famiglia. Niente da andare a leggere al posto di questa spiegazione.
"""

# =============================================================================
# QUIZ D'INGRESSO (sul cap. 03 — a freddo, prima di leggere sotto)
# =============================================================================
# Q1 · Prevedi la shape:
#      q = embedda("cedolino", modello)
#      print(q.shape)
# RISPOSTA:
# (1, 384)
#
# Q2 · Definizione: token e sottoparola. Una sottoparola è sempre una parola intera?
# RISPOSTA:
# No. più spesso e un frammento di una parola intera: es. ventresca -> ventre (sottoparola)
#
# Q3 · Trova l'errore:
#      i = 0
#      print(note[note["id"] == i]["testo"])   # id nel CSV parte da 1
# RISPOSTA:
# Nel nostro csv gli indici partono da 1. Non esiste quindi la nota il cui "id" == 0.
#
# Q4 · Vero o Falso: due codici fiscali si confrontano col coseno, se è sopra 0.95
#      sono la stessa persona.
# RISPOSTA:
# Falso: vanno confrontati per match esatto (si normalizzano entrambi e si fa uno strip per eliminare spazi iniziali e finali, ma il confronto deve essere letterale).
#
# Q5 · Completa (vicini è una lista di tuple (indice, punteggio)):
#      sopra = [(i, p) for i, p in vicini if ______________]
# RISPOSTA:
# [(i, p) for i, p in vicini if p > soglia]
#
# Q6 · Nel progetto match_utils, stesso codice fiscale e titoli sotto soglia:
#      l'esito è "coerenti" o "da_rivedere"?
# RISPOSTA:
# "da_rivedere"
#
# Q7 · Codice fiscale diverso e titoli identici (coseno 1). Può uscire "coerenti"?
#      Quale stringa di esito hai dichiarato nel docstring?
# RISPOSTA:
# Falso. Se i codici fiscali sono diversi l'esito risulta "da_rivedere"
#
# Q8 · In E8 (classifica poi cerca): chi decide IN QUALE sottoinsieme cerchi,
#      il classificatore o il coseno?
# RISPOSTA:
# Il classificatore screma il sottoinsieme, il coseno poi da la classifica dei risultati più pertinenti.


# =============================================================================
# SETUP
# =============================================================================

import numpy as np
from numpy.typing import NDArray


def _stampa(nome: str, arr: np.ndarray) -> None:
    """Stampa un array piccolo con 4 decimali. Solo per gli esempi guidati."""
    print(nome, np.round(arr, 4))


# =============================================================================
# SEZIONE 1 — La stessa parola, due sensi
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — embedding statico (cap. 02a / 02b)
# -----------------------------------------------------------
# Un embedding statico è un indirizzo fisso: la parola "banca" ha SEMPRE lo
# stesso vettore, che tu parli di un fiume o di un conto. Nel 02b la frase
# intera diventa un punto (la media dei pezzi). Due frasi diverse possono
# finire vicine, ma il pezzo "banca" dentro la frase non cambia faccia:
# è sempre lo stesso mattone, mescolato con gli altri.
#
# Il limite si vede con un giocattolo a 4 numeri (non è MiniLM: è un disegno
# per vedere il meccanismo). "banca" è il vettore [1, 0, 0, 0] in ENTRAMBE
# le frasi.

banca = np.array([1.0, 0.0, 0.0, 0.0])
del_ = np.array([0.0, 1.0, 0.0, 0.0])
fiume = np.array([0.0, 0.0, 1.0, 0.2])
conto = np.array([0.2, 0.0, 0.0, 1.0])

X_fiume = np.vstack([banca, del_, fiume])   # "banca del fiume"
X_conto = np.vstack([banca, del_, conto])   # "banca del conto"

# La riga 0 è identica. Il coseno fra le due "banca" statiche è 1.
cos_statico = float(banca @ banca / (np.linalg.norm(banca) ** 2))
print("coseno fra le due 'banca' STATICHE:", round(cos_statico, 4))   # 1.0

# Un modello che si ferma qui non può dire che una banca è un argine e
# l'altra è un istituto. Gli serve un secondo passo: ogni riga si riscrive
# GUARDANDO le altre righe della stessa frase. Quella riscrittura è
# l'embedding contestuale (il vettore della parola DOPO aver letto il resto).

# MINI 1.1
# TODO: stampa X_fiume[0] e X_conto[0]. Sono uguali? (sì/no in una riga)
# RISPOSTA:
# Si, sono uguali

print("\nMini-eserczio 1.1\n")

print("\n", X_fiume[0])
print(X_conto[0])

# 1.2 · COSA VUOL DIRE "GUARDARE" IN NUMERI (il vocabolario giusto)
# ------------------------------------------------------------------
# Ogni riga della matrice è un vettore: una lista di numeri che descrive UN
# pezzo (un token). In questo giocattolo abbiamo scelto noi i 4 numeri a mano.
# In MiniLM sono 384 numeri imparati dal modello, ma il gesto è identico.
#
# "La parola guarda le altre" significa, in codice: da una riga si calcolano
# TANTI PRODOTTI SCALARI (dot product) — uno per ogni altra riga della stessa
# frase. Il dot è lo stesso righello del cap. 03. Solo che qui non misuriamo
# "quanto due documenti si somigliano": misuriamo "quanto due PEZZI della
# stessa frase si rispondono".
#
#   riga_i · riga_j  alto  →  i e j si influenzano  →  la riga i cambia dopo j
#
# 🌉 PONTE WEB: pensa alla riga `X` come a una tabella di 3 record. Per ogni
# record vuoi un campo "quanto ti importa degli altri due". Il risultato è una
# TABELLA 3×3: la tabella di adiacenza di un grafo, se ti è più familiare.
# In PHP scriveresti due `foreach` annidati e un array `$pesi[$i][$j]`. NumPy
# lo fa in un'istruzione: `X @ X.T`.
#
# 🔴 ERRORE TIPICO #1: confondere la TABELLA 3×3 con la matrice 3×4.
#   X è (3 token × 4 dimensioni). La TABELLA DEI PUNTEGGI è (3×3): ha una riga
#   per OGNI token che guarda, e una colonna per OGNI token guardato. Le
#   dimensioni dell'embedding (4 o 384) spariscono nel prodotto scalare.

# MINI 1.2
# TODO: in una riga — perché la tabella dei punteggi è 3×3 e non 3×384?
# RISPOSTA:
# Perchè per ogni token (in questo esempio tre token in totale) nella tabella inseriamo quanto questo token è influenzato dagli altri token. quindi ogni riga della nostra tabella (tre righe, una per ogni token) conterrà  tre punteggi "relazione" , uno con se stesso e uno per ogni altro token della frase. 


# =============================================================================
# SEZIONE 2 — Attention: tre ruoli, una riga di pesi
# =============================================================================
#
# Per ogni pezzo il modello prepara tre viste dello stesso vettore:
#   • query  — "che cosa sto cercando?"
#   • chiave — "che etichetta offro agli altri?"
#   • valore — "che contenuto consegno se mi scelgono?"
#
# Nel giocattolo le tre viste coincidono con X (matrici identità): così vedi
# il meccanismo senza pesi imparati. Nel modello vero query, chiave e valore
# sono tre moltiplicazioni diverse, X @ Wq, X @ Wk, X @ Wv. Il gesto è lo stesso.
#
# I punteggi fra i pezzi sono i prodotti scalari, divisi per la radice della
# dimensione (qui d=4, radice=2). La divisione evita che i punteggi esplodano
# quando i vettori sono lunghi: è una manopola di scala, non un nuovo concetto.
#
# Poi la softmax trasforma la riga di punteggi in pesi che sommano a 1.
# È la stessa idea di una probabilità: non "quanto" in assoluto, ma "che
# fetta di attenzione do a ciascun pezzo".
#
#   pesi che sommano a 1  →  il nuovo vettore è una MEDIA PESATA dei valori.
#
# 🌉 JS / PHP: la softmax di una riga è
#   exp(x) / sum(exp(x))
# In JS: xs.map(e => Math.exp(e)) poi dividi per la somma.
# In PHP: array_map con exp, array_sum, poi un altro array_map che divide.
# Prima si toglie il massimo della riga, altrimenti exp di un numero grande
# va a infinito. Stessa cautela del clip che hai visto sulla loss: non è
# teoria, è per non produrre NaN.

# 2.0 · TRE RUOLI, CON L'ANALOGIA DELLA TORRE
# -------------------------------------------
# Immagina un faldone di pratiche (i token sono i documenti).
#   • QUERY è la domanda del documento che stai leggendo: "fra gli altri,
#     chi mi spiega chi sono io?" — per "medesimo" è "chi è il referente?".
#   • CHIAVE (key) è l'etichetta che ogni documento appende fuori: "io sono
#     un nome di persona", "io sono una data". La domanda si confronta con
#     TUTTE le etichette.
#   • VALORE (value) è il contenuto che quel documento consegna DAVVERO se la
#     domanda lo sceglie: non l'etichetta, il testo dentro.
#
# Punteggio = quanto la domanda di un pezzo batte sull'etichetta di un altro.
# Peso (dopo softmax) = la fetta di attenzione. Il nuovo vettore del pezzo è
# la somma dei VALORI, pesata da quelle fette.
#
# Nel giocattolo usiamo X per tutti e tre i ruoli, quindi "etichetta" e
# "contenuto" sono lo stesso vettore. Nel modello vero sono tre matrici di
# pesi diverse — imparate, non scelte a mano — e la domanda, l'etichetta e il
# contenuto della stessa parola possono essere vettori diversi. Il gesto non
# cambia: confronto → fette → miscela.
#
# 🔴 ERRORE TIPICO #2: pensare che "query" e "valore" siano la stessa cosa.
#   La QUERY è la domanda (cosa sto cercando). Il VALORE è il contenuto che
#   viene consegnato se vinco l'attenzione. In questo giocattolo sono uguali
#   per semplicità (Q=K=V=X), ma nel modello vero sono proiezioni diverse.
#   Se li confondi, non capisci perché "medesimo" può CERCARE un referente
#   (query) pur ESSENDO solo la parola "medesimo" (valore).
#
# 🟢 CHECKLIST MENTALE prima di scrivere codice:
#   [ ] So che la riga i della TABELLA è "il token i che guarda gli altri".
#   [ ] So che i pesi di una riga sommano a 1.
#   [ ] So che il risultato è una media pesata, non un singolo token scelto.
#   [ ] So che "contestuale" ≠ "embedding finale di frase" (è il vettore del
#       singolo token dopo il guardo).
#
# 2.1 · ESEMPIO GUIDATO (questa riga la vedi girare; la funzione la scrivi tu)
punteggi_demo = np.array([0.5, 0.0, 0.1])
spostati = punteggi_demo - punteggi_demo.max()          # stabilità
exp_demo = np.exp(spostati)
pesi_demo = exp_demo / exp_demo.sum()
print(spostati)
print("pesi demo:", np.round(pesi_demo, 4), "somma:", round(float(pesi_demo.sum()), 4))

# 2.2 · ORA LA SCRIVI TU — softmax_righe  [REGOLA 45]
# ---------------------------------------
# Input: matrice (n, n) di punteggi. Output: stessa forma, ogni RIGA somma a 1.
# Sottrai il massimo di ciascuna riga prima di exp.
#
#   def softmax_righe(punteggi: NDArray[np.float64]) -> NDArray[np.float64]:

def softmax_righe(punteggi: NDArray[np.float64]) -> NDArray[np.float64]:
    spostati = punteggi - punteggi.max(axis=1, keepdims=True)
    return np.exp(spostati) / np.exp(spostati).sum(axis=1, keepdims=True)
    


# MINI 2.1 — ⌨️ [PIPELINE A MEMORIA] (Regola 44)
# La pipeline del capitolo è: X → punteggi (X@X.T) → ÷scala → softmax righe → @X → contestuali.
# Scrivi la TUA funzione che fa il passo "÷scala → softmax righe → righe che sommano a 1".
# Deve funzionare per QUALUNQUE matrice (righe = pezzi).
#
# 💡 SCALA PROGRESSIVA (sblocca un livello alla volta, solo se ti serve):
#   • Livello 1 (zona): il trucco è su OGNI riga. Prima togli il massimo della
#     riga (così nessun numero diventa gigante), poi esponenziale, poi dividi
#     per la somma della riga.
#   • Livello 2 (perché): `exp(x - max)` dà gli stessi rapporti di `exp(x)`,
#     ma non esplode. `keepdims=True` serve per dividere riga per riga.
#   • Livello 3 (forma): `z = P - P.max(axis=1, keepdims=True)`; poi
#     `e = np.exp(z)`; infine `e / e.sum(axis=1, keepdims=True)`.
#
# Quando l'hai scritta, togli il try e lascia gli assert

una = softmax_righe(np.array([[0.5, 0.0, 0.1]]))
assert una.shape == (1, 3)
assert abs(float(una.sum()) - 1.0) < 1e-6
print("softmax_righe ok:", np.round(una, 4))



# =============================================================================
# SEZIONE 3 — I conti sulle due frasi
# =============================================================================
#
# P2  punteggi = (X @ X.T) / sqrt(4)
# P3  pesi = softmax_righe(punteggi)     # qui sotto uso la versione inline,
#                                         # così l'esempio gira prima della tua funzione
# P4  contesto = pesi @ X

def _softmax_inline(punteggi: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solo per l'esempio guidato. Non usarla negli esercizi: usa la tua."""
    z = punteggi - punteggi.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


scala = float(np.sqrt(X_fiume.shape[1]))          # 2.0
pesi_fiume = _softmax_inline((X_fiume @ X_fiume.T) / scala)
pesi_conto = _softmax_inline((X_conto @ X_conto.T) / scala)
ctx_fiume = pesi_fiume @ X_fiume
ctx_conto = pesi_conto @ X_conto
print("\n")
print(pesi_fiume.shape)
print(X_fiume.shape)
print("\n")

_stampa("pesi 'banca' nella frase del fiume", pesi_fiume[0])
# Misurato: [0.4519 0.2741 0.2741]
_stampa("pesi 'banca' nella frase del conto", pesi_conto[0])
# Misurato: [0.4392 0.2664 0.2944]  ← un po' più di peso sull'ultimo pezzo ("conto")

cos_ctx = float(
    ctx_fiume[0] @ ctx_conto[0]
    / (np.linalg.norm(ctx_fiume[0]) * np.linalg.norm(ctx_conto[0]))
)
print("coseno fra le due 'banca' DOPO il contesto:", round(cos_ctx, 4))
# Misurato: 0.8251   (prima era 1.0)

# 3.1 · LEGGERE I NUMERI, NON SOLO DIRE "È PIÙ BASSO"
# ---------------------------------------------------
# Nella frase del fiume, "banca" si guarda così:
#   0.45 di sé stessa  +  0.27 di "del"  +  0.27 di "fiume"
# Nella frase del conto:
#   0.44 di sé stessa  +  0.27 di "del"  +  0.29 di "conto"
# La differenza sembra piccola perché il giocattolo è piccolo e le parole
# sono già molto diverse fra loro (quasi tutte ortogonali). Il punto non è
# QUANTO cambia, ma CHE cambia: il vettore in uscita contiene una fetta
# dell'altra parola. È quel pezzo in più che rende il punto finale diverso.
#
# La parola in ingresso era identica. Il vettore in uscita no.
# È questo il motivo per cui un embedding di frase del cap. 02, che mescola
# i pezzi DOPO che si sono già guardati, distingue "banca" fiume da "banca" conto.
# MiniLM lo fa dentro di sé. Tu finora vedevi solo il punto finale.
#
# 3.2 · L'ATTENTION CHE CAPISCI DAVVERO: "il medesimo"
# ----------------------------------------------------
# Nell'analogia del contratto, "medesimo" non si guarda da solo: guarda
# "cliente". Qui sotto il meccanismo è identico a prima, solo che i pesi
# li leggi con il significato giusto.

cliente  = np.array([1.0, 0.0, 0.0, 0.0])
firma    = np.array([0.0, 1.0, 0.0, 0.0])
medesimo = np.array([0.2, 0.0, 0.0, 1.0])
X_contratto = np.vstack([cliente, firma, medesimo])   # 3 token di un rigo

pesi_contratto = _softmax_inline((X_contratto @ X_contratto.T) / scala)
ctx_contratto = pesi_contratto @ X_contratto

_stampa("punteggi di 'medesimo' verso gli altri", ((X_contratto @ X_contratto.T) / scala)[2])
# Misurato: [0.1  0.   0.52]   ← verso cliente, verso firma, verso sé stesso
_stampa("pesi di 'medesimo'", pesi_contratto[2])
# Misurato: [0.292 0.264 0.444]

cos_m_c = float(ctx_contratto[2] @ cliente / (np.linalg.norm(ctx_contratto[2]) * np.linalg.norm(cliente)))
cos_m_f = float(ctx_contratto[2] @ firma   / (np.linalg.norm(ctx_contratto[2]) * np.linalg.norm(firma)))
print("cos 'medesimo' vs 'cliente' DOPO:", round(cos_m_c, 4))   # 0.5931
print("cos 'medesimo' vs 'firma'   DOPO:", round(cos_m_f, 4))   # 0.4114

# Anche se il peso più alto è su sé stesso (0.44), la fetta che viene da
# "cliente" (0.29) è maggiore di quella che viene da "firma" (0.26): dopo il
# passaggio, "medesimo" assomiglia più a "cliente" che a "firma".
# È il motivo per cui la parola, a valle, porta con sé il referente.
#
# 🔴 ERRORE TIPICO #3: leggere i pesi come "probabilità che la parola sia X".
#   Non lo sono. Sono solo un modo comodo per fare un bilancio (sommano a 1).
#   Il peso 0.44 su "medesimo" non vuol dire "44% di essere medesimo": vuol
#   dire che, nel bilancio della riscrittura, il 44% del nuovo vettore viene
#   dal vettore originale di "medesimo". È una misura di INFLUENZA, non di
#   identità.


# MINI 3.1
# TODO 1: stampa la somma di pesi_fiume[0]. Quanto fa?
# TODO 2: in una riga — perché il coseno contestuale è più basso di quello statico?
# RISPOSTE:

print("\nMini-esercizio 3.1\n")

print(pesi_fiume[0].sum()) # -> i pesi hanno somma 1 (per via del softmax).

# Il coseno statico di un token con se stesso di solito produce risultato 1. Un token contestualizzato in due circostanze diverse, ha un vettore di coordinate spostato in base al contesto. quindi il coseno di due token identici, ma modificati tramite l'attention in due contesti diversi, è più basso del coseno statico.


# -----------------------------------------------------------------------------
# 🔁 RINFORZO MIRATO — lacuna #71 (quiz verifica cap. 03, V5, esame 4/10)
# -----------------------------------------------------------------------------
# In V5 la lista `vicini` contiene COPPIE (indice, punteggio).
#   [v for v in vicini if v > soglia]
# qui `v` è la tupla intera, non il numero. Confrontare una tupla con un float
# non è il filtro che volevi.
#   [(i, p) for i, p in vicini if p >= soglia]
# spacchetta prima, poi confronta il numero.
#
# MINI 3.2
# TODO: da pesi_fiume[0] costruisci la lista di coppie (posizione, peso) e tieni
#       solo i pesi >= 0.30. Quante coppie restano?
# RISPOSTA:

print("\nMini-esercizio 3.2\n")

coppie = [(i, round(float(p), 4)) for i, p in enumerate(pesi_fiume[0]) if p >= 0.3]
n_coppie = len(coppie)

print(f"Numero di coppie: {n_coppie}\n")


# -----------------------------------------------------------------------------
# 🔁 RINFORZO MIRATO — lacuna #67 (token vs sottoparola, ingresso cap. 03 Q4 = 6/10)
# -----------------------------------------------------------------------------
# Un token è qualunque pezzo che il tokenizer emette: a volte una parola intera
# ("banca"), a volte un frammento ("cert" + "ificazione"). Quel frammento si
# chiama sottoparola. Non è "solo le parole rare": anche una parola comune può
# essere spezzata. Il Transformer non legge lettere e non legge sempre parole:
# legge la sequenza di token, e l'attention è fra quei token.
#
# MINI 3.3
# TODO: completa — "sottoparola è un tipo di __________, non il contrario."
# RISPOSTA:
# "sottoparola è un tipo di token, non il contrario."


# -----------------------------------------------------------------------------
# 🔁 RINFORZO MIRATO — lacuna #70 (match_utils: il ramo non esegue il criterio)
# -----------------------------------------------------------------------------
# Nel cap. 03 il docstring di verifica_coppia_documenti dice: codice fiscale
# diverso → esito "diversi", mai "coerenti". Il ramo con coseno alto e codici
# diversi assegnava ancora "da rivedere" (con lo spazio). L'assert
# `!= "coerenti"` restava verde lo stesso.
# L'attention non cambia questa regola. Due codici fiscali diversi restano
# persone diverse anche se i titoli, dopo il contesto, sono vicinissimi.
# La stringa di esito deve essere esattamente quella dichiarata.
#
# MINI 3.4
# TODO: scrivi l'assert che avresti voluto sul caso C (titoli identici, CF diverso):
#       esito == "diversi"   (non solo != "coerenti")
# RISPOSTA (una riga di assert):


# =============================================================================
# SEZIONE 4 — Più teste: più letture della stessa frase
# =============================================================================
#
# Una testa (head) è una attention completa: i suoi pesi, la sua miscela.
# Più teste in parallelo sono più lettori sullo stesso paragrafo.
# Uno segue il referente ("il medesimo" → il cliente). Un altro segue il
# numero ("1.850" → la colonna importo). Poi i risultati si concatenano.
#
# 4.1 · PERCHÉ NE SERVE PIÙ DI UNA (il limite di una sola riga di pesi)
# ---------------------------------------------------------------------
# Una riga di pesi somma sempre a 1: è UN bilancio solo. Se "medesimo" deve
# guardare SIA il cliente (per il referente) SIA la data (per la scadenza),
# con un bilancio solo le due cose si rubano peso a vicenda. Con due teste
# ognuna ha il suo bilancio: la prima spende quasi tutto su "cliente", la
# seconda su "data". Poi i due vettori risultato si affiancano.
#
# In numeri: una testa produce, per ogni token, UN vettore di contesto.
# Otto teste producono OTTO vettori di contesto per lo stesso token, che poi
# si concatenano e si mescolano con un'altra moltiplicazione. Il modello non
# decide "a mano" cosa guarda ogni testa: lo impara, perché con più punti di
# vista il compito di previsione riesce meglio.
#
# Non le implementiamo. Il punto da colloquio: non è "più neuroni a caso".
# È lo stesso gesto (query·chiave→softmax→valore) ripetuto con matrici diverse,
# così una frase ha più modi di legarsi.
#
# 4.2 · E POI GLI STRATI (quello che NON facciamo qui)
# ----------------------------------------------------
# Una volta capito un blocco (attention + un piccolo strato denso), il
# Transformer lo IMPILA: il vettore contestuale di un token entra nel blocco
# successivo, e al secondo giro il token guarda gli altri già riscri*tti*.
# BERT-base ne ha 12, MiniLM 6. Il meccanismo è lo stesso, la profondità è
# quello che rende le relazioni "di secondo grado" (chi guarda chi guarda).
#
# Quando NON serve più testa né più strato: se il compito è "questi due
# codici sono uguali?", nessuna testa batte uno `==` dopo strip e minuscole
# (cap. 03, regola del match esatto).

# MINI 4.1
# TODO: una frase — perché due teste possono guardare due cose diverse
#       nella stessa busta paga?
# RISPOSTA:
# perchè avendo due head, abbiamo splittato l'attention in due "punti di vista" differenti. quindi è possibile che queste si focalizzino su due aspetti differenti. 


# =============================================================================
# SEZIONE 5 — Chi si ricorda l'ordine
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — Bag of Words e ordine (cap. 01)
# --------------------------------------------------------
# Nel cap. 01 due frasi con le stesse parole in ordine diverso facevano la
# stessa scheda: il conteggio non ha posizioni. L'attention, da sola, guarda
# tutti i pezzi insieme e nemmeno lei sa se "banca" viene prima di "fiume".
# Per questo si SOMMA al vettore del token una codifica di posizione: un
# vettore che dipende solo da "sono il pezzo numero 3". Dopo la somma, il
# token 3 non è più intercambiabile col token 1.
#
# È un'addizione, non una moltiplicazione. Il contenuto resta, l'indirizzo
# di posto si somma sopra. Come il numero di riga in una tabella: non cambia
# il testo della cella, dice dove sta.

# MINI 5.1
# TODO: Vero o Falso — "senza codifica di posizione, scambiare due token
#       non cambia i punteggi di attention se le matrici Q/K/V non la contengono."
# RISPOSTA:
# Vero

# 5.1 · DIMOSTRAZIONE SUL CONTRATTO (numeri verificati)
# ------------------------------------------------------
# (A) SENZA posizione: mescoliamo le 3 righe del contratto. La griglia dei
#     punteggi cambia solo di posto, non di valori.

X_mescolato = np.vstack([X_contratto[2], X_contratto[1], X_contratto[0]])
S_originale = (X_contratto @ X_contratto.T) / scala
S_mescolato = (X_mescolato @ X_mescolato.T) / scala
_stampa("riga 'cliente' originale   ", S_originale[0])
_stampa("riga 'cliente' dopo shuffle", S_mescolato[2])
# Misurato: [0.5 0.  0.1]  →  [0.1 0.  0.5]
# Stessi tre numeri, stessa relazione: l'attention da sola non sa CHI viene prima.

# (B) CON posizione: sommiamo a ogni token un vettore che dice "io sono il
#     pezzo numero 1 / 2 / 3" (qui scelto a mano: nel modello è imparato o
#     fissato con seni e coseni).

POSIZIONE = np.array([
    [0.0, 0.0, 0.0, 0.0],   # pezzo 1: niente spostamento
    [0.1, 0.1, 0.1, 0.1],   # pezzo 2
    [0.3, 0.3, 0.3, 0.3],   # pezzo 3
])
Z_primo   = X_contratto + POSIZIONE                       # "medesimo" al posto 3
X_rev     = np.vstack([medesimo, firma, cliente])          # "medesimo" al posto 1
Z_rev     = X_rev + POSIZIONE

def _cos(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("cos 'medesimo' pos3 vs pos1, SENZA posizione:", round(_cos(X_contratto[2], X_rev[0]), 4))  # 1.0
print("cos 'medesimo' pos3 vs pos1, CON   posizione:", round(_cos(Z_primo[2], Z_rev[0]), 4))      # 0.9429

# La parola è la stessa, il posto no: dopo la somma non è più lo stesso
# vettore. È un'addizione, non una moltiplicazione. Il contenuto resta,
# l'indirizzo di posto si somma sopra. Come il numero di riga in una tabella:
# non cambia il testo della cella, dice dove sta.


# =============================================================================
# SEZIONE 6 — Tre famiglie, tre lavori
# =============================================================================
#
# La stessa attention si monta in tre modi. Li distingui per COSA CI FAI,
# non per il nome del paper.
#
#   ENCODER (BERT e, in piccolo, MiniLM)
#     Legge tutta la frase, a destra e a sinistra. Produce un vettore per
#     pezzo, o uno per la frase. Serve per misurare, classificare, cercare.
#     È quello che già usi quando chiami embedda.
#
#   DECODER (GPT)
#     Legge solo a sinistra e prevede il pezzo successivo. Serve per scrivere.
#     Non può "guardare la fine della frase" mentre genera l'inizio: la
#     maschera mette a zero (o a -infinito, prima della softmax) i pesi verso
#     il futuro.
#
#   ENCODER-DECODER (T5, i traduttori)
#     Uno legge il documento intero, l'altro scrive la risposta guardando
#     quella lettura. Serve per "leggi questo e produci quell'altro"
#     (riassunto, traduzione).
#
# Nella torre di controllo, OGGI, il ramo testuale cerca e confronta: encoder.
# Scrivere mail o riassunti è un lavoro da decoder, ed è il Modulo 5, non questo.

# 6.1 · DENTRO MINILM, DENTRO GPT (il collegamento con quello che già usi)
# ------------------------------------------------------------------------
# MiniLM è un encoder. Quando chiami `embedda`, il testo passa per token
# (a sottoparole, #67), i token si risolvono col contesto (Sez. 2–3), poi una
# media produce il punto della frase. Quel punto è già "banca fiume" ≠
# "banca conto", perché la riscrittura è successa DENTRO il modello.
#
# GPT è un decoder. L'attention è la stessa, ma i pesi verso il futuro sono
# vietati: mentre scrive la parola 3 non può guardare la parola 4. Per questo
# è bravo a PRODURRE una sequenza e non a MISURARE due testi già scritti.
# Il tuo `E @ q` del cap. 03 non esisterebbe senza un encoder.

# MINI 6.2
# TODO: per ciascun compito scrivi encoder / decoder / encoder-decoder:
#       a) vicini semantici di una busta paga
#       b) bozza di email al cliente
#       c) "leggi la CU e compila il campo reddito"
# RISPOSTA:
# a) encoder; b) decoder; c) encoder-decoder;

# 6.2 · QUANDO USARE COSA (decisione pratica, non solo nomi)
# ---------------------------------------------------------
#   • Devi MISURARE / CERCARE / CLASSIFICARE testi già scritti? → ENCODER.
#     (MiniLM, BERT). Produci un punto, poi coseno o classificatore.
#   • Devi SCRIVERE testo nuovo (email, riassunto, risposta)? → DECODER.
#     (GPT). Attenzione mascherata, una parola alla volta.
#   • Devi TRADURRE o RIASSEVERARE (input lungo → output lungo)? → ENC-DEC.
#     (T5). L'encoder legge tutto, il decoder scrive guardando quella lettura.
#
# 🟢 CHECKLIST per la Torre (oggi):
#   [ ] Cerco documenti simili? → encoder.
#   [ ] Confronto codici fiscali? → match esatto (non c'entra l'attention).
#   [ ] Genero bozze? → non ancora, sarà M5.
#
# 🔴 ERRORE TIPICO #4: usare un decoder per MISURARE similarità.
#   GPT può dirti "questi due testi sono simili", ma è lento, costoso, e non
#   ti dà un vettore stabile su cui fare `E @ q`. Per la similarità serve un
#   encoder che produca un punto.


# =============================================================================
# SEZIONE 7 — Preaddestrato: non partiamo da pesi a zero
# =============================================================================
#
# 🔁 RIPASSO PROPOSITIVO — pesi già imparati (cap. 02b)
# ------------------------------------------------------
# MiniLM non l'hai addestrato tu. Hai scaricato un pacchetto i cui pesi
# avevano già visto montagne di frasi. "Preaddestrato" vuol dire questo:
# il grosso del costo (dati, GPU, settimane) l'ha pagato chi ha pubblicato
# il modello. Tu lo adatti, o lo usi così.
#
# Allenare un Transformer da zero sulla tua cartella di buste paga non sta
# né nei dati né nella 3060. Va bene non farlo. Il corso, da M5 in poi, usa
# modelli già pronti e — molto più avanti, M8 — un adattamento leggero
# (LoRA: una stanza aggiunta, non la casa ricostruita).

# MINI 7.1
# TODO: una riga — perché "preaddestrato" non significa "già giusto sul mio dominio"?
# RISPOSTA:
# perchè il modello è addestrato in termini generali. ma per domini specifici potrebbe non essere abbastanza allenato, e quindi necessitare di miglioramenti.


# 📚 [ALAMMAR cap. 1] riformulato sopra: le tre matrici e la softmax per riga
# sono il cuore del capitolo illustrato. Non c'è un secondo meccanismo da
# andare a cercare nel PDF. Il multi-head e la posizione sono le due aggiunte
# che il disegno completo mette dopo il primo esempio a una testa.


# =============================================================================
# QUIZ DI VERIFICA
# =============================================================================
# V1 · Prevedi: una riga di softmax può sommare a 2?
# RISPOSTA:
# Falso. Softmax somma a 1.
#
# V2 · Vero o Falso: l'embedding contestuale di "banca" è lo stesso nelle due
#      frasi dell'esempio, perché il vettore in ingresso era lo stesso.
# RISPOSTA:
# Falso. il vettore contestualizzato viene "contaminato" dal resto dei token in cui è inserito (il contesto). questo di fatto lo fa spostare all'interno dello spazio dimensionale di significato, in ragione della frase in cui è inserito.
#
# V3 · Trova l'errore:
#      pesi = np.exp(punteggi) / np.exp(punteggi).sum()   # punteggi è (3, 3)
# RISPOSTA:
# spostati = punteggi - punteggi.max(axis=1, keepdims=True)
# pesi = np.exp(spostati) / np.exp(spostati).sum(axis=1, keepdims=True)
#
# V4 · Definizione in una riga: query, chiave, valore.
# RISPOSTA:
# query: "cosa cerco?"; key : "cosa offro?"; value: "cosa consegno se mi scelgono?"
#
# V5 · Completa: contesto = ______________ @ X
# RISPOSTA:
# pesi @ X
#
# V6 · BERT-like o GPT-like per "trova documenti simili a questa nota"?
# RISPOSTA:
# BERT-like
#
# V7 · Perché i Transformer hanno sostituito le reti che leggevano la frase
#      un pezzo alla volta, da sinistra a destra? UN argomento.
# RISPOSTA:
#
#
# V8 · 💬 FEYNMAN — spiega l'attention a un collega web in 5 righe, senza formule.
#      Deve comparire l'idea "ogni parola guarda le altre e si riscrive".
# RISPOSTA:
# immagina una frase come un insieme di ingredienti per fare un dolce (burro, cioccolato, limone ecc.). ognuno di questi, oltre al suo sapore, ha anche un etichetta con scritto a cosa si abbina bene e con cosa gli piacerebbe essere abbinato. leggendo queste etichette, l'attention prende elementi che si mescolano bene e ne unisce un po l'uno all'altro in base a quello che queste etichette comunicano. Alla fine, ogni ingrediente non ha più lo stesso sapore, ma tutti saranno stati "contaminati" in base agli ingredienti che c'erano disponibili, in base a quanto si sposavano tra loro.
#
# V9 · Trova l'errore — un collega scrive:
#      punteggi = (X @ X.T)
#      pesi = softmax(punteggi)          # senza dividere per la scala
#      contestuali = pesi @ X
# Cosa manca e perché conta?
# RISPOSTA:
# Manca la scalatura dei punteggi. i pesi rischiano di diventare troppo grandi, e il softmax di diventare a picco (tutto su un solo token, resto circa 0).:
#      punteggi = (X @ X.T) / np.sqrt(X.shape[1])
#      pesi = softmax(punteggi)          # senza dividere per la scala
#      contestuali = pesi @ X
# 
# V10 · Scenario — nella Torre vuoi che "CUD" e "Certificazione Unica" stiano
# vicine anche se scritte in due modi. Quale pezzo del capitolo decide che
# succeda — la tokenizzazione, l'attention, o la media finale? (una riga)
# RISPOSTA:
# Dei tre pezzi, quello che di fatto produce un avvicinamento in termini semantici è l'attention: se "CUD" e "Certificazione Unica" compaiono in contesti simili (e di fatto è cosi'), i loro vettori contestuali tenderanno ad avvicinarsi.
#
#
# V11 · Collegamento — perché il tuo `E @ q` del cap. 03 funziona solo se
# `embedda` è un encoder e non un decoder? (2 righe)
# RISPOSTA:
# Per il modo diverso che hanno di funzionare: il primo cerca di trovare significati simili di frasi chiuse, mentre il secondo confronta ogni token con tutti quelli che ha prima di lui, e quindi non genera un senso generale di tutto il contesto.

# =============================================================================
# ESERCIZI
# =============================================================================

# E1 · 🔧 [REFACTORING]
# Il ciclo sotto calcola i punteggi query·chiave un elemento alla volta.
# Riscrivilo in una riga con una matmul e la divisione per sqrt(d).
#
#   n, d = X.shape
#   punteggi = np.zeros((n, n))
#   for i in range(n):
#       for j in range(n):
#           punteggi[i, j] = np.dot(X[i], X[j]) / np.sqrt(d)
#
# La tua riga:
#

print("\nEsercizio 1\n")

n = 4
d = 384
rng = np.random.default_rng(1)
X = rng.standard_normal(size=(n, d))
punteggi = (X @ X.T) / np.sqrt(d)

print(punteggi.shape)

# E2 · 🔍 [DEBUG]
# Questo softmax produce nan quando un punteggio è 1000.
#   def softmax_rotto(riga):
#       e = np.exp(riga)
#       return e / e.sum()
#   print(softmax_rotto(np.array([1000.0, 0.0, 0.0])))
# Dove sta il bug e qual è la riga che lo evita? (niente scala progressiva:
# primo tentativo tuo, poi ne parliamo se serve)
#
# 💡 Perché succede, in 3 righe (la teoria prima del debug, Regola 42):
#   `np.exp(1000)` è troppo grande per un float64 → diventa `inf` (overflow).
#   `inf / inf` non è un numero: è `nan`. Il problema non è la divisione,
#   è che l'esponenziale è esploso PRIMA.
# RISPOSTA:
def softmax_corretto(riga):
    spostati = riga - riga.max()
    e = np.exp(spostati)
    return e / e.sum()

# Il motivo è che per i numeri positivi, l'exp tende a produrre numeri che esplodono velocemente (exp(1000) -> inf -> inf/inf = nan). Per fare igiene matematica ed evitare questi problemi, trasliamo tutti i valori in modo che il numero massimo presente nell array sia 0, spostando tutti gli altri valori verso valori negativi.

# E3 · 🧠 [RETRIEVAL] — cap. 03
# 🔁 RIPASSO PROPOSITIVO — top_k
# top_k prende un vettore di punteggi e restituisce le k coppie (indice, valore)
# più alte, con argsort sul meno. Non usa il coseno: ordina numeri già pronti.
# TODO: riscrivi top_k qui, senza aprire il cap. 03. Poi ordinala sui pesi della
#       riga 0 di pesi_conto (i 2 token più guardati da "banca").
#

print("\nEsercizio 3\n")

def new_top_k(arr: NDArray[np.float64], k: int = 3):
    idx_ordinati = np.argsort(-arr)[:k]
    return [(int(i), float(arr[i])) for i in idx_ordinati]

print(new_top_k(pesi_conto[0], 2), "\n")
print(pesi_contratto.shape, "\n")
print(X_contratto.shape, "\n")
print(pesi_contratto @ X_contratto)

# E4 · 🔀 [INTERLEAVING] — cap. 02b + questo
# 🔁 RIPASSO PROPOSITIVO — embedda
# embedda([frase], modello, normalizza=True)[0] è il punto della FRASE intera,
# già contestuale dentro MiniLM, già a norma 1. Non è il vettore della singola
# parola "banca".
# TODO: in 4 righe, confronta a parole (non devi lanciare il modello) che cosa
#       misuri con il coseno fra due embedda e che cosa misura ctx_fiume[0] vs
#       ctx_conto[0] in questo file.
# RISPOSTA:
# Con i coseno tra due embedda misuro la vicinanza semantica di due frasi intere (quindi dopo avere fatto il pool per arrivare al vettore dell'intera query). Coseno di ctx_conto[0] e ctx_fiume[0] misura invece la differenza tra la stessa parola "banca" dopo che la stessa parola è stata mescolata con il suo contesto.

# E5 · 🎯 [COLLOQUIO]
# "Spiega l'attention in 60 secondi, senza formule."
# Prima riga obbligatoria: PUNTI CHE VEDO: 4
# I 4 punti: (1) ogni pezzo guarda gli altri, (2) i pesi sommano a 1,
# (3) il vettore in uscita è una miscela, (4) un caso in cui NON la usi.
# APPUNTI:
# l'Attention è il meccanismo attraverso il quale si è trovato un modo di contaminare ogni token che compone una frase con il contesto in cui si trova, ma distinguendo per ogni token che viene trasformato, da quali altri componenti della frase farsi contaminare di più e da quali meno. Attraverso la query del token in esame, processato tramite dot product con le keys di tutti gli altri token, si estrapola una griglia di valori (una riga per token, e per ogni token una colonna su ogni riga), di fatto dei pesi, i quali poi vengono trasformati in pesi a somma 1 da un softmax. in output dunque, il vettore di ogni token diventerà la somma un punto nuovo nella mappa semantica, in cui ogni coordinata del suo vettore è la risultanza della sommatoria della stessa coordinata contenuta nel value di se stesso e tutti gli altri token, ognuno preso in misura relativa al peso calcolato attraverso l'Attention (griglia dei pesi risultata dal meccanismo KQ). L'attention, per quanto utile ad esempio nel encoder per arrivare a trovare vettori di frasi utili per definire similitudini o differenze semantiche, hanno dei limiti che è bene ricordare: non è utile questo meccaniscmo per trovare match esatti (codici, nomi propri di persone ecc.).

# E6 · ⌨️ [PIPELINE A MEMORIA]
# Su X_conto, riscrivi da zero P2→P3→P4 usando la TUA softmax_righe.
# Stampa il coseno fra ctx[0] e banca. Atteso: sotto 1.
# Cosa avevi dimenticato (scala, max prima di exp, matmul finale):

# nulla

print("\nEsercizio 6\n")

punteggi = (X_conto @ X_conto.T) / np.sqrt(X_conto.shape[1])
pesi = softmax_righe(punteggi)
ctx = pesi @ X_conto
coseno = (ctx[0] @ X_conto[0]) / (np.linalg.norm(ctx[0]) * np.linalg.norm(X_conto[0]))
print(coseno)


# E7 · 🔤 [GLOSSARIO IN CODICE]
# Scrivi scheda_attention(X) -> dict con chiavi esatte:
#   "query", "chiave", "valore", "punteggi", "pesi", "contesto"
# Nel giocattolo query=chiave=valore=X. punteggi e pesi e contesto come in Sez. 3.
# I nomi dentro il dict sono il glossario: non usare "q", "out", "s".
#
# 💡 Perché questo esercizio esiste (Regola 44): i termini nuovi restano solo
# se li TOCCHI in codice. Qui li nomini tu, come chiavi di un record — come
# le colonne di una tabella in un DB, non come etichette di una slide.

print("\nEsercizio 8\n")

def scheda_attention(X: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    punteggi = (X @ X.T) / np.sqrt(X.shape[1])
    pesi = softmax_righe(punteggi)
    ctx = pesi @ X
    return {
        "query": X,
        "chiave": X,
        "valore": X,
        "punteggi": punteggi,
        "pesi": pesi,
        "contesto": ctx        
    }
from pprint import pprint

pprint(scheda_attention(X_conto))

# E8 · 🌐 [CROSS-CAPITOLO] — cap. 03 match esatto + cap. 02 embedding + attention
# Tre pezzi, una domanda.
#   a) match_esatto sui codici fiscali
#   b) coseno fra due titoli (embedda)
#   c) attention che riscrive la parola dentro la frase
# Scenario: due documenti, CF diversi di un carattere, titoli "busta paga" e
# "busta paga", e dentro il testo la parola "banca" è contestuale.
# TODO: quale pezzo DECIDE se sono la stessa persona? Una riga.
# RISPOSTA:
# Il match esatto: anche se cambia solo un carattere, i documenti non parlano della stessa persona.

# E9 · 📚 [ALAMMAR] — già riformulato in Sez. 2 e 6
# TODO: disegna a parole (niente codice) i 4 passi P1–P4 su una frase di 3 token.
#       È la figura del libro, detta sul dominio della torre.
# RISPOSTA:

# E10 · 🌊 [REAL-WORLD] — dati sporchi, nessuna soluzione unica
# Ti arriva un CSV della Torre con una colonna `titolo_documento` così:
#   "busta paga dicembre", "BUSTA PAGA Dicembre ", "cedolino 12/2025",
#   "Certificazione Unica 2025", "CU 2025", "cud 2025"
# Il capo ti chiede: "fammi una funzione che mi dice se due titoli sono lo
# stesso tipo di documento, ma attento ai codici fiscali dentro il testo".
# Non c'è specifica. Non c'è soglia data. Non sai se "CU" è uguale a "CUD".
# TODO: scrivi a parole (5-8 righe) come la affronti PRIMA di scrivere codice.
#   Quali domande fai? Quali pezzi del capitolo usi (match esatto, embedding,
#   attention, soglia)? Cosa NON faresti?
# RISPOSTA: 


# =============================================================================
# MOCK INTERVIEW (Regola 27) — si fa in chat, non in questo file
# =============================================================================
# Quando arrivi qui, scrivi in chat: "mock interview capitolo 04".
# Tre domande, 15 minuti l'una, nessun hint durante la risposta.
# Non leggere la rubrica in fondo prima di averle fatte.
#
# D1 · coding: scrivi softmax_righe e un assert sulla somma di riga.
# D2 · teoria: attention in 60 secondi, più perché batte l'embedding statico.
# D3 · system design: per la torre, encoder o decoder sul ramo "cerca documenti",
#      e dove metti il match esatto dei codici.


# =============================================================================
# 🏗️ PROGETTO — decisione di famiglia (niente modello nuovo)
# =============================================================================
# Compila e ritorna un dict. Criterio nel docstring, come in match_utils.
#
#   def scelta_famiglia_torre() -> dict:
#       chiavi:
#         "ricerca_documenti": "encoder" | "decoder"
#         "generazione_testo": "encoder" | "decoder"
#         "confronto_codici": "attention" | "match_esatto"
#         "perche_ricerca": str   # una frase
#
# Assert di regressione (tienili nel file quando la funzione c'è):
#   s = scelta_famiglia_torre()
#   assert s["ricerca_documenti"] == "encoder"
#   assert s["generazione_testo"] == "decoder"
#   assert s["confronto_codici"] == "match_esatto"


def scelta_famiglia_torre() -> dict:
    """Decisione di prodotto: quale famiglia per quale lavoro della torre.

    Criterio:
    - cercare / confrontare testi già scritti → encoder (MiniLM è già questo)
    - scrivere testo nuovo → decoder (Modulo 5, non ora)
    - codici fiscali e IBAN → match esatto, mai attention e mai coseno
    """
    raise NotImplementedError("Compila il dict. Gli assert sono nel commento sopra.")

P = np.array([[1.0, 2.0], [0.0, 3.0]])
massimi = P.max(axis=1)  # volevi il massimo di ogni riga

print(massimi)



# =============================================================================
# SOLUZIONI — solo dopo il tentativo
# =============================================================================
#
# Q1 (1, 384) — embedda su una stringa resta una matrice.
# Q2 il token è il pezzo emesso; la sottoparola è un token-frammento, anche di
#    parole comuni. Una sottoparola non è "sempre una parola intera".
# Q3 id 0 non esiste: DataFrame vuoto. Si usa iloc[0].
# Q4 Falso. Match esatto dopo strip e minuscole.
# Q5 p >= soglia   (o p > soglia, se è la tua convenzione e la dichiari)
# Q6 "da_rivedere"
# Q7 no; la stringa dichiarata è "diversi"
# Q8 il classificatore (la maschera). Il coseno sceglie dentro.
#
# softmax_righe di riferimento:
#   def softmax_righe(punteggi):
#       z = punteggi - punteggi.max(axis=1, keepdims=True)
#       e = np.exp(z)
#       return e / e.sum(axis=1, keepdims=True)
#
# Mini 3.1: somma 1. Il contesto mescola "banca" con parole diverse, quindi
#   i due vettori in uscita non coincidono più.
# Mini 3.2: pesi circa 0.45, 0.27, 0.27 → resta solo la prima coppia.
# Mini 3.3: token.
# V1 no, somma 1.
# V2 Falso. Ingresso uguale, uscita diversa (coseno circa 0.825).
# V3 sum() senza axis somma TUTTA la matrice e non stabilizza. Va axis=1
#    con keepdims, e si sottrae il max di riga.
# V5 pesi
# V6 encoder (BERT-like / MiniLM)
# V7 un argomento solido: ogni pezzo vede tutto il contesto in un colpo
#    (dipendenze lunghe) e le frasi di un batch si calcolano in parallelo,
#    non un token dopo l'altro.
# V9 manca `/ np.sqrt(d)`: senza scala, con vettori lunghi i punteggi esplodono
#    e la softmax schiaccia tutto su un solo token (il massimo va a 1, il resto a 0).
# V10 l'attention: è lei che, dentro l'encoder, avvicina i vettori contestuali
#    di "CU" e "Certificazione" perché compaiono in contesti simili. La media
#    finale eredita quella vicinanza, ma non la crea.
# V11 `E @ q` è una ricerca per similarità su vettori STABILI. Un decoder non
#    produce un punto per la frase: produce una previsione sul token successivo.
#    Serve un encoder (come MiniLM) che legga tutta la frase e ne dia un punto.
#
# E1: punteggi = (X @ X.T) / np.sqrt(d)
# E2: exp(1000) overflow. Sottrarre il massimo della riga prima di exp.
# E8: decide il match esatto sul codice fiscale. Attention e coseno non
#     promuovono due persone diverse a "la stessa".
# E9: P1 tre vettori; P2 griglia 3×3 di prodotti scalati; P3 ogni riga diventa
#     pesi che sommano a 1; P4 ogni token è la media pesata degli altri.
# E10: non c'è una risposta giusta. Valutiamo l'approccio: se proponi match
#      esatto su "CU" vs "CUD" senza chiedere la mappa dei sinonimi, è un
#      buco. Se proponi coseno su tutto senza dire che i codici fiscali vanno
#      estratti e confrontati a parte, è un buco. Se chiedi "quanti errori di
#      battitura ci sono?" e proponi una soglia da tarare, è un approccio
#      solido.
#
# scelta_famiglia_torre di riferimento:
#   return {
#       "ricerca_documenti": "encoder",
#       "generazione_testo": "decoder",
#       "confronto_codici": "match_esatto",
#       "perche_ricerca": "MiniLM legge la frase intera e ne fa un punto: è un encoder.",
#   }
#
# RUBRICA MOCK (non leggere prima)
# D1 Passeresti se softmax stabile + assert somma 1. Borderline se manca il max.
# D2 Passeresti se c'è la riscrittura contestuale e il caso statico che fallisce.
# D3 Passeresti se encoder per la ricerca, match esatto per i codici, decoder
#    solo nominato come passo successivo.
