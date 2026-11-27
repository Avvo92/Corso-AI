# -----------------------------------------------------------------------------
# E6 · ⌨️ [PIPELINE A MEMORIA] — P1 → P2 → P3 senza guardare sopra
# -----------------------------------------------------------------------------
# Scrivi da zero, in fondo al file o su un foglio poi ricopiato, la pipeline
# completa su un mini-benchmark: 4 query con tipo atteso noto
#   ("busta paga con totale competenze e trattenute del mese" → busta_paga;
#    "redditi da lavoro dipendente e ritenute nella certificazione unica" → cu;
#    "estratto conto con elenco movimenti bonifici e saldo progressivo" → estratto_conto;
#    "atto notarile" → altro).
# Per ogni query: embedda → E @ q → top_k → decidi_con_soglia(0.70).
# Stampa una tabellina con, per ogni query: i 3 vicini (tipo + punteggio),
# precision@3 sul RANKING (la tua precision_su_k sui tipi dei 3 vicini, PRIMA
# della soglia), quanti vicini passano la soglia, esito ("risposta"/"non_lo_so").
# Poi rileggi la Sez. 2-4 e segna cosa avevi dimenticato (se qualcosa).
# Nota: le query 1-3 sono volutamente "piene di contesto" (quelle corte
# funzionano peggio, Sez. 5.3); la 4 è volutamente fuori corpus.

# =============================================================================
# SETUP — carica mappa e testi (riuso dal 02b)
# =============================================================================

import os
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from embed_utils import carica_modello_frasi, embedda, carica_vettori


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERCORSO_CSV = os.path.join(BASE_DIR, "dati", "note_documenti.csv")
PERCORSO_CONTRATTO = os.path.join(BASE_DIR, "dati", "contratti", "contratto.pkl")

note = pd.read_csv(PERCORSO_CSV)
testi = note["testo"].tolist()
E = carica_vettori()
modello = carica_modello_frasi()

def top_k(punteggi: NDArray[np.float64], k: int) -> list[tuple[int, float]]:
    if k > len(punteggi):
        raise ValueError(f"K non può essere maggiore della lunghezza di punteggi ({len(punteggi)})")
    idx_sorted = np.argsort(-punteggi)[:k]
    return [(int(idx), float(punteggi[idx])) for idx in idx_sorted]

def decidi_con_soglia(vicini: list[tuple[int, float]], soglia: float = 0.7) -> list[tuple[int, float]]:
    return [(i, v) for i, v in vicini if v > soglia]

def precision_su_k(tipi_vicini: list[str], tipo_atteso: str, k: int) -> float:
    return float(sum(1 for t in tipi_vicini[:k] if t == tipo_atteso) / k)

def pipeline_a_memoria(
    benchmark: list[tuple[str, str]],
    corpus_tipi: list[str],
    E: NDArray[np.float64],
    modello,
    k: int = 3,
    soglia: float = 0.7):
    
    qs = embedda([t for t, _ in benchmark], modello, normalizza=True)
    tipi_qs = [tipo for _, tipo in benchmark]
    for j, (q, tipo) in enumerate(zip(qs, tipi_qs)):
        S = E @ q
        tops = top_k(S, k)
        precision_prima = precision_su_k([corpus_tipi[i] for i, _ in tops], tipo, k)
        tops_dopo_soglia = decidi_con_soglia(tops, soglia)
        precision_dopo = precision_su_k([corpus_tipi[i] for i, _ in tops_dopo_soglia], tipo, k)
        risposta_modello = "risposta" if tops_dopo_soglia else "non_lo_so"
        print(f"\nQuery: {benchmark[j]}\n")        
        print(f"Top{k}:")
        for t in tops:
            print(f"Idx:    {t[0]}")
            print(f"Coseno: {t[1]}")
            print(f"Tipo:   {corpus_tipi[t[0]]}\n")
        print(f"Precision@{k} prima della soglia:  {precision_prima}")
        print(f"Precision@{k} dopo la soglia:      {precision_dopo}")
        print(f"N vicini che superano la soglia:   {len(tops_dopo_soglia)} ")
        print(f"Risposta modello:                  {risposta_modello}")
        
benchmark = [
    ("busta paga con totale competenze e trattenute del mese", "busta_paga"),
    ("redditi da lavoro dipendente e ritenute nella certificazione unica", "cu"),
    ("estratto conto con elenco movimenti bonifici e saldo progressivo", "estratto_conto"),
    ("atto notarile", "altro")
]

if __name__ == "__main__":
    pipeline_a_memoria(benchmark, note['tipo'].tolist(), E, modello, 3, 0.7)