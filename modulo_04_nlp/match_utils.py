import unicodedata
from embed_utils import embedda, carica_modello_frasi


def match_esatto(valore_a: str, valore_b: str) -> bool:
    return unicodedata.normalize("NFC", valore_a).strip().lower() == unicodedata.normalize("NFC", valore_b).strip().lower()

def match_semantico(testo_a: str, testo_b: str, modello) -> float:
    embs = embedda([testo_a, testo_b], modello, normalizza=True)
    return float(embs[0] @ embs[1])

def verifica_coppia_documenti(doc_a: dict[str, str], doc_b: dict[str, str], modello, soglia: float = 0.50) -> dict:
    """
    Confronta due documenti su CF (match esatto) e titoli (coseno).
    Criterio di esito (soglia default 0.50):
    - CF diversi → mai "coerenti" (esito "diversi")
    - CF uguali e coseno titoli > soglia → "coerenti"
    - CF uguali e coseno titoli <= soglia → "da_rivedere"
    Restituisce:
        dict con chiavi cf_uguali, coseno_titoli, sopra_soglia, esito.
    """
    cf_uguali = match_esatto(doc_a['cf'], doc_b['cf'])
    sim = match_semantico(doc_a['titolo'], doc_b['titolo'], modello)
    if cf_uguali == True and sim > soglia:
        esito = "coerenti"
    if sim > soglia and cf_uguali == False:
        esito = "da_rivedere"
    if sim <= soglia and cf_uguali:
        esito = "da_rivedere"
    if sim <= soglia and cf_uguali == False:
        esito = "diversi"
    return {
        "cf_uguali": cf_uguali,
        "coseno_titoli": sim,
        "sopra_soglia": sim > soglia,
        "esito": esito
    }

modello = carica_modello_frasi()
assert match_esatto("RSSMRA80A01H501X", "rssmra80a01h501x ") is True
doc1 = {"cf": "RSSMRA80A01H501X", "titolo": "Busta paga ottobre 2025"}
doc2 = {"cf": "RSSMRA80A01H501X", "titolo": "Certificazione Unica 2026"}
assert verifica_coppia_documenti(doc1, doc2, modello)["esito"] == "da_rivedere"
doc_ok = {"cf": "RSSMRA80A01H501X", "titolo": "Cedolino di ottobre 2025"}
assert verifica_coppia_documenti(doc1, doc_ok, modello)["esito"] == "coerenti"
doc3 = {"cf": "VRDLGI90B02F205Z", "titolo": "Busta paga ottobre 2025"}
assert verifica_coppia_documenti(doc1, doc3, modello)["esito"] != "coerenti"