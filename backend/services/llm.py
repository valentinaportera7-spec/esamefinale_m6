
import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b"


def interpret_question(question, columns):
    prompt = f"""
Sei un analista di dati.
Il dataset contiene queste colonne: {columns}.

Interpreta la domanda dell'utente e restituisci esclusivamente un JSON valido
con questa struttura:
{{
    "operation": "describe | mean | correlation",
    "column": "nome_colonna oppure null"
}}

Regole:
- describe: statistiche descrittive del dataset o di una colonna.
- mean: media di una colonna specifica.
- correlation: correlazioni tra le colonne.
- Usa solo le colonne disponibili.
- Non inventare operazioni.

Domanda: {question}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0.1}
            },
            timeout=120
        )

        response.raise_for_status()
        content = response.json()["message"]["content"]
        result = json.loads(content)

        return result

    except requests.RequestException as e:
        raise RuntimeError(f"Errore di connessione a Ollama: {e}")
    except (KeyError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Risposta non valida del modello: {e}")
