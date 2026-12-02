import requests

BASE_URL = "http://127.0.0.1:8026"
MODEL = "bielik-base"

# 1. Typed decision (/v1/systemone)
decision_payload = {
    "model": MODEL,
    "state": (
        "Faktura 12/2026 na 4 300 EUR nie została opłacona. "
        "Termin płatności minął wczoraj. Klient spóźniał się z płatnością dwa razy w tym roku."
    ),
    "questions": {
        "status": {
            "type": "choice",
            "instructions": "Jaki jest status faktury?",
            "criteria": {
                "paid": "Opłacona",
                "overdue": "Nieopłacona, termin minął",
                "not_due": "Nieopłacona, termin jeszcze nie minął",
            },
        },
        "deadline_passed": {
            "type": "noul",
            "instructions": "Czy termin płatności minął?",
            "criteria": {"false": "Nie", "true": "Tak"},
        },
        "urgency": {
            "type": "score",
            "instructions": "Jak pilna jest windykacja?",
            "criteria": ["brak", "niska", "średnia", "wysoka", "krytyczna"],
        },
        "actions": {
            "type": "labels",
            "instructions": "Które działania należy teraz podjąć?",
            "criteria": {
                "reminder": "Wysłać przypomnienie o płatności",
                "interest": "Naliczć odsetki za opóźnienie",
                "cancel": "Anulować fakturę",
            },
        },
    },
}

decision_resp = requests.post(f"{BASE_URL}/v1/systemone", json=decision_payload, timeout=120)
decision_resp.raise_for_status()
print("SystemOne decision:", decision_resp.json())

# 2. Autoregressive chat (/v1/chat/completions) on the exact same loaded model
chat_payload = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": "Napisz krótkie, uprzejme przypomnienie o zapłacie faktury 12/2026."}
    ],
    "temperature": 0.2,
    "max_tokens": 256,
}

chat_resp = requests.post(f"{BASE_URL}/v1/chat/completions", json=chat_payload, timeout=120)
chat_resp.raise_for_status()
print("Chat completion:", chat_resp.json()["choices"][0]["message"]["content"])
