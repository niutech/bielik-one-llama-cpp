# Bielik-One-llama-cpp

Zunifikowany serwer czatu (`/v1/chat/completions`, `/v1/completions`) oraz silnika decyzji (`/v1/systemone`) dla modelu `Bielik-11B-v3.2-Instruct` uruchomionym na llama.cpp (zewnętrzny `llama-server` lub wbudowany `llama-cpp-python`), działający na jednym załadowanym modelu bez narzutu pamięci.

Obsługuje format GGUF w `BF16` oraz kwantyzacji `Q8_0`, a także starsze modele `Bielik-One-11B-v3.1-r1` / `Bielik-One-4B-r1` w trybie `legacy`.

Szczegóły konwersji BF16/Q8_0 oraz kalibracji: [KWANTYZACJA](KWANTYZACJA.md).

## Jak działa silnik w Bieliku 11B v3.2

Zgodnie z dokumentacją [Typed decisions dla Bielik-11B-v3.2-Instruct](https://huggingface.co/speakleash/Bielik-11B-v3.2-Instruct#typed-decisions) i [Native Bielik 3.2](https://github.com/speakleash/bielik-one/blob/main/docs/native.md):

- Jeden model, zero narzutu pamięci: ten sam załadowany model GGUF obsługuje jednocześnie generowanie tekstu (`/v1/chat/completions`, `/v1/completions`) oraz decyzje (`/v1/systemone`). Nie wymaga LoRA, dodatkowych głowic ani drugiego procesu z wagami.
- Natywne tokeny odpowiedzi: zamiast `<|systemone_decision_XXXX|>` silnik formatuje stan i kryteria w ChatML z sufiksem `<|im_start|>assistant\n<think></think>` (lub bez niego przy `--decision-prefix plain`) i odczytuje logity istniejących tokenów odpowiedzi:
  - `choice`: `A..Z`, `a..z`, `AA..ZZ` (do 255 opcji),
  - `noul`: `no` i `yes`,
  - `score`: cyfry `0..9` (2–10 poziomów),
  - `labels`: automatycznie rozwijane do niezależnych binarnych odczytów `noul` z temperaturą `labels` i progiem `0.5` (bez limitu puli etykiet `choice`).
- Dwa tryby backendu:
  1. Wbudowany `llama-cpp-python`: ładuje plik GGUF tylko raz. Endpoint `/v1/systemone` odczytuje surowe logity bezpośrednio przez `llama_get_logits_ith(ctx, -1)` z ponownym użyciem prefiksu KV cache (`kv_cache_seq_rm`), a `/v1/chat/completions` korzysta z tej samej instancji `Llama` (w tym streaming SSE).
  2. Zewnętrzny `llama-server` (`--backend-url`): łączy się z uruchomionym serwerem llama.cpp, który ładuje plik GGUF tylko raz. Endpointy `/v1/chat/completions` i `/v1/completions` są przekazywane bezpośrednio (ze streamingiem SSE, szablonem Jinja, tool-callingiem i ciągłym batchingiem llama.cpp), a `/v1/systemone` tokenizuje przez `POST /tokenize` i odczytuje względne logity tokenów odpowiedzi przez `POST /completion` (`logit_bias` + `post_sampling_probs` + `samplers: ["temperature"]` + `cache_prompt: true`).

## Instalacja

### Lokalny `llama-cpp-python`

CPU / domyślny build:

```bash
pip install -e '.[local]'
```

Dla NVIDIA CUDA:

```bash
CMAKE_ARGS='-DGGML_CUDA=on' FORCE_CMAKE=1 \
  pip install --upgrade --force-reinstall --no-cache-dir llama-cpp-python
pip install -e '.[local]'
```

Do uruchamiania testów użyj `pip install -e '.[test]'` (lub `'.[local,test]'`).

### Zewnętrzny `llama-server` (bez kompilacji C++/CUDA)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

## Uruchomienie

### Lokalny `llama-cpp-python` (jeden proces)

```bash
bielik-one-llama-cpp check ./Bielik-11B-v3.2-Instruct-Q8_0.gguf

bielik-one-llama-cpp serve ./Bielik-11B-v3.2-Instruct-Q8_0.gguf \
  --host 127.0.0.1 --port 8026 --n-ctx 32768 --n-gpu-layers -1
```

Dla wariantu `BF16` podaj `./Bielik-11B-v3.2-Instruct-BF16.gguf` (jeśli obok pliku znajduje się oficjalny `calibration.json` dla BF16, zostanie wczytany automatycznie).

### Zewnętrzny `llama-server`

Uruchom `llama-server` (z llama.cpp) na porcie np. `8080`:

```bash
llama-server -m ./Bielik-11B-v3.2-Instruct-Q8_0.gguf \
  --alias bielik-one --host 127.0.0.1 --port 8080 \
  --ctx-size 32768 --parallel 4 --jinja -ngl 99
```

Następnie uruchom frontend/silnik decyzji wskazując `--backend-url` (opcjonalnie `--backend-api-key` i `--backend-model-name` dla zewnętrznego `llama-server`, ewentualnie `--model-name` i `--api-key` dla samego serwera `bielik-one-llama-cpp`):

```bash
bielik-one-llama-cpp check --backend-url http://127.0.0.1:8080

bielik-one-llama-cpp serve --backend-url http://127.0.0.1:8080 \
  --backend-api-key "$LLAMA_KEY" --backend-model-name "$LLAMA_MODEL" \
  --host 127.0.0.1 --port 8026 --workers 4 \
  --calibration ./Bielik-11B-v3.2-Instruct-Q8_0.calibration.json
```

Oba endpointy (`/v1/chat/completions` i `/v1/systemone`) są dostępne pod `http://127.0.0.1:8026` pod wspólną nazwą modelu: `bielik-one`.

## API

- `GET /health`, `GET /v1/systemone/health` — status gotowości serwera i kalibracji
- `GET /v1/models` — lista modeli (domyślnie `bielik-one`)
- `POST /v1/systemone` — decyzje typowane (`choice`, `noul`, `score`, `labels`)
- `POST /v1/chat/completions` — standardowy czat kompatybilny z OpenAI API (w tym `stream: true`)
- `POST /v1/completions` — standardowe uzupełnianie tekstu kompatybilny z OpenAI API

### Przykład żądania `/v1/systemone`

```bash
curl -s http://127.0.0.1:8026/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bielik-one",
    "state": "Faktura 12/2026 na 4300 EUR nie została opłacona. Termin minął wczoraj.",
    "questions": {
      "status": {
        "type": "choice",
        "instructions": "Jaki jest status faktury?",
        "criteria": {
          "paid": "Opłacona",
          "overdue": "Nieopłacona, termin płatności minął",
          "not_due": "Nieopłacona, termin jeszcze nie minął"
        }
      },
      "late": {
        "type": "noul",
        "instructions": "Czy termin płatności minął?",
        "criteria": {"false": "Nie", "true": "Tak"}
      },
      "urgency": {
        "type": "score",
        "instructions": "Jak pilna jest windykacja?",
        "criteria": ["brak", "niska", "średnia", "wysoka", "krytyczna"]
      },
      "actions": {
        "type": "labels",
        "instructions": "Które działania są teraz właściwe?",
        "criteria": {
          "reminder": "Wysłać przypomnienie",
          "interest": "Nalicz odsetki",
          "cancel": "Anulować fakturę"
        }
      }
    }
  }'
```

### Przykład żądania `/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8026/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bielik-one",
    "messages": [{"role": "user", "content": "Streść status faktury w jednym zdaniu."}],
    "temperature": 0.2
  }'
```

### Opcje żądania `/v1/systemone`

- `read_twice` (domyślnie `true` w trybie natywnym Bielik 3.2): powtarza wejście przed decyzją, jeśli standardowy prompt mieści się w `read_twice_max_input_tokens`.
- `read_twice_max_input_tokens` (domyślnie `4096`, lub `null` bez progu): próg długości standardowego promptu (w tokenach) dla `read_twice`. Przekroczenie limitu kontekstu (`n_ctx`) zwraca błąd `422` bez ucinania.
- `permutations` (`1..16`, domyślnie `1`) i `seed` (domyślnie `0`): uśrednianie permutacji kolejności opcji.
- `questions_before_state` (domyślnie `false`): umieszcza zapowiedź pytań przed stanem.
- `prompt_details` (domyślnie `false`): dołącza szczegółowe długości promptów w polu `prompt.reads`.
- `temperature`: opcjonalne nadpisanie kalibracji (liczba lub mapa po typach pytań).

## Testy

```bash
pip install -e '.[test]'
pytest -q
```
