# Bielik-11B-v3.2 GGUF: BF16, Q8_0 i kalibracja

Silnik obsługuje natywny tryb **`speakleash/Bielik-11B-v3.2-Instruct`** w plikach GGUF **`BF16`** oraz **`Q8_0`** (bez dodatkowych wag, LoRA i bez narzutu pamięci między czatem a decyzjami).

## Konwersja modelu do GGUF (BF16 oraz Q8_0)

Pobierz oryginalny checkpoint `speakleash/Bielik-11B-v3.2-Instruct` (w tym `calibration.json` i tokenizer) i przekonwertuj go narzędziami `llama.cpp`:

```bash
hf download speakleash/Bielik-11B-v3.2-Instruct --local-dir ./Bielik-11B-v3.2-Instruct

# Wariant BF16
./scripts/convert_to_gguf.sh ./Bielik-11B-v3.2-Instruct \
  ./Bielik-11B-v3.2-Instruct-BF16.gguf bf16

# Wariant Q8_0
./scripts/convert_to_gguf.sh ./Bielik-11B-v3.2-Instruct \
  ./Bielik-11B-v3.2-Instruct-Q8_0.gguf q8_0
```

Możesz też użyć `llama-quantize` na pliku BF16:

```bash
llama-quantize ./Bielik-11B-v3.2-Instruct-BF16.gguf \
  ./Bielik-11B-v3.2-Instruct-Q8_0.gguf Q8_0
```

Przed uruchomieniem zweryfikuj natywne tokeny odpowiedzi (`A..Z`, `a..z`, `AA..`, `no`, `yes`, `0..9`, `<think></think>`):

```bash
bielik-one-llama-cpp check ./Bielik-11B-v3.2-Instruct-Q8_0.gguf
# lub przy zewnętrznym llama-server:
bielik-one-llama-cpp check --backend-url http://127.0.0.1:8080
```

## Zasady automatycznej kalibracji

W trybie natywnym Bielika 3.2 biblioteka **nie zawiera wbudowanych na sztywno temperatur** (temperatury z v3.1 nie mają zastosowania do natywnych tokenów odpowiedzi v3.2). Kolejność automatycznego wyboru przy `--calibration auto` (domyślne):

1. Plik dodatkowy `<nazwa-pliku-GGUF-bez-rozszerzenia>.calibration.json` obok pliku GGUF (np. `Bielik-11B-v3.2-Instruct-Q8_0.calibration.json` lub `Bielik-11B-v3.2-Instruct-BF16.calibration.json`).
2. Plik `calibration.json` w katalogu pliku GGUF, jeśli zadeklarowana w nim precyzja pasuje do wariantu GGUF (np. oficjalny `calibration.json` dla `BF16`). Dla `Q8_0` nie jest automatycznie używany plik kalibracji dla `BF16`.
3. Jeśli brak dopasowanego pliku, silnik używa surowych prawdopodobieństw (`T=1.0`).
4. Opcja `--no-calibration` zawsze wymusza `T=1.0`. Opcja `--calibration PATH` jawnie wskazuje plik kalibracji (działa zarówno dla lokalnego GGUF, jak i dla `--backend-url`).

Pliki oznaczone `"complete_validation_collection": false` lub z brakującymi typami (`choice`, `binary`, `score`, `labels`) przy ścisłej walidacji powodują błąd startu zamiast cichego fallbacku.

### Wyznaczanie kalibracji dla Q8_0 lub własnego zbioru

```bash
bielik-one-llama-cpp calibrate ./Bielik-11B-v3.2-Instruct-Q8_0.gguf \
  --dataset ./validation.jsonl \
  --min-samples-per-type 20
```

Wynik zapisze się jako `./Bielik-11B-v3.2-Instruct-Q8_0.calibration.json`, zawierając temperatury dla `choice`, `binary`, `score` oraz `labels` (w trybie natywnym `labels` otrzymuje własną temperaturę dopasowaną na skalarnych predykcjach `P(yes)`).

Dla zewnętrznego `llama-server`:

```bash
bielik-one-llama-cpp calibrate \
  --backend-url http://127.0.0.1:8080 \
  --dataset ./validation.jsonl \
  --output ./Bielik-11B-v3.2-Instruct-Q8_0.calibration.json
```

### Starsze modele Bielik-One v3.1 / 4B (tryb legacy)

Pliki GGUF dla `Bielik-One-11B-v3.1-r1` oraz `Bielik-One-4B-r1` zawierające tokeny `<|systemone_decision_XXXX|>` są nadal wykrywane automatycznie (`--mode auto`) albo można je wymusić przez `--mode legacy`.
