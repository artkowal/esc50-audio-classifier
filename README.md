# Rozpoznawanie dźwięków otoczenia (ESC-50)

Projekt: *Sieci neuronowe i uczenie głębokie* (Akademia Tarnowska, 2026).

Model dostaje 5-sekundowe nagranie i przypisuje je do jednej z 50 klas, np. pies, deszcz, syrena czy kaszel. Porównujemy dwie sieci uczone od zera:

- **CNN 2D** na log-mel-spektrogramie,
- **1D-CNN + GRU** na surowym sygnale.

Oba modele mają wyjaśnienia (Grad-CAM, Integrated Gradients) i działają w aplikacji Streamlit.

## Wyniki

5-krotna walidacja krzyżowa na oficjalnych foldach ESC-50:

| | CNN | GRU |
|---|---|---|
| Accuracy | **73,4 ± 3,3%** | 58,3 ± 2,7% |
| F1 macro | 0,724 | 0,572 |
| Parametry | 401 650 | 382 258 |
| Czas epoki (RTX 5060 Laptop) | 2,8 s | 1,2 s |
| Predykcja: GPU / CPU | 0,8 / 16–17 ms | 0,4 / 21–50 ms |

Dla porównania, w literaturze (modele uczone tylko na ESC-50):

- prosta CNN: 64,5%,
- sieci na surowym sygnale: 51–69%,
- człowiek: 81,3%.

Czas na CPU zależy od obciążenia laptopa (pomiary z różnych uruchomień). CNN był szybszy w każdym pomiarze.

## Wymagania

- Python 3.12, system Linux (testowane na Ubuntu 24.04).
- Karta NVIDIA ze sterownikiem obsługującym CUDA 12.8 lub nowszą (wymagane dla RTX 50xx).
- Bez karty graficznej predykcja, XAI i aplikacja też działają, tylko wolniej. Trening na CPU jest bardzo wolny.

## Instalacja

```bash
git clone https://github.com/artkowal/esc50-audio-classifier.git
cd esc50-audio-classifier
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Dane:** pobierz ESC-50 z https://github.com/karolpiczak/ESC-50 (*Code → Download ZIP*, ok. 600 MB) i rozpakuj tak, żeby powstał folder `data/ESC-50-master/`, zawierający `audio/` i `meta/esc50.csv`. Licencja zbioru: CC BY-NC 3.0.

## Szybki start: aplikacja

Ostateczne modele są w repozytorium (`models/`), więc aplikację można uruchomić bez trenowania:

```bash
streamlit run src/app.py
```

Aplikacja otworzy się w przeglądarce, zwykle pod adresem http://localhost:8501. Możesz wgrać plik audio albo nagrać dźwięk mikrofonem.

## Odtworzenie wyników

Wszystkie komendy uruchamiamy z głównego folderu repozytorium, z aktywnym `.venv`. Wyniki trafiają do `docs/wyniki/`, a wykresy do `docs/figures/`.

**Uwaga:** komendy nadpisują zapisane wyniki. Krok 5 nadpisuje ostateczne modele w `models/`, a kroki 6–9 raporty i wykresy w `docs/`. Żeby wrócić do wersji z repozytorium, użyj `git restore models/ docs/`.

| Krok | Komenda | Co robi |
|---|---|---|
| 1. Dane | `python src/dane.py` | kontrola podziału na foldy (1200 / 400 / 400) |
| 2. Cache | `python src/przygotuj_cache.py` | przepróbkowanie 2000 nagrań do 16 kHz (`data/cache/`) |
| 3. EDA | `python src/eda_jakosc.py`<br>`python src/eda_etykiety.py`<br>`python src/eda_wizualizacje.py` | jakość plików, rozkład klas, wizualizacje, t-SNE/UMAP, nietypowe próbki |
| 4. Potok i modele | `python src/potok.py`<br>`python src/modele.py` | kontrola kształtów batchy, liczba parametrów, przebieg w przód |
| 5. Trening | `python src/trening.py --model cnn`<br>`python src/trening.py --model gru` | ostateczne modele (ok. 5 i 2 min) |
| 6. Test | `python src/ewaluacja.py models/cnn_aug_lr0.001_cosine_val4_test5.pt models/gru_aug_lr0.001_cosine_val4_test5.pt` | metryki, macierz pomyłek, ROC/PR na foldzie 5 |
| 7. Walidacja krzyżowa | patrz niżej | 5-krotna CV (ok. 30 min) |
| 8. Porównanie | `python src/porownanie.py` | koszt obliczeniowy, t-SNE cech sieci, tabela z literaturą |
| 9. XAI | `python src/xai.py` | Grad-CAM, Integrated Gradients, test ciszy, profil częstotliwości |

Komenda dla kroku 7:

```bash
for k in 1 2 3 4; do v=$(( k==1 ? 5 : k-1 )); python src/trening.py --model cnn --val-fold $v --test-fold $k; python src/trening.py --model gru --val-fold $v --test-fold $k; done
python src/ewaluacja.py models/{cnn_aug,gru_aug}_lr0.001_cosine_{val5_test1,val1_test2,val2_test3,val3_test4,val4_test5}.pt
python src/cv_podsumowanie.py cnn_aug_lr0.001_cosine gru_aug_lr0.001_cosine
```

**Skrypty pomocnicze** (eksperymenty opisane w dokumentacji):

- `trening.py` przyjmuje opcje `--bez-augmentacji`, `--lr`, `--scheduler {cosine,plateau,constant}`, `--dropout` i `--gru-dropout`;
- `porownaj_podzialy.py` porównuje warianty na 4 podziałach walidacyjnych;
- `zestawienie.py nazwa1 nazwa2 ... --wyjscie NAZWA` tworzy tabelę i wykres krzywych uczenia podanych eksperymentów (bez nazw: wszystkich z `docs/wyniki/`);
- `test_ciszy.py` sprawdza odporność modeli na zamianę ciszy w nagraniach na szum.

## Ustawienia

| | |
|---|---|
| Podział danych | foldy 1–3 trening, fold 4 walidacja, fold 5 test (oficjalne foldy ESC-50) |
| Wejście | 16 kHz, 5 s (80 000 próbek); CNN: log-mel 128 × 501 liczony na GPU |
| Augmentacja (trening) | przesunięcie w czasie, głośność ±6 dB, szum tła; dla CNN dodatkowo SpecAugment |
| Trening | CrossEntropyLoss, AdamW (lr 1e-3, weight decay 1e-2), batch 32, maks. 100 epok |
| Kontrola uczenia | rozgrzewka LR 5 epok, spadek kosinusowy, Early Stopping (20 epok), checkpoint wg najniższej straty walidacyjnej |

Ziarno losowości: 0. Wyniki na GPU mogą różnić się między uruchomieniami o ok. 1 p.p. (niedeterminizm cuDNN).

## Struktura repozytorium

```
data/            ESC-50 i cache (poza gitem)
docs/            raporty dla prowadzącego, wyniki (wyniki/) i wykresy (figures/)
models/          checkpointy: dwa ostateczne (*_val4_test5.pt) i modele z pozostałych eksperymentów
src/             kod
requirements.txt
```
