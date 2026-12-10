"""Aplikacja Streamlit do rozpoznawania dźwięków otoczenia (CNN i GRU obok siebie).

Uruchomienie (z głównego folderu repozytorium, z aktywnym .venv):
    streamlit run src/app.py
Aplikacja otworzy się w przeglądarce (zwykle http://localhost:8501).

Przetwarzanie nagrania użytkownika: mono -> 16 kHz -> wycięcie do 5 s -> normalizacja amplitudy
(jak w treningu; wyjątek: krótsze nagrania dopełniamy cichym szumem, nie zerami).
"""
import io
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import torch
from captum.attr import IntegratedGradients
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from dane import ROOT
from ewaluacja import load_model
from potok import N_MELS, peak_normalize
from przygotuj_cache import N_SAMPLES, SR, to_16k
from xai import HOP, N_FRAMES, NOISE_STD, SpecNet, frame_profile

CNN_CKPT = ROOT / "models" / "cnn_aug_lr0.001_cosine_val4_test5.pt"
GRU_CKPT = ROOT / "models" / "gru_aug_lr0.001_cosine_val4_test5.pt"
LOW_CONFIDENCE = 0.4

# Klasy ESC-50 w kolejności numerów 0-49 (nazwa angielska, nazwa polska)
CLASSES = [
    ("dog", "pies"), ("rooster", "kogut"), ("pig", "świnia"), ("cow", "krowa"), ("frog", "żaba"),
    ("cat", "kot"), ("hen", "kura"), ("insects", "owady"), ("sheep", "owca"), ("crow", "wrona"),
    ("rain", "deszcz"), ("sea_waves", "fale morskie"), ("crackling_fire", "trzaskający ogień"),
    ("crickets", "świerszcze"), ("chirping_birds", "śpiew ptaków"), ("water_drops", "krople wody"),
    ("wind", "wiatr"), ("pouring_water", "nalewanie wody"), ("toilet_flush", "spłukiwanie toalety"),
    ("thunderstorm", "burza"), ("crying_baby", "płacz dziecka"), ("sneezing", "kichanie"),
    ("clapping", "klaskanie"), ("breathing", "oddychanie"), ("coughing", "kaszel"), ("footsteps", "kroki"),
    ("laughing", "śmiech"), ("brushing_teeth", "mycie zębów"), ("snoring", "chrapanie"),
    ("drinking_sipping", "picie"), ("door_wood_knock", "pukanie do drzwi"), ("mouse_click", "kliknięcie myszy"),
    ("keyboard_typing", "pisanie na klawiaturze"), ("door_wood_creaks", "skrzypienie drzwi"),
    ("can_opening", "otwieranie puszki"), ("washing_machine", "pralka"), ("vacuum_cleaner", "odkurzacz"),
    ("clock_alarm", "budzik"), ("clock_tick", "tykanie zegara"), ("glass_breaking", "tłuczenie szkła"),
    ("helicopter", "helikopter"), ("chainsaw", "piła łańcuchowa"), ("siren", "syrena"), ("car_horn", "klakson"),
    ("engine", "silnik"), ("train", "pociąg"), ("church_bells", "dzwony kościelne"), ("airplane", "samolot"),
    ("fireworks", "fajerwerki"), ("hand_saw", "piła ręczna"),
]


# ---------- Modele i przetwarzanie (modele wczytywane raz, dzięki cache) ----------

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn, _ = load_model(CNN_CKPT, device)
    gru, _ = load_model(GRU_CKPT, device)
    return cnn, gru, SpecNet(cnn).eval(), device


def read_audio(data):
    """Bajty pliku -> sygnał mono (numpy) i częstotliwość próbkowania."""
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def prepare(x, sr, start_s):
    """Fragment od start_s: 16 kHz, dokładnie 5 s, normalizacja amplitudy (jak w treningu).
    Krótsze nagranie dopełniamy cichym szumem (ok. -50 dBFS), a nie cyfrową ciszą: XAI pokazało,
    że cyfrowa cisza może wpływać na decyzje CNN, a szum tła jest naturalny dla nagrań z mikrofonu."""
    segment = x[int(start_s * sr):]
    real_len = min(int(round(len(segment) * SR / sr)), N_SAMPLES)     # długość właściwego nagrania po 16 kHz
    wave = peak_normalize(to_16k(segment, sr))
    if real_len < N_SAMPLES:
        gen = torch.Generator().manual_seed(0)                          # stały szum: ten sam wynik przy każdym odświeżeniu
        wave[real_len:] = torch.randn(N_SAMPLES - real_len, generator=gen) * NOISE_STD
    return wave


def predict(model, wave, device):
    with torch.no_grad():
        t0 = time.perf_counter()
        probs = torch.softmax(model(wave.view(1, 1, -1).to(device)), dim=1)[0].cpu().numpy()
    return probs, 1000 * (time.perf_counter() - t0)


def gradcam_figure(cnn, specnet, wave, cls, device):
    with torch.no_grad():
        spec = cnn.frontend(wave.view(1, 1, -1).to(device))
    with GradCAM(model=specnet, target_layers=[specnet.blocks[3][2]]) as cam:
        heat = cam(input_tensor=spec, targets=[ClassifierOutputTarget(int(cls))])[0]
    fig, ax = plt.subplots(figsize=(8, 2.7), facecolor="white")
    ax.imshow(spec[0, 0].cpu().numpy(), origin="lower", aspect="auto", extent=[0, 5, 0, N_MELS], cmap="gray")
    ax.imshow(heat, origin="lower", aspect="auto", extent=[0, 5, 0, N_MELS], cmap="jet", alpha=0.45)
    ax.set_title(f"Spektrogram + Grad-CAM: co zdecydowało o „{CLASSES[cls][1]}” (czerwone = ważne)",
                 loc="left", fontsize=9)
    ax.set_xlabel("czas [s]", fontsize=8)
    ax.set_ylabel("pasmo mel", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def ig_figure(gru, wave, cls, device):
    x = wave.view(1, 1, -1).to(device)
    with torch.backends.cudnn.flags(enabled=False):          # GRU w cuDNN nie liczy gradientów w trybie eval
        attr = IntegratedGradients(gru).attribute(x, baselines=torch.zeros_like(x), target=int(cls),
                                                  n_steps=32, internal_batch_size=8)
    prof = np.convolve(frame_profile(attr[0, 0].detach().cpu().numpy()), np.ones(5) / 5, mode="same")
    prof = prof / (prof.max() + 1e-12)
    fig, ax = plt.subplots(figsize=(8, 2.7), facecolor="white")
    ax.plot(np.arange(len(wave)) / SR, wave.numpy(), color="#b8b7b3", linewidth=0.4, label="sygnał")
    ax.fill_between((np.arange(N_FRAMES) + 0.5) * HOP / SR, 0, prof, color="#eb6834", alpha=0.6,
                    label="ważność (Integrated Gradients)")
    ax.set_xlim(0, 5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("czas [s]", fontsize=8)
    ax.set_title(f"Które chwile zdecydowały o „{CLASSES[cls][1]}”", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.tick_params(labelsize=7)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def show_result(title, subtitle, probs, ms):
    """Kompaktowa karta wyniku: 3 najbardziej prawdopodobne klasy z paskami."""
    top = np.argsort(-probs)[:3]
    rows = "".join(
        f'<div class="row{" first" if r == 0 else ""}"><span>{CLASSES[c][1]}</span>'
        f'<span class="pct">{100 * probs[c]:.0f}%</span></div>'
        f'<div class="bar"><div style="width:{100 * probs[c]:.1f}%"></div></div>'
        for r, c in enumerate(top))
    warn = ('<div class="warn">Model nie jest pewny: dźwięk może nie należeć do żadnej z 50 klas.</div>'
            if probs[top[0]] < LOW_CONFIDENCE else "")
    st.markdown(f'<div class="card"><div class="ct">{title} <span class="cs">{subtitle}</span></div>'
                f'{rows}{warn}<div class="cs">czas predykcji: {ms:.1f} ms</div></div>', unsafe_allow_html=True)
    return int(top[0])


# ---------- Interfejs ----------
# Szeroki ekran: lewa kolumna = wejście, prawa = wyniki i XAI (wszystko mieści się bez przewijania na Full HD).
# Wąski ekran: Streamlit sam układa kolumny jedna pod drugą.

GROUPS = [("🐾", "Zwierzęta"), ("🌿", "Natura i woda"), ("🧑", "Ludzie"), ("🏠", "Dom"), ("🏙️", "Miasto")]

STYLE = """
<style>
.block-container, [data-testid="stMainBlockContainer"] {
    width: 100% !important; max-width: 1500px !important; box-sizing: border-box;
    margin-left: auto !important; margin-right: auto !important;
    padding: 4rem 2rem 1rem 2rem !important;}
h1 {padding-top: 0 !important; font-size: 1.9rem !important;}
.tiles {display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.2rem 0 0.8rem 0;}
.tile {flex: 1 1 110px; padding: 0.4rem 0.7rem; border-radius: 0.6rem;
       border: 1px solid rgba(128,128,128,0.25); background: rgba(128,128,128,0.08);}
.tile .v {font-size: 1.05rem; font-weight: 700;}
.tile .l {font-size: 0.72rem; opacity: 0.75;}
.card {padding: 0.7rem 0.9rem; border-radius: 0.6rem; border: 1px solid rgba(128,128,128,0.3);}
.card .ct {font-weight: 700; font-size: 1.05rem; margin-bottom: 0.4rem;}
.cs {font-size: 0.72rem; opacity: 0.7; font-weight: 400;}
.card .row {display: flex; justify-content: space-between; font-size: 0.88rem; margin-top: 0.3rem;}
.card .row.first {font-weight: 700; font-size: 0.98rem;}
.card .bar {height: 6px; border-radius: 3px; background: rgba(128,128,128,0.2); margin: 0.15rem 0 0.2rem 0;}
.card .bar div {height: 100%; border-radius: 3px; background: #2a78d6;}
.card .warn {font-size: 0.78rem; margin: 0.4rem 0; padding: 0.3rem 0.5rem; border-radius: 0.4rem;
             background: rgba(237,161,0,0.18);}
.cls {font-size: 0.85rem; line-height: 1.6; columns: 2;}
</style>
"""

TILES = [("73,4%", "CNN: dokładność"), ("58,3%", "GRU: dokładność"), ("50", "klas dźwięków"), ("5 s", "fragment nagrania")]

st.set_page_config(page_title="Rozpoznawanie dźwięków otoczenia", page_icon="🔊", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(STYLE, unsafe_allow_html=True)

left, right = st.columns([2, 3], gap="large")

# ----- Lewa kolumna: opis, kafelki, wejście, lista klas -----
wave, error, data = None, None, None
with left:
    st.title("🔊 Rozpoznawanie dźwięków otoczenia")
    st.markdown('<div class="tiles">' + "".join(
        f'<div class="tile"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in TILES) + "</div>",
        unsafe_allow_html=True)

    tab_file, tab_mic = st.tabs(["📁 Wgraj plik", "🎙️ Nagraj mikrofonem"])
    with tab_file:
        uploaded = st.file_uploader("Plik audio", type=["wav", "flac", "ogg", "mp3"], label_visibility="collapsed")
    with tab_mic:
        recorded = st.audio_input("Nagraj dźwięk (najlepiej ok. 5 s)")

    source = recorded if recorded is not None else uploaded
    if source is not None:
        data = source.getvalue()
        try:
            x, sr = read_audio(data)
            duration = len(x) / sr
            st.audio(data)
            start = 0.0
            if duration > 5:
                start = st.slider("Początek analizowanego fragmentu 5 s [s]", 0.0,
                                  float(round(duration - 5, 1)), 0.0, 0.1)
            elif duration < 5:
                st.caption(f"Nagranie trwa {duration:.1f} s, więc zostanie dopełnione cichym szumem do 5 s.")
            wave = prepare(x, sr, start)
            if wave.abs().max() < 1e-4:
                wave, error = None, "Nagranie jest zupełnie ciche."
        except Exception as err:
            error = f"Nie udało się odczytać pliku: {err}"

    with st.expander("Jakie dźwięki rozpoznaje model? (50 klas)", expanded=True):
        for tab, (g, (icon, name)) in zip(st.tabs([f"{i} {n}" for i, n in GROUPS]), enumerate(GROUPS)):
            tab.markdown('<div class="cls">' + "<br>".join(pl for _, pl in CLASSES[10 * g:10 * g + 10]) + "</div>",
                         unsafe_allow_html=True)
        st.caption("Model nie rozpoznaje mowy ani muzyki.")

# ----- Prawa kolumna: wyniki i XAI -----
with right:
    if error:
        st.error(error)
    elif wave is None:
        st.info("⬅️ Wgraj plik albo nagraj dźwięk. Wyniki obu modeli i wyjaśnienia pojawią się tutaj.")
    else:
        cnn, gru, specnet, device = load_models()
        p_cnn, ms_cnn = predict(cnn, wave, device)
        p_gru, ms_gru = predict(gru, wave, device)

        col_cnn, col_gru = st.columns(2)
        with col_cnn:
            c_cnn = show_result("CNN", "spektrogram + sieć konwolucyjna", p_cnn, ms_cnn)
        with col_gru:
            c_gru = show_result("GRU", "surowy sygnał + sieć rekurencyjna", p_gru, ms_gru)

        if c_cnn == c_gru:
            st.success(f"Oba modele zgodnie: **{CLASSES[c_cnn][1]}**.")
        else:
            st.info(f"Modele się różnią: CNN mówi „{CLASSES[c_cnn][1]}”, GRU mówi „{CLASSES[c_gru][1]}”. "
                    "Bardziej wiarygodny jest zwykle CNN (wyższa dokładność).")

        # Nagłówek wyjaśnień z przełącznikiem w tym samym wierszu
        col_h, col_t = st.columns([3, 2], vertical_alignment="center")
        col_h.markdown("**Wyjaśnienia (XAI):** co zdecydowało o wyniku")
        show_xai = col_t.toggle("Pokaż", value=True, key="xai")
        if show_xai:
            with st.spinner("Liczę wyjaśnienia..."):
                tab_cam, tab_ig = st.tabs(["CNN: Grad-CAM", "GRU: Integrated Gradients"])
                with tab_cam:
                    fig = gradcam_figure(cnn, specnet, wave, c_cnn, device)
                    st.pyplot(fig)
                    plt.close(fig)
                with tab_ig:
                    fig = ig_figure(gru, wave, c_gru, device)
                    st.pyplot(fig)
                    plt.close(fig)
