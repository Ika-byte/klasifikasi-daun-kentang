import base64
import hashlib
import html as _html
import io
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_model.keras"
CONFIG_PATH = APP_DIR / "model_config.json"
CSS_PATH = APP_DIR / "style.css"

st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Kentang",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="auto",
)

# ---------------------------------------------------------------------------
# Konten per kelas
# ---------------------------------------------------------------------------
CLASS_META = {
    "early": {
        "color": "#b7791f", "soft": "#f8ecd3", "icon": "🍂",
        "status": "Terindikasi penyakit",
        "title": "Early blight (hawar daun awal)",
        "cause": "Disebabkan oleh jamur Alternaria solani",
        "desc": "Pola pada daun sesuai dengan kelas Early blight. Penyakit ini biasanya "
                "muncul lebih dulu pada daun tua dan dapat meluas bila tidak dikendalikan.",
        "ciri": [
            "Bercak cokelat tua dengan cincin berlapis seperti papan target",
            "Sering dikelilingi halo kuning di sekitar bercak",
            "Muncul lebih dulu di daun bagian bawah atau daun tua",
            "Daun menguning, mengering, lalu rontok",
        ],
        "langkah": [
            "Petik dan jauhkan daun yang bergejala dari kebun",
            "Atur jarak tanam agar sirkulasi udara baik",
            "Siram di pangkal tanaman, hindari membasahi daun",
            "Lakukan rotasi tanaman pada musim berikutnya",
            "Tanyakan pilihan fungisida yang tepat ke penyuluh pertanian setempat",
        ],
    },
    "late": {
        "color": "#8e3b46", "soft": "#f6e3e5", "icon": "🥀",
        "status": "Terindikasi penyakit",
        "title": "Late blight (hawar daun lambat)",
        "cause": "Disebabkan oleh Phytophthora infestans, organisme mirip jamur",
        "desc": "Pola pada daun sesuai dengan kelas Late blight. Penyakit ini dapat menyebar "
                "sangat cepat saat cuaca sejuk dan lembap, sehingga perlu ditangani segera.",
        "ciri": [
            "Bercak basah kehijauan hingga abu-abu, biasanya dari tepi atau ujung daun",
            "Bercak cepat melebar dan berubah cokelat kehitaman",
            "Lapisan putih halus di sisi bawah daun saat udara lembap",
            "Dapat menjalar ke batang dan umbi",
        ],
        "langkah": [
            "Segera pisahkan tanaman yang terserang berat, jangan dijadikan kompos",
            "Periksa tanaman di sekitarnya setiap hari selama cuaca lembap",
            "Perbaiki drainase dan hindari daun basah terlalu lama",
            "Gunakan bibit sehat dan varietas yang lebih tahan bila tersedia",
            "Segera konsultasikan ke penyuluh pertanian untuk pengendalian yang sesuai",
        ],
    },
    "healthy": {
        "color": "#2e7d4f", "soft": "#e1f1e5", "icon": "🌿",
        "status": "Tampak sehat",
        "title": "Healthy (daun sehat)",
        "cause": "Tidak ada pola penyakit yang dikenali model",
        "desc": "Citra daun diprediksi termasuk kelas Healthy. Tidak ditemukan pola bercak "
                "yang mirip kedua kelas penyakit pada foto ini.",
        "ciri": [
            "Warna hijau merata tanpa bercak atau bercak berhalo",
            "Permukaan daun tidak berlendir dan tidak mengerut",
            "Tepi daun utuh, tidak menghitam",
        ],
        "langkah": [
            "Tetap pantau tanaman secara rutin, terutama saat musim hujan",
            "Jaga kebersihan kebun dan buang sisa tanaman yang membusuk",
            "Pertahankan pengairan dan pemupukan yang seimbang",
        ],
    },
    "other": {
        "color": "#4b6a8a", "soft": "#e3ecf5", "icon": "🔎",
        "status": "Hasil model",
        "title": "",
        "cause": "",
        "desc": "Kelas hasil prediksi model.",
        "ciri": [],
        "langkah": [],
    },
}


def class_key(name: str) -> str:
    n = re.sub(r"[^a-z]+", " ", str(name).lower())
    if "early" in n:
        return "early"
    if "late" in n:
        return "late"
    if "health" in n:
        return "healthy"
    return "other"


def meta_for(name: str) -> dict:
    return CLASS_META[class_key(name)]


# ---------------------------------------------------------------------------
# Model dan preprocessing (logika asli dipertahankan)
# ---------------------------------------------------------------------------
@st.cache_data
def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"File konfigurasi tidak ditemukan: {CONFIG_PATH.name}. "
            "Letakkan model_config.json di folder yang sama dengan app.py."
        )
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH.name}. "
            "Letakkan best_model.keras di folder yang sama dengan app.py."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(pil_image, config):
    """Mengembalikan (hasil resize, hasil akhir setelah CLAHE opsional) sebagai RGB uint8."""
    size = int(config.get("img_size", 224))
    img = np.array(pil_image.convert("RGB"))
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    final = resized.copy()
    if bool(config.get("use_clahe", False)):
        lab = cv2.cvtColor(final, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        final = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return resized, final


def preprocess_image(pil_image, config):
    """Meniru preprocessing notebook: RGB, resize, CLAHE opsional."""
    _, final = prepare_image(pil_image, config)
    # Notebook memasukkan citra RGB dengan rentang 0-255.
    return np.expand_dims(final.astype(np.float32), axis=0)


# ---------------------------------------------------------------------------
# Helper tampilan
# ---------------------------------------------------------------------------
def html(s: str):
    st.markdown(re.sub(r"\s*\n\s*", " ", s.strip()), unsafe_allow_html=True)


def esc(s) -> str:
    return _html.escape(str(s))


def data_uri(arr_or_img, max_side=900, quality=88) -> str:
    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


LEAF_ICON = (
    '<svg viewBox="0 0 100 100"><path d="M50 4C20 24 12 56 30 82c8 11 17 15 20 15s12-4 20-15c18-26 10-58-20-78z" '
    'fill="currentColor"/><path d="M50 14V96M50 40L34 28M50 54L30 42M50 68L34 58M50 40l16-12M50 54l20-12M50 68l16-10" '
    'stroke="rgba(15,61,46,.55)" stroke-width="2.2" fill="none" stroke-linecap="round"/></svg>'
)

HERO_ART = """
<svg viewBox="0 0 400 480" aria-hidden="true">
  <defs>
    <linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7fc47a"/><stop offset="1" stop-color="#1f7a4a"/></linearGradient>
    <linearGradient id="bm" x1="0" x2="1"><stop offset="0" stop-color="#d7f58c" stop-opacity="0"/><stop offset=".5" stop-color="#e9ffb0"/><stop offset="1" stop-color="#d7f58c" stop-opacity="0"/></linearGradient>
  </defs>
  <g class="leaf-sway">
    <path d="M200 20C80 90 40 230 110 340C150 400 190 430 200 440C210 430 250 400 290 340C360 230 320 90 200 20Z" fill="url(#lg)" opacity=".96"/>
    <path d="M200 440V478" stroke="#2f7d52" stroke-width="7" stroke-linecap="round"/>
    <g stroke="rgba(10,50,35,.38)" stroke-width="3" fill="none" stroke-linecap="round">
      <path d="M200 36V440"/>
      <path d="M200 110C165 100 140 85 120 70M200 160C160 150 125 135 98 115M200 215C155 208 115 192 84 168M200 270C160 266 125 252 100 232M200 325C170 322 142 312 124 298"/>
      <path d="M200 110C235 100 260 85 280 70M200 160C240 150 275 135 302 115M200 215C245 208 285 192 316 168M200 270C240 266 275 252 300 232M200 325C230 322 258 312 276 298"/>
    </g>
    <g>
      <circle cx="148" cy="200" r="24" fill="#5b3a1c" opacity=".86"/>
      <circle cx="148" cy="200" r="15" fill="none" stroke="#c9944a" stroke-width="2.5" opacity=".9"/>
      <circle cx="148" cy="200" r="7" fill="none" stroke="#c9944a" stroke-width="2.5" opacity=".9"/>
      <circle cx="148" cy="200" r="34" fill="none" stroke="#e8d36a" stroke-width="5" opacity=".38"/>
      <ellipse cx="256" cy="292" rx="22" ry="17" fill="#3f4a2c" opacity=".75"/>
    </g>
    <g class="mark" fill="none" stroke="#e4f7a8" stroke-width="3.4" stroke-linecap="round">
      <path d="M104 168v-18h18M192 168v-18h-18M104 232v18h18M192 232v18h-18" transform="translate(0 0)"/>
    </g>
    <g class="mark m2" fill="none" stroke="#e4f7a8" stroke-width="3.4" stroke-linecap="round">
      <path d="M226 262v-16h16M286 262v-16h-16M226 322v16h16M286 322v16h-16"/>
    </g>
  </g>
  <g class="beam"><rect x="60" y="0" width="280" height="4" rx="2" fill="url(#bm)"/><rect x="60" y="-26" width="280" height="26" fill="url(#bm)" opacity=".18"/></g>
  <text x="206" y="150" fill="#eaf8c4" font-size="14" font-family="Figtree,sans-serif" opacity=".92">bercak terdeteksi</text>
</svg>
"""


def render_hero(config):
    model = config.get("model", "Model CNN")
    size = int(config.get("img_size", 224))
    clahe = "CLAHE aktif" if config.get("use_clahe", False) else "Tanpa CLAHE"
    classes = config.get("class_names", ["Early blight", "Late blight", "Healthy"])
    chips = "".join(
        f'<span class="chip">{esc(c)}</span>'
        for c in [model, f"Input {size}×{size}", clahe, f"{len(classes)} kelas"]
    )
    html(
        f"""
        <div class="hero">
          <div class="hero-copy">
            <div class="hero-title">Periksa kesehatan daun kentang dari satu foto</div>
            <div class="hero-text">Unggah foto daun, lalu model mengenali apakah daun terkena
            Early blight, Late blight, atau masih sehat, lengkap dengan tingkat keyakinan dan saran perawatan.</div>
            <div>{chips}</div>
          </div>
          <div class="hero-art">{HERO_ART}</div>
        </div>
        """
    )


def section(title, sub=""):
    html(f'<div class="sec"><h3>{esc(title)}</h3>{f"<p>{esc(sub)}</p>" if sub else ""}</div>')


def scan_card(uri, caption, busy=False):
    cls = "scan busy" if busy else "scan"
    return (
        f'<div class="{cls}"><img src="{uri}" alt="Foto daun"/>'
        '<i class="br tl"></i><i class="br tr"></i><i class="br bl"></i><i class="br brr"></i>'
        f'<span class="cap">{esc(caption)}</span></div>'
    )


def render_result(res, config, show_pre, threshold):
    names, probs = res["names"], res["probs"]
    top = int(np.argmax(probs))
    name = names[top]
    m = meta_for(name)
    conf = float(probs[top]) * 100
    order = np.argsort(probs)[::-1]
    second = int(order[1]) if len(order) > 1 else None
    margin = (probs[top] - probs[second]) * 100 if second is not None else 100.0

    whole, dec = divmod(round(conf, 2), 1)
    whole = int(whole)
    dec_txt = f"{int(round(dec * 100)):02d}"
    off = 364.4 * (1 - min(max(conf, 0), 100) / 100)

    if conf >= 90:
        level = "Model sangat yakin dengan prediksi ini."
    elif conf >= threshold:
        level = "Model cukup yakin dengan prediksi ini."
    else:
        level = "Keyakinan model rendah. Pertimbangkan mengambil foto ulang."

    title = m["title"] or name
    extra = f"{m['cause']}." if (m["cause"] and class_key(name) != "healthy" and conf >= threshold) else ""
    kc = f"k-{class_key(name)}"
    html(
        f"""
        <style>.result .count{{--num:{whole}}}</style>
        <div class="result {kc}">
          <div class="res-main">
            <div class="ring">
              <svg viewBox="0 0 140 140"><circle class="rg-bg" cx="70" cy="70" r="58"/>
              <circle class="rg-fg" cx="70" cy="70" r="58" style="stroke-dashoffset:{off:.1f}"/></svg>
              <div class="rg-num"><div><span class="count"></span><span class="disp" style="font-size:1.3rem">.{dec_txt}%</span></div><small>keyakinan</small></div>
            </div>
            <div>
              <span class="badge">{m['icon']} {esc(m['status'])}</span>
              <div class="disp res-name">{esc(title)}</div>
              <p class="res-desc">{esc(m['desc'])}</p>
              <p class="res-level"><b>{esc(level)}</b> {esc(extra)}</p>
            </div>
          </div>
        </div>
        """
    )

    html(
        f"""
        <div class="metrics">
          <div class="metric"><span>Kelas terprediksi</span><b>{esc(name)}</b><small>skor tertinggi dari {len(names)} kelas</small></div>
          <div class="metric"><span>Tingkat keyakinan</span><b>{conf:.2f}%</b><small>ambang peringatan {threshold}%</small></div>
          <div class="metric"><span>Selisih dengan kelas kedua</span><b>{margin:.1f} poin</b><small>{esc(names[second]) if second is not None else '-'}</small></div>
          <div class="metric"><span>Waktu prediksi</span><b>{res['ms']:.0f} ms</b><small>termasuk preprocessing</small></div>
        </div>
        """
    )

    if conf < threshold:
        html(
            f'<div class="note warn"><b>Keyakinan di bawah {threshold}%.</b> Coba foto ulang dengan cahaya '
            "alami yang merata, fokus pada satu daun, dan latar yang sederhana.</div>"
        )

    rows = ""
    for rank, i in enumerate(order):
        p = float(probs[i]) * 100
        rows += (
            f'<div class="prob k-{class_key(names[i])}">'
            f'<div class="prob-h"><i></i><span>{esc(names[i])}</span><em>{p:.2f}%</em></div>'
            f'<div class="track"><div class="fill" style="width:{max(p, 0.8):.2f}%;animation-delay:{0.15 + rank * 0.18:.2f}s"></div></div></div>'
        )
    html(f'<div class="panel"><h4>Probabilitas setiap kelas</h4>{rows}</div>')

    if m["ciri"]:
        li = lambda items: "".join(f"<li>{esc(x)}</li>" for x in items)
        html(
            f"""
            <div class="cols {kc}">
              <div class="list-card"><h4>Ciri yang biasa terlihat</h4><ul>{li(m['ciri'])}</ul></div>
              <div class="list-card"><h4>Langkah yang bisa dilakukan</h4><ul>{li(m['langkah'])}</ul></div>
            </div>
            """
        )

    if show_pre:
        size = int(config.get("img_size", 224))
        clahe_on = bool(config.get("use_clahe", False))
        second_fig = (
            f'<figure><img src="{res["uri_final"]}" alt="Setelah CLAHE"/><figcaption>Setelah CLAHE, ini yang dilihat model</figcaption></figure>'
            if clahe_on
            else ""
        )
        first_cap = f"Setelah diubah ke {size}×{size}" + ("" if clahe_on else ", ini yang dilihat model")
        html(
            f"""
            <div class="panel"><h4>Foto setelah diproses</h4>
              <div class="pre-grid" style="{'' if clahe_on else 'grid-template-columns:minmax(0,1fr)'}">
                <figure><img src="{res['uri_resized']}" alt="Hasil resize"/><figcaption>{first_cap}</figcaption></figure>
                {second_fig}
              </div>
            </div>
            """
        )

    html(
        '<div class="note"><b>Catatan:</b> hasil ini adalah prediksi model untuk foto yang diunggah, '
        "bukan diagnosis ahli pertanian. Untuk keputusan penanganan, konfirmasikan dengan penyuluh atau ahli setempat.</div>"
    )


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
if CSS_PATH.exists():
    html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")

try:
    config = load_config()
    config_error = None
except Exception as exc:  # noqa: BLE001
    config, config_error = {}, exc

class_names = config.get("class_names", ["Early blight", "Late blight", "Healthy"])

# ----- Sidebar -----
with st.sidebar:
    html(
        f"""
        <div class="brand"><div class="brand-ico">{LEAF_ICON}</div>
          <div><div class="brand-t disp">Ruang Periksa</div><div class="brand-s">Klasifikasi daun kentang</div></div></div>
        """
    )
    html('<div class="side-h">Pengaturan</div>')
    show_pre = st.toggle("Tampilkan foto setelah diproses", value=True)
    threshold = st.slider("Ambang peringatan keyakinan (%)", 50, 95, 70, 5)

    html('<div class="side-h">Warna kelas</div>')
    legend = "".join(
        f'<div class="k-{class_key(c)}"><i></i>{esc(c)}</div>' for c in class_names
    )
    html(f'<div class="legend">{legend}</div>')

    html('<div class="side-h">Informasi model</div>')
    size = int(config.get("img_size", 224))
    html(
        f"""
        <div class="mini-grid">
          <div class="mini"><b>{len(class_names)}</b><span>kelas</span></div>
          <div class="mini"><b>{size}×{size}</b><span>ukuran input</span></div>
          <div class="mini"><b>{'Aktif' if config.get('use_clahe', False) else 'Mati'}</b><span>CLAHE</span></div>
          <div class="mini"><b>{esc(config.get('scenario', '-'))}</b><span>skenario</span></div>
        </div>
        """
    )

render_hero(config)

if config_error is not None:
    st.error(f"Gagal memuat konfigurasi: {config_error}")
    st.info(
        "Pastikan best_model.keras dan model_config.json berada satu folder "
        "dengan app.py, lalu jalankan kembali aplikasi."
    )
    st.stop()

try:
    with st.spinner("Memuat model..."):
        model = load_model()
except Exception as exc:  # noqa: BLE001
    st.error(f"Gagal memuat model: {exc}")
    st.info(
        "Pastikan best_model.keras dan model_config.json berada satu folder "
        "dengan app.py, lalu jalankan kembali aplikasi."
    )
    st.stop()

tab_cls, tab_kenali, tab_kerja, tab_tentang = st.tabs(
    ["🔬 Klasifikasi", "🍂 Kenali penyakit", "⚙️ Cara kerja", "ℹ️ Tentang"]
)

# ----- Tab Klasifikasi -----
with tab_cls:
    section("Mulai dari satu foto daun", "Foto satu daun dari dekat dengan cahaya alami agar bercak terlihat jelas.")
    source = st.radio(
        "Sumber foto",
        ["📁 Unggah file", "📷 Ambil dari kamera"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if source.startswith("📁"):
        uploaded_file = st.file_uploader(
            "Pilih gambar daun kentang",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed",
        )
    else:
        uploaded_file = st.camera_input("Ambil foto daun", label_visibility="collapsed")

    if uploaded_file is None:
        html(
            f"""
            <div class="empty">
              <div class="empty-art">{LEAF_ICON}</div>
              <div>
                <h4>Belum ada foto daun</h4>
                <p>Pilih foto di atas. Tidak perlu diedit, aplikasi akan menyesuaikan ukurannya sendiri.</p>
                <div class="steps">
                  <div><b>1</b>Siapkan foto satu daun</div>
                  <div><b>2</b>Tekan Klasifikasikan</div>
                  <div><b>3</b>Baca hasil dan saran</div>
                </div>
              </div>
            </div>
            """
        )
    else:
        try:
            raw = uploaded_file.getvalue()
            pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
            file_key = hashlib.md5(raw).hexdigest()
            fname = getattr(uploaded_file, "name", None) or "foto-kamera.jpg"
            uri = data_uri(pil_image)

            go = st.session_state.pop("_go", False)
            left, right = st.columns([1.15, 1], gap="large")
            with left:
                card = st.empty()
                card.markdown(scan_card(uri, fname, busy=go), unsafe_allow_html=True)
            with right:
                w, h = pil_image.size
                html(
                    f"""
                    <div class="info">
                      <div class="row"><span>Nama file</span><b>{esc(fname)}</b></div>
                      <div class="row"><span>Resolusi</span><b>{w}×{h} piksel</b></div>
                      <div class="row"><span>Ukuran</span><b>{len(raw) / 1024:.0f} KB</b></div>
                      <div class="hint">Foto akan diubah ke {size}×{size} piksel
                      {'dan diperjelas kontrasnya dengan CLAHE ' if config.get('use_clahe', False) else ''}sebelum dianalisis.</div>
                    </div>
                    """
                )
                st.write("")
                st.button(
                    "Klasifikasikan gambar",
                    type="primary",
                    on_click=lambda: st.session_state.update(_go=True),
                )

            if go:
                with st.spinner("Model sedang menganalisis pola pada daun..."):
                    t0 = time.perf_counter()
                    x = preprocess_image(pil_image, config)
                    probabilities = model.predict(x, verbose=0)[0]
                    ms = (time.perf_counter() - t0) * 1000
                    resized, final = prepare_image(pil_image, config)
                st.session_state["result"] = {
                    "key": file_key,
                    "names": list(class_names),
                    "probs": np.asarray(probabilities, dtype=float),
                    "ms": ms,
                    "uri_resized": data_uri(resized, max_side=480),
                    "uri_final": data_uri(final, max_side=480),
                }
                card.markdown(scan_card(uri, fname, busy=False), unsafe_allow_html=True)

            res = st.session_state.get("result")
            if res and res["key"] == file_key:
                render_result(res, config, show_pre, threshold)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Gambar gagal diproses: {exc}")

# ----- Tab Kenali penyakit -----
with tab_kenali:
    section("Kenali ketiga kelas", "Ringkasan ciri dan langkah umum. Gunakan sebagai pengantar, bukan pengganti ahli.")
    cards = ""
    for key in ("early", "late", "healthy"):
        m = CLASS_META[key]
        li = lambda items: "".join(f"<li>{esc(x)}</li>" for x in items)
        cards += (
            f'<div class="dz k-{key}"><div class="ic">{m["icon"]}</div>'
            f'<h4>{esc(m["title"])}</h4><div class="sub">{esc(m["cause"])}</div>'
            f'<p>{esc(m["desc"])}</p><h5>Ciri</h5><ul>{li(m["ciri"])}</ul>'
            f'<h5>Langkah umum</h5><ul>{li(m["langkah"])}</ul></div>'
        )
    html(f'<div class="dz-grid">{cards}</div>')

# ----- Tab Cara kerja -----
with tab_kerja:
    section("Dari foto menjadi prediksi", "Lima tahap yang dijalankan setiap kali Anda menekan tombol Klasifikasikan.")
    clahe_txt = (
        "Kontras lokal pada kanal kecerahan (LAB) ditingkatkan dengan clipLimit 2.0 dan grid 8×8, "
        "supaya bercak lebih mudah dibedakan dari permukaan daun."
        if config.get("use_clahe", False)
        else "Tahap ini tidak digunakan pada model yang sedang dimuat."
    )
    html(
        f"""
        <div class="flow">
          <div data-n="1"><h4>Foto dibaca sebagai RGB</h4><p>Apa pun format aslinya (JPG, PNG, BMP), foto diubah ke tiga kanal warna merah, hijau, dan biru.</p></div>
          <div data-n="2"><h4>Ukuran disesuaikan</h4><p>Foto diubah menjadi {size}×{size} piksel dengan interpolasi INTER_AREA agar detail tidak rusak saat diperkecil.</p></div>
          <div data-n="3"><h4>Perbaikan kontras (CLAHE)</h4><p>{esc(clahe_txt)}</p></div>
          <div data-n="4"><h4>Model menghitung skor</h4><p>Model {esc(config.get('model', 'CNN'))} menerima piksel dengan rentang 0 sampai 255, sama seperti saat pelatihan di notebook.</p></div>
          <div data-n="5"><h4>Skor menjadi probabilitas</h4><p>Keluaran model dibaca sebagai probabilitas untuk {len(class_names)} kelas. Kelas dengan nilai tertinggi menjadi prediksi, dan nilainya ditampilkan sebagai tingkat keyakinan.</p></div>
        </div>
        """
    )

# ----- Tab Tentang -----
with tab_tentang:
    section("Tentang aplikasi")
    html(
        """
        <div class="about">
          <h4>Tujuan</h4>
          <p>Membantu mengenali tiga kondisi daun kentang, yaitu Early blight, Late blight, dan Healthy, dari foto yang diunggah.</p>
          <h4>Batasan yang perlu diketahui</h4>
          <p>Model hanya mengenali tiga kelas ini. Foto yang buram, gelap, memuat banyak daun sekaligus, atau menampilkan penyakit lain
          dapat menghasilkan prediksi yang kurang tepat. Hasilnya bukan diagnosis dan tidak menggantikan pemeriksaan oleh ahli pertanian.</p>
          <h4>Tips foto yang baik</h4>
          <p>Gunakan cahaya alami, fokus pada satu daun, isi sebagian besar bingkai dengan daun, dan hindari bayangan keras atau pantulan.</p>
        </div>
        """
    )
    st.write("")
    with st.expander("Lihat konfigurasi model (model_config.json)"):
        st.json(config)
