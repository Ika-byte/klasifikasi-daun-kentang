import base64
import hashlib
import html as _html
import io
import json
import re
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_model.keras"
H5_MODEL_PATH = APP_DIR / "best_model.h5"
CONFIG_PATH = APP_DIR / "model_config.json"
CSS_PATH = APP_DIR / "style.css"

st.set_page_config(
    page_title="Klasifikasi Penyakit Daun Kentang",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded",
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

DEFAULT_CONFIG = {
    "model": "Model CNN",
    "img_size": 224,
    "use_clahe": False,
    "class_names": ["Early Blight", "Late Blight", "Healthy"],
    "scenario": "Default",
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
# Model dan konfigurasi (mendukung file lokal & unggahan dari sidebar)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_from_path(path_str: str):
    return tf.keras.models.load_model(path_str, compile=False)


@st.cache_resource
def load_model_from_bytes(file_bytes: bytes, suffix: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    return tf.keras.models.load_model(tmp_path, compile=False)


def prepare_image(pil_image, config):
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
    _, final = prepare_image(pil_image, config)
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
# Load CSS
# ---------------------------------------------------------------------------
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar: Pengaturan Model (sesuai desain forest green)
# ---------------------------------------------------------------------------
with st.sidebar:
    html(
        """
        <div class="brand">
          <div class="brand-ico">🥔</div>
          <div>
            <div class="brand-t disp">Ruang Periksa</div>
            <div class="brand-s">– Klasifikasi Daun Kentang</div>
          </div>
        </div>
        """
    )

    html('<div class="side-h">Pengaturan Model</div>')
    uploaded_model = st.file_uploader(
        "Unggah file model (.keras / .h5)",
        type=["keras", "h5"],
        key="model_uploader",
        help="Unggah file model Deep Learning berformat .keras atau .h5",
    )
    uploaded_config = st.file_uploader(
        "Unggah model_config.json (opsional)",
        type=["json"],
        key="config_uploader",
        help="Jika tidak diunggah, aplikasi akan memakai konfigurasi bawaan.",
    )

    html('<div class="side-h">Ambang Keyakinan</div>')
    show_pre = st.toggle("Tampilkan foto setelah diproses", value=True)
    threshold = st.slider("Ambang peringatan (%)", 50, 95, 70, 5)

# ---------------------------------------------------------------------------
# Resolusi Config & Model
# ---------------------------------------------------------------------------
config = DEFAULT_CONFIG.copy()
config_status = "Default"
if uploaded_config is not None:
    try:
        config.update(json.loads(uploaded_config.getvalue().decode("utf-8")))
        config_status = "Config Diunggah"
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Config tidak valid: {exc}")
elif CONFIG_PATH.exists():
    try:
        config.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        config_status = "Config Lokal"
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Config lokal rusak: {exc}")

model = None
model_error = None
model_source = None

if uploaded_model is not None:
    try:
        suffix = Path(uploaded_model.name).suffix or ".keras"
        with st.spinner("Memuat model yang diunggah..."):
            model = load_model_from_bytes(uploaded_model.getvalue(), suffix)
        model_source = uploaded_model.name
    except Exception as exc:  # noqa: BLE001
        model_error = str(exc)
elif MODEL_PATH.exists():
    try:
        with st.spinner("Memuat best_model.keras..."):
            model = load_model_from_path(str(MODEL_PATH))
        model_source = MODEL_PATH.name
    except Exception as exc:  # noqa: BLE001
        model_error = str(exc)
elif H5_MODEL_PATH.exists():
    try:
        with st.spinner("Memuat best_model.h5..."):
            model = load_model_from_path(str(H5_MODEL_PATH))
        model_source = H5_MODEL_PATH.name
    except Exception as exc:  # noqa: BLE001
        model_error = str(exc)

class_names = config.get("class_names", ["Early Blight", "Late Blight", "Healthy"])
size = int(config.get("img_size", 224))

# Status badges di bagian bawah sidebar
with st.sidebar:
    m_badge = f'<span class="pill ok">✓ Model Siap</span>' if model is not None else '<span class="pill wait">◷ Menunggu File</span>'
    c_badge = f'<span class="pill subtle">{esc(config_status)}</span>'
    html(f'<div class="pill-row">{m_badge}{c_badge}</div>')
    if model_source:
        html(f'<div class="side-file">Aktif: <b>{esc(model_source)}</b></div>')

# ---------------------------------------------------------------------------
# Header Utama
# ---------------------------------------------------------------------------
html(
    """
    <div class="page-head">
      <div class="page-title disp">🥔 Klasifikasi Penyakit Daun Kentang</div>
      <div class="page-sub">Aplikasi deteksi kondisi daun kentang (<b>Early Blight</b>, <b>Late Blight</b>, atau <b>Healthy</b>) menggunakan model Deep Learning.</div>
    </div>
    """
)

if model_error is not None:
    html(
        f"""
        <div class="alert-banner err">
          <div class="alert-body">
            <b>⚠️ Gagal memuat file model</b>
            <span>{esc(model_error)}</span>
          </div>
        </div>
        """
    )
elif model is None:
    html(
        """
        <div class="alert-banner">
          <div class="alert-body">
            <b>⚠️ File model (<code>best_model.keras</code> atau <code>.h5</code>) belum ditemukan.</b>
            <span>Salin file model ke folder proyek ini atau unggah melalui panel sebelah kiri.</span>
          </div>
        </div>
        """
    )

# ---------------------------------------------------------------------------
# Tabs Utama
# ---------------------------------------------------------------------------
tab_cls, tab_kenali, tab_kerja, tab_tentang = st.tabs(
    [" Klasifikasi", " Kenali Penyakit", " Cara Kerja", " Tentang"]
)

# ----- Tab Klasifikasi -----
with tab_cls:
    col_up, col_guide = st.columns([1.25, 1], gap="large")

    with col_up:
        source = st.radio(
            "Sumber foto",
            ["📁 Unggah File", "📷 Ambil dari Kamera"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if source.startswith("📁"):
            uploaded_file = st.file_uploader(
                "Pilih gambar daun kentang",
                type=["jpg", "jpeg", "png", "bmp"],
                key="leaf_uploader",
                label_visibility="collapsed",
            )
        else:
            uploaded_file = st.camera_input("Ambil foto daun", label_visibility="collapsed")

    with col_guide:
        html(
            """
            <div class="guide-card">
              <div class="guide-steps">
                <div class="g-step"><span>1</span><b>Siapkan foto</b><small>Satu daun jelas</small></div>
                <div class="g-arrow">›</div>
                <div class="g-step"><span>2</span><b>Klasifikasi</b><small>Tekan tombol</small></div>
                <div class="g-arrow">›</div>
                <div class="g-step"><span>3</span><b>Lihat hasil</b><small>&amp; saran rawat</small></div>
              </div>
              <div class="guide-examples">
                <div class="ge-title">Contoh Daun: Early Blight, Late Blight, Sehat</div>
                <div class="ge-row">
                  <div class="ge-item k-early"><span class="ge-dot"></span><b>Early Blight</b><small>Bercak cincin cokelat &amp; halo kuning</small></div>
                  <div class="ge-item k-late"><span class="ge-dot"></span><b>Late Blight</b><small>Bercak basah abu-abu / kehitaman</small></div>
                  <div class="ge-item k-healthy"><span class="ge-dot"></span><b>Sehat</b><small>Hijau merata tanpa bercak</small></div>
                </div>
              </div>
            </div>
            """
        )

    if uploaded_file is not None:
        try:
            raw = uploaded_file.getvalue()
            pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
            file_key = hashlib.md5(raw).hexdigest()
            fname = getattr(uploaded_file, "name", None) or "foto-kamera.jpg"
            uri = data_uri(pil_image)

            go = st.session_state.pop("_go", False)
            st.write("")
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
                btn_disabled = model is None
                st.button(
                    "Klasifikasikan gambar",
                    type="primary",
                    disabled=btn_disabled,
                    on_click=lambda: st.session_state.update(_go=True),
                )
                if btn_disabled:
                    st.caption("Unggah file model (`.keras` atau `.h5`) di panel kiri terlebih dahulu untuk mengaktifkan tombol ini.")

            if go and model is not None:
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

# ----- Tab Kenali Penyakit -----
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

# ----- Tab Cara Kerja -----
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