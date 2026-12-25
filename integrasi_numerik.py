import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Kalkulator Integrasi Numerik",
    page_icon="∫",
    layout="wide"
)

st.title("Aplikasi Penyelesaian Integrasi Numerik")
st.markdown(
    """
    Aplikasi interaktif untuk menghitung hampiran **Integral Tentu**
    $I = \\int_a^b f(x)\\,dx$ menggunakan **Metode Pias** (Segiempat, Trapesium,
    Titik Tengah) dan **Metode Newton-Cotes** (Simpson 1/3 dan Simpson 3/8).
    """
)

# ==============================================================================
# FUNGSI-FUNGSI METODE INTEGRASI NUMERIK (FUNGSI EKSPLISIT)
# ==============================================================================
def kaidah_segiempat(f, a, b, n):
    """
    Menghitung integral dengan Kaidah Segiempat Gabungan (rata-rata batas kiri & kanan):
    I ≈ (h / 2) * (f_0 + 2 * sum(f_1..f_{n-1}) + f_n)
    """
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # Pola koefisien bobot: [1, 2, 2, ..., 2, 1]
    bobot = np.full(n + 1, 2.0)
    bobot[0] = 1.0
    bobot[-1] = 1.0

    hasil = (h / 2) * np.sum(bobot * y)
    tabel = pd.DataFrame({"r": np.arange(n + 1), "x_r": x, "f(x_r)": y, "Koefisien": bobot})
    return hasil, h, tabel


def kaidah_trapesium(f, a, b, n):
    """
    Menghitung integral dengan Kaidah Trapesium Gabungan:
    I ≈ (h / 2) * (f_0 + 2 * sum(f_1..f_{n-1}) + f_n)
    """
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # Pola koefisien bobot: [1, 2, 2, ..., 2, 1]
    bobot = np.full(n + 1, 2.0)
    bobot[0] = 1.0
    bobot[-1] = 1.0

    hasil = (h / 2) * np.sum(bobot * y)
    tabel = pd.DataFrame({"r": np.arange(n + 1), "x_r": x, "f(x_r)": y, "Koefisien": bobot})
    return hasil, h, tabel


def kaidah_titik_tengah(f, a, b, n):
    """
    Menghitung integral dengan Kaidah Titik Tengah Gabungan:
    I ≈ h * sum(f(a + (r + 0.5) * h)) untuk r = 0, 1, ..., n-1
    """
    h = (b - a) / n
    r = np.arange(n)
    x_mid = a + (r + 0.5) * h
    y_mid = f(x_mid)

    hasil = h * np.sum(y_mid)
    tabel = pd.DataFrame({
        "r": [f"{i + 0.5:.1f}" for i in r],
        "x_r (titik tengah)": x_mid,
        "f(x_r)": y_mid,
        "Koefisien": np.ones(n)
    })
    return hasil, h, tabel


def kaidah_simpson_1_3(f, a, b, n):
    """
    Menghitung integral dengan Kaidah Simpson 1/3 Gabungan:
    Syarat: n harus bilangan genap.
    I ≈ (h / 3) * (f_0 + 4*f_1 + 2*f_2 + 4*f_3 + ... + 4*f_{n-1} + f_n)
    """
    if n % 2 != 0:
        raise ValueError("Kaidah Simpson 1/3 mensyaratkan jumlah pias (n) harus GENAP.")

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # Pola koefisien bobot: [1, 4, 2, 4, ..., 4, 1]
    bobot = np.ones(n + 1)
    bobot[1:-1:2] = 4.0  # indeks ganjil
    bobot[2:-1:2] = 2.0  # indeks genap

    hasil = (h / 3) * np.sum(bobot * y)
    tabel = pd.DataFrame({"r": np.arange(n + 1), "x_r": x, "f(x_r)": y, "Koefisien": bobot})
    return hasil, h, tabel


def kaidah_simpson_3_8(f, a, b, n):
    """
    Menghitung integral dengan Kaidah Simpson 3/8 Gabungan:
    Syarat: n harus kelipatan 3.
    I ≈ (3h / 8) * (f_0 + 3*f_1 + 3*f_2 + 2*f_3 + ... + f_n)
    """
    if n % 3 != 0:
        raise ValueError("Kaidah Simpson 3/8 mensyaratkan jumlah pias (n) harus KELIPATAN 3.")

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)

    # Pola koefisien bobot: [1, 3, 3, 2, 3, 3, 2, ..., 1]
    bobot = np.full(n + 1, 3.0)
    bobot[0] = 1.0
    bobot[-1] = 1.0
    bobot[3:-1:3] = 2.0

    hasil = (3 * h / 8) * np.sum(bobot * y)
    tabel = pd.DataFrame({"r": np.arange(n + 1), "x_r": x, "f(x_r)": y, "Koefisien": bobot})
    return hasil, h, tabel


# ==============================================================================
# FUNGSI BANTU: PARSING EKSPRESI & PLOT KURVA
# ==============================================================================
def parse_fungsi(expr_str):
    """Mengubah string ekspresi matematika menjadi fungsi Python (NumPy) dan ekspresi SymPy."""
    x_sym = sp.Symbol("x")
    # Ubah simbol umum agar kompatibel dengan sintaks SymPy
    expr_clean = expr_str.replace("^", "**")
    expr_sym = sp.sympify(expr_clean)
    f_num = sp.lambdify(x_sym, expr_sym, modules=["numpy"])

    def f_safe(val):
        """Memastikan output berupa array float berukuran sama meski fungsi konstan."""
        res = f_num(val)
        return np.broadcast_to(np.asarray(res, dtype=float), np.shape(val))

    return f_safe, expr_sym, x_sym


def buat_grafik_eksplisit(f, a, b, n, metode):
    """Menggambar kurva f(x) beserta ilustrasi area hampiran integrasi numerik."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x_halus = np.linspace(a, b, 400)
    y_halus = f(x_halus)

    # Plot kurva asli f(x)
    ax.plot(x_halus, y_halus, color="#1f77b4", linewidth=2, label="Kurva asli f(x)")
    ax.axhline(0, color="black", linewidth=0.8)

    # Plot area hampiran sesuai metode
    x_titik = np.linspace(a, b, n + 1)
    y_titik = f(x_titik)
    h = (b - a) / n

    if metode == "Kaidah Titik Tengah":
        x_mid = a + (np.arange(n) + 0.5) * h
        y_mid = f(x_mid)
        ax.bar(x_mid, y_mid, width=h, alpha=0.35, color="#ff7f0e", edgecolor="#d95f02", label="Pias Titik Tengah")
        ax.scatter(x_mid, y_mid, color="#d95f02", zorder=5)
    elif metode == "Kaidah Segiempat":
        # Menampilkan pias persegi panjang batas kiri sebagai ilustrasi
        ax.bar(x_titik[:-1], y_titik[:-1], width=h, align="edge", alpha=0.3, color="#2ca02c", edgecolor="#1b7837", label="Pias Segiempat (kiri)")
        ax.scatter(x_titik, y_titik, color="#1b7837", zorder=5)
    else:
        # Untuk Trapesium, Simpson 1/3, dan Simpson 3/8
        ax.fill_between(x_titik, 0, y_titik, alpha=0.3, color="#4e79a7", label=f"Hampiran {metode}")
        ax.plot(x_titik, y_titik, "--o", color="#e15759", markersize=5, label="Titik evaluasi")

    ax.set_title(f"Visualisasi {metode} (n = {n})")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    return fig


# ==============================================================================
# SIDEBAR: PEMILIHAN MODE & PARAMETER
# ==============================================================================
st.sidebar.header("Pengaturan Input")
mode_input = st.sidebar.radio(
    "Jenis Soal:",
    ["Fungsi Eksplisit f(x)", "Data Tabel (Fungsi Implisit)"]
)

# ==============================================================================
# MODE 1: FUNGSI EKSPLISIT f(x)
# ==============================================================================
if mode_input == "Fungsi Eksplisit f(x)":
    # Preset contoh soal langsung dari materi kuliah
    st.sidebar.subheader("Contoh Soal Materi")
    contoh = st.sidebar.selectbox(
        "Pilih contoh cepat:",
        [
            "Custom",
            "1/(1+x)  [0, 1], h=0.125 (n=8)",
            "exp(x)  [1.8, 3.4], h=0.2 (n=8)",
            "6*x^3 - x^2 + cos(x) - exp(x)  [0, 2]"
        ]
    )

    if contoh == "1/(1+x)  [0, 1], h=0.125 (n=8)":
        default_fx, default_a, default_b, default_n = "1/(1+x)", 0.0, 1.0, 8
    elif contoh == "exp(x)  [1.8, 3.4], h=0.2 (n=8)":
        default_fx, default_a, default_b, default_n = "exp(x)", 1.8, 3.4, 8
    elif contoh == "6*x^3 - x^2 + cos(x) - exp(x)  [0, 2]":
        default_fx, default_a, default_b, default_n = "6*x^3 - x^2 + cos(x) - exp(x)", 0.0, 2.0, 12
    else:
        default_fx, default_a, default_b, default_n = "1/(1+x)", 0.0, 1.0, 6

    col_in1, col_in2 = st.columns([2, 1])
    with col_in1:
        expr_input = st.text_input(
            "Masukkan fungsi f(x):",
            value=default_fx,
            help="Gunakan sintaks Python/SymPy, contoh: x^2, exp(x), sin(x), cos(x), log(x), sqrt(x)."
        )
    with col_in2:
        metode_pilihan = st.selectbox(
            "Metode Integrasi:",
            [
                "Kaidah Segiempat",
                "Kaidah Trapesium",
                "Kaidah Titik Tengah",
                "Kaidah Simpson 1/3",
                "Kaidah Simpson 3/8",
                "Bandingkan Semua Metode"
            ]
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        a = st.number_input("Batas bawah (a):", value=float(default_a), format="%.4f")
    with c2:
        b = st.number_input("Batas atas (b):", value=float(default_b), format="%.4f")
    with c3:
        tipe_step = st.radio("Parameter pias:", ["Jumlah pias (n)", "Lebar pias (h)"], horizontal=True)
    with c4:
        if tipe_step == "Jumlah pias (n)":
            n = int(st.number_input("Jumlah pias (n):", min_value=1, max_value=1000, value=int(default_n), step=1))
        else:
            h_input = st.number_input("Lebar pias (h):", min_value=0.0001, value=float((b - a) / default_n), format="%.4f")
            n = max(1, int(round((b - a) / h_input)))
            st.caption(f"→ Menghasilkan n = {n} pias")

    if st.button("Hitung Integral", type="primary"):
        if b <= a:
            st.error("Batas atas (b) harus lebih besar dari batas bawah (a).")
        else:
            try:
                f, expr_sym, x_sym = parse_fungsi(expr_input)

                # Hitung nilai sejati menggunakan SymPy sebagai pembanding galat
                try:
                    nilai_sejati = float(sp.integrate(expr_sym, (x_sym, a, b)).evalf())
                except Exception:
                    nilai_sejati = None

                st.divider()
                st.latex(rf"I = \int_{{{a}}}^{{{b}}} \left({sp.latex(expr_sym)}\right) dx")

                if metode_pilihan == "Bandingkan Semua Metode":
                    daftar_metode = [
                        ("Kaidah Segiempat", kaidah_segiempat),
                        ("Kaidah Trapesium", kaidah_trapesium),
                        ("Kaidah Titik Tengah", kaidah_titik_tengah),
                        ("Kaidah Simpson 1/3", kaidah_simpson_1_3),
                        ("Kaidah Simpson 3/8", kaidah_simpson_3_8),
                    ]
                    baris_hasil = []
                    for nama, fungsi_metode in daftar_metode:
                        try:
                            val, h_val, _ = fungsi_metode(f, a, b, n)
                            galat = (nilai_sejati - val) if nilai_sejati is not None else np.nan
                            baris_hasil.append({
                                "Metode": nama,
                                "h": round(h_val, 6),
                                "Nilai Hampiran (I')": f"{val:.8f}",
                                "Galat (E = I - I')": f"{galat:.8f}" if nilai_sejati is not None else "-",
                                "Keterangan": "Berhasil"
                            })
                        except ValueError as err:
                            baris_hasil.append({
                                "Metode": nama,
                                "h": "-",
                                "Nilai Hampiran (I')": "-",
                                "Galat (E = I - I')": "-",
                                "Keterangan": str(err)
                            })

                    if nilai_sejati is not None:
                        st.info(f"**Nilai Sejati (Analitik):** `{nilai_sejati:.8f}`")
                    st.dataframe(pd.DataFrame(baris_hasil), use_container_width=True, hide_index=True)

                else:
                    peta_fungsi = {
                        "Kaidah Segiempat": kaidah_segiempat,
                        "Kaidah Trapesium": kaidah_trapesium,
                        "Kaidah Titik Tengah": kaidah_titik_tengah,
                        "Kaidah Simpson 1/3": kaidah_simpson_1_3,
                        "Kaidah Simpson 3/8": kaidah_simpson_3_8,
                    }
                    hasil, h_val, tabel = peta_fungsi[metode_pilihan](f, a, b, n)

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Nilai Hampiran (I')", f"{hasil:.6f}")
                    m2.metric("Lebar Pias (h)", f"{h_val:.6f}")
                    if nilai_sejati is not None:
                        galat = nilai_sejati - hasil
                        m3.metric("Nilai Sejati (I)", f"{nilai_sejati:.6f}")
                        m4.metric("Galat (E = I - I')", f"{galat:.6f}")

                    # Grafik visualisasi dan tabel titik
                    col_g, col_t = st.columns([3, 2])
                    with col_g:
                        st.subheader("Grafik Hampiran Integral")
                        fig = buat_grafik_eksplisit(f, a, b, n, metode_pilihan)
                        st.pyplot(fig)
                    with col_t:
                        st.subheader("Tabel Titik Evaluasi")
                        st.dataframe(tabel, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

# ==============================================================================
# MODE 2: DATA TABEL / FUNGSI IMPLISIT
# ==============================================================================
else:
    st.subheader("Input Data Tabel Diskrit (x, f(x))")
    contoh_tabel = st.selectbox(
        "Pilih contoh tabel dari materi kuliah:",
        ["Contoh 1: Tabel 5 Titik (x: 0.00 - 1.00)", "Contoh 2: Fluks Panas Matahari (q)"]
    )

    if contoh_tabel == "Contoh 1: Tabel 5 Titik (x: 0.00 - 1.00)":
        df_awal = pd.DataFrame({
            "x": [0.00, 0.25, 0.50, 0.75, 1.00],
            "f(x)": [6.0, 7.5, 8.0, 9.0, 8.5]
        })
    else:
        df_awal = pd.DataFrame({
            "x": list(range(15)),
            "f(x)": [0.1, 1.62, 5.32, 6.29, 7.8, 8.81, 8.00, 8.57, 8.03, 7.04, 6.27, 5.56, 3.54, 1.0, 0.2]
        })

    st.caption("Anda dapat mengedit, menambah, atau menghapus baris pada tabel di bawah ini.")
    df_edit = st.data_editor(df_awal, num_rows="dynamic", use_container_width=True)

    metode_tabel = st.selectbox(
        "Pilih Metode untuk Data Tabel:",
        ["Kaidah Trapesium", "Kaidah Simpson 1/3", "Kaidah Simpson 3/8"]
    )

    if st.button("Hitung Integral dari Tabel", type="primary"):
        try:
            df_clean = df_edit.dropna().sort_values("x").reset_index(drop=True)
            x_arr = df_clean["x"].to_numpy(dtype=float)
            y_arr = df_clean["f(x)"].to_numpy(dtype=float)
            n = len(x_arr) - 1

            if n < 1:
                st.error("Minimal diperlukan 2 titik data untuk melakukan integrasi.")
            else:
                jarak = np.diff(x_arr)
                h_seragam = np.allclose(jarak, jarak[0], atol=1e-6)
                h = float(jarak[0])

                if metode_tabel == "Kaidah Trapesium":
                    # Menggunakan np.trapz agar tetap valid baik untuk h seragam maupun tidak seragam
                    hasil = float(np.trapezoid(y_arr, x_arr)) if hasattr(np, "trapezoid") else float(np.trapz(y_arr, x_arr))
                elif metode_tabel == "Kaidah Simpson 1/3":
                    if not h_seragam:
                        raise ValueError("Simpson 1/3 memerlukan jarak antar titik (h) yang seragam.")
                    if n % 2 != 0:
                        raise ValueError(f"Jumlah pias saat ini n = {n} (ganjil). Simpson 1/3 mensyaratkan n GENAP.")
                    bobot = np.ones(n + 1)
                    bobot[1:-1:2] = 4.0
                    bobot[2:-1:2] = 2.0
                    hasil = float((h / 3) * np.sum(bobot * y_arr))
                else:  # Simpson 3/8
                    if not h_seragam:
                        raise ValueError("Simpson 3/8 memerlukan jarak antar titik (h) yang seragam.")
                    if n % 3 != 0:
                        raise ValueError(f"Jumlah pias saat ini n = {n}. Simpson 3/8 mensyaratkan n KELIPATAN 3.")
                    bobot = np.full(n + 1, 3.0)
                    bobot[0] = 1.0
                    bobot[-1] = 1.0
                    bobot[3:-1:3] = 2.0
                    hasil = float((3 * h / 8) * np.sum(bobot * y_arr))

                c1, c2, c3 = st.columns(3)
                c1.metric("Nilai Integral Hampiran", f"{hasil:.6f}")
                c2.metric("Jumlah Pias (n)", n)
                c3.metric("Lebar Pias (h)", f"{h:.4f}" if h_seragam else "Tidak seragam")

                # Plot kurva data diskrit
                fig, ax = plt.subplots(figsize=(8, 3.8))
                ax.plot(x_arr, y_arr, "-o", color="#1f77b4", label="Data tabel f(x)")
                ax.fill_between(x_arr, 0, y_arr, alpha=0.25, color="#4e79a7", label="Area integrasi")
                ax.set_xlabel("x")
                ax.set_ylabel("f(x)")
                ax.set_title(f"Grafik Data Diskrit - {metode_tabel}")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                st.pyplot(fig)

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
