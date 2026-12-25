import ast                              # memeriksa isi rumus yang diketik
import numpy as np                      # perhitungan array/angka
import pandas as pd                     # membuat tabel
import matplotlib.pyplot as plt         # menggambar grafik
import streamlit as st                  # tampilan web
from scipy.integrate import quad        # nilai acuan untuk menghitung error

# Fungsi matematika yang boleh dipakai di rumus
FUNGSI = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
          "log": np.log, "sqrt": np.sqrt, "pi": np.pi, "e": np.e}

# Jenis operasi yang diizinkan (demi keamanan, perintah lain ditolak)
IZIN = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
        ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
        ast.USub, ast.UAdd)


def buat_fungsi(rumus):
    """Mengubah teks rumus, misal 'x**2', menjadi fungsi f(x)."""
    pohon = ast.parse(rumus, mode="eval")            # urai teks rumus
    for simpul in ast.walk(pohon):                   # periksa tiap bagian
        if not isinstance(simpul, IZIN):
            raise ValueError("operasi tidak diizinkan")
        if isinstance(simpul, ast.Name) and simpul.id != "x" and simpul.id not in FUNGSI:
            raise ValueError(f"nama '{simpul.id}' tidak dikenal")
        if isinstance(simpul, ast.Constant):
            simpul.value = float(simpul.value)       # semua angka jadi desimal
    kode = compile(pohon, "<rumus>", "eval")         # siapkan untuk dihitung

    def f(x):
        hasil = eval(kode, {"__builtins__": {}}, {**FUNGSI, "x": x})
        return hasil * np.ones_like(x)               # agar rumus konstan tetap jalan
    return f


def bobot(metode, n):
    """Menghasilkan koefisien tiap titik dan pengali h sesuai metode."""
    w = np.ones(n + 1)                  # titik awal dan akhir berbobot 1
    if metode == "Trapesium":
        w[1:-1] = 2                     # titik tengah berbobot 2
        return w, 1 / 2                 # pengali h/2
    if metode == "Simpson 1/3":
        w[1:-1] = 2                     # indeks genap berbobot 2
        w[1:-1:2] = 4                   # indeks ganjil berbobot 4
        return w, 1 / 3                 # pengali h/3
    w[1:-1] = 3                         # Simpson 3/8: umumnya berbobot 3
    w[3:-1:3] = 2                       # kelipatan 3 berbobot 2
    return w, 3 / 8                     # pengali 3h/8


# ---------- Tampilan aplikasi ----------
st.title("Aplikasi Integrasi Numerik")
st.write("Menghitung integral tentu dengan metode Trapesium dan Simpson.")

# Kotak isian (input dan parameter)
rumus = st.text_input("Fungsi f(x)", "x**2")
a = st.number_input("Batas bawah (a)", value=0.0)
b = st.number_input("Batas atas (b)", value=2.0)
n = st.number_input("Jumlah segmen (n)", min_value=1, max_value=10000, value=6)
metode = st.selectbox("Metode", ["Trapesium", "Simpson 1/3", "Simpson 3/8"])

if st.button("Hitung"):                                  # dijalankan saat diklik
    # Cek syarat setiap metode
    if a >= b:
        st.error("Batas bawah harus lebih kecil dari batas atas.")
    elif metode == "Simpson 1/3" and n % 2 != 0:
        st.error("Simpson 1/3 membutuhkan n genap.")
    elif metode == "Simpson 3/8" and n % 3 != 0:
        st.error("Simpson 3/8 membutuhkan n kelipatan 3.")
    else:
        try:
            f = buat_fungsi(rumus)
            h = (b - a) / n                              # lebar segmen
            x = np.linspace(a, b, n + 1)                 # titik-titik x
            y = f(x)                                     # nilai f(x)
            if not np.all(np.isfinite(y)):
                raise ValueError("f(x) tidak terdefinisi di sebagian interval")
            w, k = bobot(metode, n)
            hasil = k * h * np.sum(w * y)                # rumus integrasi
            acuan = quad(lambda t: float(f(t)), a, b)[0]  # pembanding

            st.success(f"Hasil integral ({metode}): {hasil:.6f}")
            st.write(f"Lebar segmen h = {h:.6f}")
            st.write(f"Nilai acuan (SciPy) = {acuan:.6f}")
            st.write(f"Error mutlak = {abs(acuan - hasil):.6f}")

            # Tabel perhitungan
            st.subheader("Tabel perhitungan")
            st.dataframe(pd.DataFrame({"i": range(n + 1), "x": x, "f(x)": y,
                                       "bobot": w, "bobot x f(x)": w * y}),
                         hide_index=True)

            # Grafik kurva dan titik yang dipakai
            st.subheader("Grafik")
            xg = np.linspace(a, b, 500)                  # titik rapat agar halus
            fig, ax = plt.subplots()
            ax.plot(xg, f(xg), label="f(x)")
            ax.fill_between(xg, f(xg), alpha=0.2)        # arsir luas daerah
            ax.plot(x, y, "o", label="titik segmen")
            ax.set_xlabel("x")
            ax.set_ylabel("f(x)")
            ax.legend()
            st.pyplot(fig)
        except Exception as salah:                       # rumus salah ketik, dll.
            st.error(f"Rumus tidak bisa dihitung: {salah}")
