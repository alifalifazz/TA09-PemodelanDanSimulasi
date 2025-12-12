import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# MODEL SOLO W SEDERHANA
# dy/dt = s*y^alpha - lambda*y
# =========================================================
def model_solow(y, t, s, alpha, lam):
    return s * (y ** alpha) - lam * y


# =========================================================
# METODE EULER (MANUAL)
# =========================================================
def euler_method(func, y0, t_points, params):
    y_points = np.zeros(len(t_points))
    y_points[0] = y0

    h = t_points[1] - t_points[0]

    for i in range(len(t_points) - 1):
        slope = func(y_points[i], t_points[i], *params)
        y_points[i + 1] = y_points[i] + h * slope

    return y_points


# =========================================================
# LOAD DATA (FORMAT WORLD BANK)
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv("dataset/gdp_per_capita.csv")

    # Hapus kolom tidak perlu
    df = df.drop(columns=["Unnamed: 65"], errors="ignore")

    # Ubah dari wide ke long
    df_long = df.melt(
        id_vars=["Country Name", "Code"],
        var_name="Year",
        value_name="GDP_per_capita"
    )

    df_long["Year"] = df_long["Year"].astype(int)
    df_long["GDP_per_capita"] = pd.to_numeric(
        df_long["GDP_per_capita"], errors="coerce"
    )

    df_long = df_long.dropna()
    return df_long


df = load_data()

# =========================================================
# UI STREAMLIT
# =========================================================
st.title("Simulasi Pertumbuhan Ekonomi")
st.subheader("Model Solow Sederhana + Metode Euler")

st.write("""
Aplikasi ini mensimulasikan **pertumbuhan GDP per kapita** menggunakan  
**Model Solow sederhana** yang diselesaikan dengan **Metode Euler**.  

Parameter awal diambil dari hasil estimasi data riil.
""")

# =========================================================
# PILIH NEGARA
# =========================================================
country = st.selectbox(
    "Pilih Negara",
    sorted(df["Country Name"].unique()),
    index=sorted(df["Country Name"].unique()).index("Indonesia")
)

df_country = df[df["Country Name"] == country].sort_values("Year")

years = df_country["Year"].values
y_data = df_country["GDP_per_capita"].values / 1000.0  # ribu USD

# Initial condition (sesuai notebook)
y0 = y_data[0]
t_end = len(years) - 1


# =========================================================
# PARAMETER MODEL (HASIL ESTIMASI NOTEBOOK)
# =========================================================
# Dari .ipynb:
# s_est = 0.0844565
# lambda_est = 0.0035578
# alpha = 0.3

st.sidebar.header("Parameter Model & Euler")

st.sidebar.caption(
    "Nilai awal parameter berasal dari estimasi data riil (Notebook)"
)

s = st.sidebar.slider(
    "Saving Rate (s)",
    0.0, 0.2,
    0.084, 0.001
)

alpha = st.sidebar.slider(
    "Elastisitas (α)",
    0.1, 1.0,
    0.30, 0.05
)

lam = st.sidebar.slider(
    "Laju Penyusutan (λ)",
    0.0, 0.05,
    0.0036, 0.0005
)

h = st.sidebar.slider(
    "Step Size Euler (h)",
    0.05, 1.0,
    0.25, 0.05
)


# =========================================================
# SIMULASI EULER
# =========================================================
t_points = np.arange(0, t_end + h, h)

y_sim = euler_method(
    model_solow,
    y0,
    t_points,
    (s, alpha, lam)
)

# Interpolasi agar sejajar dengan data tahunan
y_sim_interp = np.interp(
    np.arange(len(years)),
    t_points,
    y_sim
)


# =========================================================
# METRIK ERROR (MSE)
# =========================================================
mse = np.mean((y_data - y_sim_interp) ** 2)


# =========================================================
# VISUALISASI
# =========================================================
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    years, y_data,
    "bo-", label="Data Riil (GDP per Kapita)"
)

ax.plot(
    years, y_sim_interp,
    "r--", label="Simulasi Euler (Solow)"
)

ax.set_xlabel("Tahun")
ax.set_ylabel("GDP per Kapita (ribu USD)")
ax.set_title(f"Pertumbuhan Ekonomi - {country}")
ax.legend()
ax.grid(True)

st.pyplot(fig)


# =========================================================
# OUTPUT ERROR
# =========================================================
st.subheader("Mean Squared Error (MSE)")
st.write(f"**{mse:.4f}**")
