import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Linear Regression", page_icon="📈", layout="wide")

# ─────────────────────────────────────────────
# FUNGSI REGRESI LINEAR (LEAST SQUARES MANUAL)
# ─────────────────────────────────────────────
def fit(x, y):
    x_mean, y_mean = x.mean(), y.mean()
    slope     = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
    intercept = y_mean - slope * x_mean
    return slope, intercept

def pred(x, slope, intercept):
    return slope * x + intercept

def r2(y_true, y_hat):
    return 1 - np.sum((y_true - y_hat) ** 2) / np.sum((y_true - y_true.mean()) ** 2)

def rmse(y_true, y_hat):
    return np.sqrt(np.mean((y_true - y_hat) ** 2))

def mae(y_true, y_hat):
    return np.mean(np.abs(y_true - y_hat))

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load():
    train = pd.read_csv("train.csv").dropna()
    test  = pd.read_csv("test.csv").dropna()
    return train, test

train_df, test_df = load()

x_tr, y_tr = train_df["x"].values.astype(float), train_df["y"].values.astype(float)
x_te, y_te = test_df["x"].values.astype(float),  test_df["y"].values.astype(float)

slope, intercept = fit(x_tr, y_tr)

y_tr_hat = pred(x_tr, slope, intercept)
y_te_hat = pred(x_te, slope, intercept)

sign = "+" if intercept >= 0 else "-"

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Pengaturan")
    show_res  = st.checkbox("Tampilkan garis residual", value=False)
    pt_size   = st.slider("Ukuran titik", 10, 100, 40, 5)
    pt_alpha  = st.slider("Transparansi titik", 0.2, 1.0, 0.6, 0.05)

    st.divider()
    st.subheader("📋 Info Dataset")
    st.write(f"- Train : **{len(train_df)}** baris")
    st.write(f"- Test  : **{len(test_df)}** baris")

    st.divider()
    st.subheader("📐 Parameter Model")
    st.write(f"- Slope (β₁)     : `{slope:.6f}`")
    st.write(f"- Intercept (β₀) : `{intercept:.6f}`")

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("📈 Linear Regression")
st.caption("Komputasi Numerik · UDINUS Semester 7")

st.info(f"**Persamaan Regresi:** ŷ = {slope:.6f} · x  {sign}  {abs(intercept):.6f}")

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("R² Train",  f"{r2(y_tr, y_tr_hat):.4f}")
c2.metric("R² Test",   f"{r2(y_te, y_te_hat):.4f}")
c3.metric("RMSE Test", f"{rmse(y_te, y_te_hat):.4f}")
c4.metric("MAE Test",  f"{mae(y_te, y_te_hat):.4f}")

st.divider()

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Plot Utama", "📉 Residuals", "🗂️ Data", "🔮 Prediksi"])

# ══════════════════════════════════════════════
# TAB 1 — PLOT UTAMA
# ══════════════════════════════════════════════
with tab1:
    x_line = np.linspace(min(x_tr.min(), x_te.min()) - 2,
                         max(x_tr.max(), x_te.max()) + 2, 300)
    y_line = pred(x_line, slope, intercept)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(x_tr, y_tr, color="#1976D2", s=pt_size, alpha=pt_alpha,
               edgecolors="white", linewidths=0.3, label=f"Train (n={len(x_tr)})")
    ax.scatter(x_te, y_te, color="#FF8F00", s=pt_size, alpha=pt_alpha,
               edgecolors="white", linewidths=0.3, label=f"Test (n={len(x_te)})", marker="^")

    if show_res:
        for xi, yi, yhi in zip(x_tr, y_tr, y_tr_hat):
            ax.plot([xi, xi], [yi, yhi], color="#90CAF9", linewidth=0.6, alpha=0.6)
        for xi, yi, yhi in zip(x_te, y_te, y_te_hat):
            ax.plot([xi, xi], [yi, yhi], color="#FFCC80", linewidth=0.6, alpha=0.6)

    ax.plot(x_line, y_line, color="#E53935", linewidth=2.2, label="Garis Regresi")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Data Train & Test + Garis Regresi Linear")
    ax.legend()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    # Anotasi persamaan
    ax.text(0.03, 0.96,
            f"ŷ = {slope:.4f}x {sign} {abs(intercept):.4f}\nR²(train)={r2(y_tr,y_tr_hat):.4f}  R²(test)={r2(y_te,y_te_hat):.4f}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8, edgecolor="#cccccc"))

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ══════════════════════════════════════════════
# TAB 2 — RESIDUALS
# ══════════════════════════════════════════════
with tab2:
    res_tr = y_tr - y_tr_hat
    res_te = y_te - y_te_hat

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.scatter(x_tr, res_tr, color="#1976D2", s=30, alpha=0.6, label="Train")
    ax1.scatter(x_te, res_te, color="#FF8F00", s=30, alpha=0.6, label="Test", marker="^")
    ax1.axhline(0, color="#E53935", linewidth=1.5, linestyle="--")
    ax1.set_title("Residuals vs x")
    ax1.set_xlabel("x")
    ax1.set_ylabel("Residual (y − ŷ)")
    ax1.legend()
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    ax2.hist(res_tr, bins=30, color="#1976D2", alpha=0.65, label="Train", edgecolor="white", linewidth=0.4)
    ax2.hist(res_te, bins=20, color="#FF8F00", alpha=0.65, label="Test",  edgecolor="white", linewidth=0.4)
    ax2.axvline(0, color="#E53935", linewidth=1.5, linestyle="--")
    ax2.set_title("Distribusi Residuals")
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Frekuensi")
    ax2.legend()
    ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    st.subheader("Statistik Residual")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Train**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Mean", "Std Dev", "Min", "Max"],
            "Value" : [f"{res_tr.mean():.4f}", f"{res_tr.std():.4f}",
                       f"{res_tr.min():.4f}",  f"{res_tr.max():.4f}"]
        }), hide_index=True, use_container_width=True)
    with col2:
        st.write("**Test**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Mean", "Std Dev", "Min", "Max"],
            "Value" : [f"{res_te.mean():.4f}", f"{res_te.std():.4f}",
                       f"{res_te.min():.4f}",  f"{res_te.max():.4f}"]
        }), hide_index=True, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 3 — DATA TABLE
# ══════════════════════════════════════════════
with tab3:
    col_l, col_r = st.columns(2)
    with col_l:
        st.write(f"**Data Train** — {len(train_df)} baris")
        d = train_df.copy()
        d["ŷ (pred)"]  = np.round(y_tr_hat, 4)
        d["residual"]  = np.round(y_tr - y_tr_hat, 4)
        st.dataframe(d, use_container_width=True, height=400)
    with col_r:
        st.write(f"**Data Test** — {len(test_df)} baris")
        d = test_df.copy()
        d["ŷ (pred)"]  = np.round(y_te_hat, 4)
        d["residual"]  = np.round(y_te - y_te_hat, 4)
        st.dataframe(d, use_container_width=True, height=400)

# ══════════════════════════════════════════════
# TAB 4 — PREDIKSI BARU
# ══════════════════════════════════════════════
with tab4:
    st.subheader("🎯 Prediksi Tunggal")
    x_input = st.number_input("Masukkan nilai x:", value=50.0, step=0.5, format="%.2f")
    y_output = slope * x_input + intercept
    st.success(f"**ŷ = {y_output:.6f}**  (untuk x = {x_input:.2f})")
    st.caption(f"ŷ = {slope:.6f} × {x_input:.2f} {sign} {abs(intercept):.6f}")

    st.divider()
    st.subheader("📋 Prediksi Batch")
    raw_input = st.text_area(
        "Masukkan beberapa nilai x (pisahkan dengan koma atau baris baru):",
        placeholder="Contoh:\n10\n25.5\n50\n75\n100",
        height=120
    )

    if st.button("Prediksi"):
        try:
            vals = [float(v.strip())
                    for v in raw_input.replace(",", "\n").split("\n") if v.strip()]
            if not vals:
                st.warning("Masukkan minimal satu nilai x.")
            else:
                x_arr = np.array(vals)
                y_arr = pred(x_arr, slope, intercept)
                st.dataframe(
                    pd.DataFrame({"x (input)": x_arr, "ŷ (prediksi)": np.round(y_arr, 6)}),
                    hide_index=True, use_container_width=True
                )

                # Plot mini
                fig3, ax3 = plt.subplots(figsize=(10, 4))
                x_bg = np.linspace(
                    min(x_tr.min(), x_te.min(), x_arr.min()) - 3,
                    max(x_tr.max(), x_te.max(), x_arr.max()) + 3, 300
                )
                ax3.scatter(x_tr, y_tr, color="#1976D2", s=20, alpha=0.35, label="Train")
                ax3.scatter(x_te, y_te, color="#FF8F00", s=20, alpha=0.35, label="Test", marker="^")
                ax3.plot(x_bg, pred(x_bg, slope, intercept),
                         color="#E53935", linewidth=1.8, label="Garis Regresi")
                ax3.scatter(x_arr, y_arr, color="#2E7D32", s=110,
                            edgecolors="white", linewidths=0.8,
                            zorder=5, label="Prediksi Baru ★")
                for xi, yi in zip(x_arr, y_arr):
                    ax3.annotate(f"({xi:.1f}, {yi:.2f})",
                                 xy=(xi, yi), xytext=(0, 10),
                                 textcoords="offset points", ha="center",
                                 fontsize=8,
                                 bbox=dict(boxstyle="round,pad=0.3",
                                           facecolor="white", alpha=0.8,
                                           edgecolor="#cccccc"))
                ax3.set_title("Prediksi Baru pada Grafik")
                ax3.set_xlabel("x")
                ax3.set_ylabel("y")
                ax3.legend()
                ax3.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig3, use_container_width=True)
                plt.close(fig3)

        except ValueError:
            st.error("Format tidak valid. Masukkan angka saja.")

    st.divider()
    st.subheader("🎚️ Slider Eksplorasi")
    x_sl = st.slider("Nilai x:",
                      min_value=float(int(min(x_tr.min(), x_te.min())) - 5),
                      max_value=float(int(max(x_tr.max(), x_te.max())) + 5),
                      value=50.0, step=0.5)
    y_sl = slope * x_sl + intercept
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("x (input)",    f"{x_sl:.1f}")
    sc2.metric("ŷ (prediksi)", f"{y_sl:.4f}")
    sc3.metric("Slope × x",    f"{slope * x_sl:.4f}")
