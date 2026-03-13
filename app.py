import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Linear Regression · Komputasi Numerik",
    page_icon="📈",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}
.header-container { text-align:center; padding:2rem 1rem 1rem; margin-bottom:1rem; }
.header-title {
    font-size:2.8rem; font-weight:700;
    background: linear-gradient(90deg,#a78bfa,#38bdf8,#34d399);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text; margin:0; letter-spacing:-0.5px;
}
.header-subtitle { font-size:1rem; color:rgba(255,255,255,0.55); margin-top:0.4rem; }
.metric-grid {
    display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin-bottom:1.2rem;
}
.metric-box {
    background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12);
    border-radius:14px; padding:1.1rem 1rem; text-align:center;
    backdrop-filter:blur(8px); transition:transform 0.2s;
}
.metric-box:hover { transform:translateY(-2px); }
.metric-label {
    font-size:0.72rem; color:rgba(255,255,255,0.45);
    text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.4rem;
}
.metric-value { font-size:1.6rem; font-weight:700; color:#a78bfa; }
.metric-value.green { color:#34d399; }
.metric-value.blue  { color:#38bdf8; }
.metric-value.orange{ color:#fb923c; }
.pred-banner {
    background:linear-gradient(135deg,rgba(167,139,250,0.2),rgba(56,189,248,0.2));
    border:1px solid rgba(167,139,250,0.4); border-radius:16px;
    padding:1.5rem 2rem; text-align:center; margin-top:1rem;
}
.pred-banner h2 { font-size:2.2rem; font-weight:700; color:#a78bfa; margin:0; }
.pred-banner p  { color:rgba(255,255,255,0.55); font-size:0.9rem; margin-top:0.3rem; }
.equation-box {
    background:rgba(56,189,248,0.1); border:1px solid rgba(56,189,248,0.3);
    border-radius:12px; padding:0.9rem 1.4rem;
    font-family:'Courier New',monospace; font-size:1.05rem;
    color:#38bdf8; text-align:center; letter-spacing:0.03em;
}
.stButton > button {
    background:linear-gradient(135deg,#7c3aed,#2563eb);
    color:white !important; border:none !important; border-radius:12px !important;
    padding:0.65rem 2rem !important; font-size:0.95rem !important;
    font-weight:600 !important; width:100%;
    transition:opacity 0.2s, transform 0.2s !important;
}
.stButton > button:hover { opacity:0.88; transform:translateY(-1px); }
section[data-testid="stSidebar"] {
    background:rgba(15,12,41,0.9) !important;
    border-right:1px solid rgba(255,255,255,0.08) !important;
}
h1,h2,h3 { color:white !important; }
.stTabs [data-baseweb="tab-list"] {
    background:rgba(255,255,255,0.04) !important;
    border-radius:12px !important; gap:4px !important; padding:4px !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius:9px !important; color:rgba(255,255,255,0.55) !important; font-weight:500 !important;
}
.stTabs [aria-selected="true"] {
    background:rgba(124,58,237,0.4) !important; color:white !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS: LINEAR REGRESSION (LEAST SQUARES)
# ─────────────────────────────────────────────
def fit_linear_regression(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    slope     = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
    intercept = y_mean - slope * x_mean
    return slope, intercept

def predict(x, slope, intercept):
    return slope * x + intercept

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot

def rmse_fn(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae_fn(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def style_ax(ax, title=""):
    """Apply dark theme styling to a matplotlib axis."""
    if title:
        ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors="#aaaaaa", labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#2a2a4a")
    ax.grid(True, color="#1e1e3a", linestyle="--", linewidth=0.7)
    ax.set_facecolor("#16143b")


# ─────────────────────────────────────────────
# LOAD DATA  (drop rows with NaN)
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    train = pd.read_csv("train.csv").dropna()
    test  = pd.read_csv("test.csv").dropna()
    return train, test

train_df, test_df = load_data()

x_train = train_df["x"].values.astype(float)
y_train = train_df["y"].values.astype(float)
x_test  = test_df["x"].values.astype(float)
y_test  = test_df["y"].values.astype(float)

# Fit on TRAIN data
slope, intercept = fit_linear_regression(x_train, y_train)

y_train_pred = predict(x_train, slope, intercept)
y_test_pred  = predict(x_test,  slope, intercept)

r2_train  = r_squared(y_train, y_train_pred)
r2_test   = r_squared(y_test,  y_test_pred)
rmse_test = rmse_fn(y_test, y_test_pred)
mae_test  = mae_fn(y_test, y_test_pred)

sign = "+" if intercept >= 0 else "-"
abs_intercept = abs(intercept)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 0.5rem">
        <div style="font-size:2.4rem">📈</div>
        <div style="font-size:1.1rem;font-weight:700;color:white;margin-top:0.3rem">Linear Regression</div>
        <div style="font-size:0.78rem;color:rgba(255,255,255,0.45);margin-top:0.2rem">Komputasi Numerik · UDINUS</div>
    </div>
    <hr style="border-color:rgba(255,255,255,0.1);margin:1rem 0">
    """, unsafe_allow_html=True)

    st.markdown("**📂 Dataset Info**")
    st.markdown(f"""
    <div style="color:rgba(255,255,255,0.6);font-size:0.85rem;line-height:1.9">
        🟣 Train samples : <b style="color:#a78bfa">{len(train_df)}</b><br>
        🔵 Test samples  : <b style="color:#38bdf8">{len(test_df)}</b><br>
        📌 Feature &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: <b style="color:white">x</b><br>
        🎯 Target &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: <b style="color:white">y</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.1);margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("**⚙️ Model Parameters**")
    st.markdown(f"""
    <div style="color:rgba(255,255,255,0.6);font-size:0.85rem;line-height:1.9">
        β₀ (Intercept) : <b style="color:#34d399">{intercept:.6f}</b><br>
        β₁ (Slope) &nbsp;&nbsp;&nbsp;&nbsp;: <b style="color:#34d399">{slope:.6f}</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.1);margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("**🎨 Plot Options**")
    show_residual_lines = st.checkbox("Tampilkan garis residual", value=False)
    point_size  = st.slider("Ukuran titik", 20, 120, 50, 5)
    alpha_pts   = st.slider("Transparansi titik", 0.2, 1.0, 0.65, 0.05)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <h1 class="header-title">📈 Linear Regression Dashboard</h1>
    <p class="header-subtitle">Model dilatih dari train data · dievaluasi pada test data · prediksi nilai baru</p>
</div>
""", unsafe_allow_html=True)

# Equation
st.markdown(f"""
<div class="equation-box">
    ŷ &nbsp;=&nbsp; {slope:.6f} · x &nbsp;{sign}&nbsp; {abs_intercept:.6f}
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# Metrics
st.markdown(f"""
<div class="metric-grid">
    <div class="metric-box">
        <div class="metric-label">R² Train</div>
        <div class="metric-value">{r2_train:.4f}</div>
    </div>
    <div class="metric-box">
        <div class="metric-label">R² Test</div>
        <div class="metric-value green">{r2_test:.4f}</div>
    </div>
    <div class="metric-box">
        <div class="metric-label">RMSE Test</div>
        <div class="metric-value blue">{rmse_test:.4f}</div>
    </div>
    <div class="metric-box">
        <div class="metric-label">MAE Test</div>
        <div class="metric-value orange">{mae_test:.4f}</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_plot, tab_resid, tab_data, tab_pred = st.tabs([
    "📊 Visualisasi Utama", "📉 Residuals", "🗂️ Data Table", "🔮 Prediksi Baru"
])

# ══════════════════════════════════════════════
# TAB 1  —  MAIN PLOT
# ══════════════════════════════════════════════
with tab_plot:
    fig, ax = plt.subplots(figsize=(14, 7), facecolor="#0f0c29")
    style_ax(ax, "Train & Test Data + Garis Regresi Linear")

    x_line = np.linspace(
        min(x_train.min(), x_test.min()) - 2,
        max(x_train.max(), x_test.max()) + 2, 300
    )
    y_line = predict(x_line, slope, intercept)

    # Scatter
    ax.scatter(x_train, y_train, color="#a78bfa", s=point_size, alpha=alpha_pts,
               edgecolors="white", linewidths=0.4, zorder=3, label=f"Train (n={len(x_train)})")
    ax.scatter(x_test, y_test, color="#38bdf8", s=point_size, alpha=alpha_pts,
               edgecolors="white", linewidths=0.4, zorder=3, label=f"Test  (n={len(x_test)})")

    # Regression line
    ax.plot(x_line, y_line, color="#f472b6", linewidth=2.5, zorder=4, label="Garis Regresi")

    # Optional residual lines
    if show_residual_lines:
        for xi, yi, ypi in zip(x_train, y_train, y_train_pred):
            ax.plot([xi, xi], [yi, ypi], color="#a78bfa", alpha=0.2, linewidth=0.8, zorder=2)
        for xi, yi, ypi in zip(x_test, y_test, y_test_pred):
            ax.plot([xi, xi], [yi, ypi], color="#38bdf8", alpha=0.2, linewidth=0.8, zorder=2)

    # Axis labels
    ax.set_xlabel("x", color="#aaaaaa", fontsize=13, labelpad=10)
    ax.set_ylabel("y", color="#aaaaaa", fontsize=13, labelpad=10)

    # Annotation
    textstr = (
        f"ŷ = {slope:.4f}x {sign} {abs_intercept:.4f}\n"
        f"R² train = {r2_train:.4f}\n"
        f"R² test  = {r2_test:.4f}"
    )
    ax.text(0.03, 0.97, textstr, transform=ax.transAxes, fontsize=9.5,
            verticalalignment="top", color="white", family="monospace",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#1e1b4b",
                      alpha=0.85, edgecolor="#7c5cbf"))

    ax.legend(frameon=True, facecolor="#1e1b4b", edgecolor="#333366",
              labelcolor="white", fontsize=10, loc="lower right")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ══════════════════════════════════════════════
# TAB 2  —  RESIDUALS
# ══════════════════════════════════════════════
with tab_resid:
    res_train = y_train - y_train_pred
    res_test  = y_test  - y_test_pred

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0f0c29")

    # Residual vs x
    style_ax(ax1, "Residuals vs x")
    ax1.scatter(x_train, res_train, color="#a78bfa", s=40, alpha=0.65,
                edgecolors="white", linewidths=0.3, label="Train")
    ax1.scatter(x_test,  res_test,  color="#38bdf8", s=40, alpha=0.65,
                edgecolors="white", linewidths=0.3, label="Test")
    ax1.axhline(0, color="#f472b6", linewidth=1.8, linestyle="--", zorder=4)
    ax1.set_xlabel("x", color="#aaaaaa", fontsize=11)
    ax1.set_ylabel("Residual (y − ŷ)", color="#aaaaaa", fontsize=11)
    ax1.legend(facecolor="#1e1b4b", edgecolor="#333366", labelcolor="white", fontsize=9)

    # Histogram
    style_ax(ax2, "Distribusi Residuals")
    ax2.hist(res_train, bins=30, color="#a78bfa", alpha=0.6,
             label="Train", edgecolor="#0f0c29", linewidth=0.5)
    ax2.hist(res_test,  bins=20, color="#38bdf8", alpha=0.6,
             label="Test",  edgecolor="#0f0c29", linewidth=0.5)
    ax2.axvline(0, color="#f472b6", linewidth=1.8, linestyle="--")
    ax2.set_xlabel("Residual", color="#aaaaaa", fontsize=11)
    ax2.set_ylabel("Frekuensi", color="#aaaaaa", fontsize=11)
    ax2.legend(facecolor="#1e1b4b", edgecolor="#333366", labelcolor="white", fontsize=9)

    plt.tight_layout(pad=2)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**📊 Statistik Residual — Train**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Mean", "Std Dev", "Min", "Max"],
            "Value":  [f"{res_train.mean():.4f}", f"{res_train.std():.4f}",
                       f"{res_train.min():.4f}",  f"{res_train.max():.4f}"]
        }), hide_index=True, use_container_width=True)
    with col2:
        st.markdown("**📊 Statistik Residual — Test**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Mean", "Std Dev", "Min", "Max"],
            "Value":  [f"{res_test.mean():.4f}", f"{res_test.std():.4f}",
                       f"{res_test.min():.4f}",  f"{res_test.max():.4f}"]
        }), hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════
# TAB 3  —  DATA TABLE
# ══════════════════════════════════════════════
with tab_data:
    cl, cr = st.columns(2)
    with cl:
        st.markdown(f"**🟣 Data Train** — {len(train_df)} sampel")
        d = train_df.copy()
        d["ŷ (prediksi)"] = np.round(y_train_pred, 4)
        d["residual"]     = np.round(y_train - y_train_pred, 4)
        st.dataframe(d, use_container_width=True, height=420)
    with cr:
        st.markdown(f"**🔵 Data Test** — {len(test_df)} sampel")
        d = test_df.copy()
        d["ŷ (prediksi)"] = np.round(y_test_pred, 4)
        d["residual"]     = np.round(y_test - y_test_pred, 4)
        st.dataframe(d, use_container_width=True, height=420)


# ══════════════════════════════════════════════
# TAB 4  —  PREDIKSI BARU
# ══════════════════════════════════════════════
with tab_pred:
    st.markdown("### 🔮 Prediksi Nilai Baru")
    st.markdown("<p style='color:rgba(255,255,255,0.5);font-size:0.9rem'>"
                "Masukkan nilai <b>x</b> untuk mendapatkan prediksi <b>ŷ</b> menggunakan model yang telah dilatih.</p>",
                unsafe_allow_html=True)
    st.markdown("<hr style='border-color:rgba(255,255,255,0.08)'>", unsafe_allow_html=True)

    # ── 1. Prediksi Tunggal (live) ──
    st.markdown("#### 🎯 Prediksi Tunggal")
    x_new = st.number_input(
        "Masukkan nilai x:",
        min_value=-1000.0, max_value=1000.0, value=50.0, step=0.5,
        format="%.2f", key="single_x"
    )
    y_new = slope * x_new + intercept
    st.markdown(f"""
    <div class="pred-banner">
        <p>Untuk <b>x = {x_new:.2f}</b>, model memprediksi:</p>
        <h2>ŷ = {y_new:.6f}</h2>
        <p style="font-size:0.78rem;margin-top:0.6rem;color:rgba(255,255,255,0.35)">
            ŷ = {slope:.6f} × {x_new:.2f} {sign} {abs_intercept:.6f}
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.08);margin:1.5rem 0'>", unsafe_allow_html=True)

    # ── 2. Prediksi Batch ──
    st.markdown("#### 📋 Prediksi Batch (banyak nilai x)")
    x_batch_raw = st.text_area(
        "Masukkan nilai x (pisahkan dengan koma atau baris baru):",
        placeholder="Contoh:\n10\n25.5\n50\n75\n100",
        height=120, key="batch_input"
    )
    if st.button("🚀 Prediksi Batch", key="btn_batch"):
        try:
            vals = [float(v.strip())
                    for v in x_batch_raw.replace(",", "\n").split("\n") if v.strip()]
            if not vals:
                st.warning("⚠️ Masukkan setidaknya satu nilai x.")
            else:
                x_arr = np.array(vals)
                y_arr = predict(x_arr, slope, intercept)
                st.success(f"✅ Berhasil memprediksi {len(vals)} nilai!")
                st.dataframe(pd.DataFrame({"x (input)": x_arr, "ŷ (prediksi)": np.round(y_arr, 6)}),
                             hide_index=True, use_container_width=True)

                # Plot
                fig3, ax3 = plt.subplots(figsize=(10, 4.5), facecolor="#0f0c29")
                style_ax(ax3, "Prediksi Baru di atas Data")
                x_bg = np.linspace(
                    min(x_train.min(), x_test.min(), x_arr.min()) - 3,
                    max(x_train.max(), x_test.max(), x_arr.max()) + 3, 300
                )
                ax3.plot(x_bg, predict(x_bg, slope, intercept),
                         color="#f472b6", linewidth=2, alpha=0.7, label="Garis Regresi")
                ax3.scatter(x_train, y_train, color="#a78bfa", s=25, alpha=0.3, label="Train", zorder=2)
                ax3.scatter(x_test,  y_test,  color="#38bdf8", s=25, alpha=0.3, label="Test",  zorder=2)
                ax3.scatter(x_arr, y_arr, color="#fde047", s=110,
                            edgecolors="white", linewidths=0.8, zorder=5, label="Prediksi Baru ★")
                for xi, yi in zip(x_arr, y_arr):
                    ax3.annotate(
                        f"({xi:.1f}, {yi:.2f})",
                        xy=(xi, yi), xytext=(0, 12), textcoords="offset points",
                        ha="center", fontsize=8, color="white",
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e1b4b",
                                  alpha=0.75, edgecolor="#b5a000")
                    )
                ax3.set_xlabel("x", color="#aaaaaa", fontsize=11)
                ax3.set_ylabel("y", color="#aaaaaa", fontsize=11)
                ax3.legend(facecolor="#1e1b4b", edgecolor="#333366",
                           labelcolor="white", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig3, use_container_width=True)
                plt.close(fig3)

        except ValueError:
            st.error("❌ Format tidak valid. Pastikan hanya angka yang dimasukkan.")

    st.markdown("<hr style='border-color:rgba(255,255,255,0.08);margin:1.5rem 0'>", unsafe_allow_html=True)

    # ── 3. Slider Interactive ──
    st.markdown("#### 🎚️ Eksplorasi Prediksi dengan Slider")
    x_slider = st.slider(
        "Geser nilai x:",
        min_value=float(int(min(x_train.min(), x_test.min())) - 5),
        max_value=float(int(max(x_train.max(), x_test.max())) + 5),
        value=50.0, step=0.5, key="slider_x"
    )
    y_slider = slope * x_slider + intercept
    cs1, cs2, cs3 = st.columns(3)
    cs1.metric("x (input)",    f"{x_slider:.1f}")
    cs2.metric("ŷ (prediksi)", f"{y_slider:.4f}")
    cs3.metric("Slope × x",    f"{slope * x_slider:.4f}")


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:3rem;padding:1.5rem;
            color:rgba(255,255,255,0.2);font-size:0.78rem">
    📊 Linear Regression Dashboard · Komputasi Numerik · UDINUS Semester 7<br>
    Model dibangun menggunakan metode <i>Least Squares</i> tanpa library sklearn
</div>
""", unsafe_allow_html=True)
