import io
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import solve_ivp
from scipy.optimize import minimize


# =========================
# Helpers
# =========================
DEFAULT_DATA_PATH = Path("hare_lynx_data.csv")


def _normalize(s: str) -> str:
    return "".join(ch for ch in str(s).lower().strip() if ch.isalnum())


def detect_columns(df_raw: pd.DataFrame) -> Dict[str, str]:
    """
    Robust-ish column detection for:
      - time/year column
      - prey (hare) column
      - predator (lynx) column
    Falls back to: first three columns.
    """
    cols = list(df_raw.columns)
    norm = {_normalize(c): c for c in cols}

    # time candidates
    time_keys = ["year", "tahun", "date", "tanggal", "time", "t"]
    time_col = None
    for k in time_keys:
        for nk, original in norm.items():
            if nk == k or nk.startswith(k) or k in nk:
                time_col = original
                break
        if time_col:
            break
    if time_col is None:
        time_col = cols[0]

    # prey / predator candidates
    prey_keys = ["prey", "hare", "hares", "kelinci", "rabbit"]
    pred_keys = ["predator", "lynx", "lynxes", "serigala", "pred"]

    def find_col(keys):
        for k in keys:
            for nk, original in norm.items():
                if nk == k or nk.startswith(k) or k in nk:
                    return original
        return None

    prey_col = find_col(prey_keys)
    pred_col = find_col(pred_keys)

    # fallback if not found: pick numeric columns excluding time
    if prey_col is None or pred_col is None:
        numeric_cols = []
        for c in cols:
            if c == time_col:
                continue
            s = pd.to_numeric(df_raw[c], errors="coerce")
            if s.notna().sum() > max(3, int(0.5 * len(df_raw))):
                numeric_cols.append(c)
        if prey_col is None and len(numeric_cols) >= 1:
            prey_col = numeric_cols[0]
        if pred_col is None and len(numeric_cols) >= 2:
            pred_col = numeric_cols[1]
        # final fallback: just take next columns
        if prey_col is None and len(cols) >= 2:
            prey_col = cols[1]
        if pred_col is None and len(cols) >= 3:
            pred_col = cols[2]

    return {"time": time_col, "prey": prey_col, "pred": pred_col}


@st.cache_data(show_spinner=False)
def load_data(file_bytes: Optional[bytes], filename: Optional[str]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    if file_bytes is not None:
        df_raw = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df_raw = pd.read_csv(DEFAULT_DATA_PATH)

    colmap = detect_columns(df_raw)

    df = df_raw[[colmap["time"], colmap["prey"], colmap["pred"]]].copy()
    df.columns = ["Year", "Prey", "Predator"]

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Prey"] = pd.to_numeric(df["Prey"], errors="coerce")
    df["Predator"] = pd.to_numeric(df["Predator"], errors="coerce")
    df = df.dropna().sort_values("Year").reset_index(drop=True)

    return df, colmap


def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z  # x=prey, y=predator
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


def simulate(
    t_eval: np.ndarray,
    T: float,
    x0: float,
    y0: float,
    params: Tuple[float, float, float, float],
):
    a, b, d, g = params
    if min(a, b, d, g) <= 0:
        return None

    sol = solve_ivp(
        lotka_volterra,
        (0.0, float(T)),
        [float(x0), float(y0)],
        args=(float(a), float(b), float(d), float(g)),
        t_eval=t_eval,
        method="RK45",
    )
    if not sol.success:
        return None
    return sol.y[0], sol.y[1]


def loss_fn(
    params: np.ndarray,
    t_eval: np.ndarray,
    T: float,
    x0: float,
    y0: float,
    prey: np.ndarray,
    pred: np.ndarray,
) -> float:
    out = simulate(t_eval, T, x0, y0, tuple(params))
    if out is None:
        return 1e9
    xs, ys = out
    return float(np.mean((xs - prey) ** 2) + np.mean((ys - pred) ** 2))


@st.cache_data(show_spinner=False)
def fit_params(
    t_eval: np.ndarray,
    T: float,
    x0: float,
    y0: float,
    prey: np.ndarray,
    pred: np.ndarray,
    init_params: Tuple[float, float, float, float],
    maxiter: int,
):
    x_init = np.array(init_params, dtype=float)

    res = minimize(
        lambda p: loss_fn(p, t_eval, T, x0, y0, prey, pred),
        x_init,
        method="Nelder-Mead",
        options={"maxiter": int(maxiter)},
    )
    best = tuple(res.x.tolist())
    best_loss = loss_fn(np.array(best), t_eval, T, x0, y0, prey, pred)
    sim = simulate(t_eval, T, x0, y0, best)
    return res, best, best_loss, sim


def fig_raw_timeseries(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Year"], df["Prey"], label="Prey (Hare)")
    ax.plot(df["Year"], df["Predator"], label="Predator (Lynx)")
    ax.set_title("Data Riil Predator–Prey (Hare–Lynx)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Populasi (unit sesuai dataset)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig


def fig_overlay(t_year, prey, pred, x_sim, y_sim, title: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t_year, prey, "--", label="Prey data (scaled)", alpha=0.8)
    ax.plot(t_year, pred, "--", label="Predator data (scaled)", alpha=0.8)
    ax.plot(t_year, x_sim, label="Prey sim")
    ax.plot(t_year, y_sim, label="Predator sim")
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel("Populasi (scaled)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig


def fig_phase(prey, pred, x_sim, y_sim, title: str, sim_label: str = "Simulasi"):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(prey, pred, "--", label="Data (scaled)", alpha=0.9)
    ax.plot(x_sim, y_sim, label=sim_label)
    ax.set_xlabel("Prey (x)")
    ax.set_ylabel("Predator (y)")
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    return fig


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Lotka–Volterra Hare–Lynx", layout="wide")

st.title("TA 13 — Lotka–Volterra Hare–Lynx (Streamlit)")
st.caption("Upload CSV (opsional), atur parameter, lalu lihat semua grafik dari notebook kamu.")

with st.sidebar:
    st.header("Input")
    uploaded = st.file_uploader("Upload CSV (opsional)", type=["csv"])
    st.markdown("---")

    scale = st.number_input("SCALE (pembagi data)", min_value=1.0, value=1000.0, step=1.0)
    st.markdown("Contoh: 1000.0 sesuai notebook (data dibagi 1000).")

    st.markdown("---")
    st.subheader("Parameter (alpha, beta, delta, gamma)")
    alpha = st.number_input("alpha", min_value=1e-8, value=1.0, step=0.05, format="%.6f")
    beta = st.number_input("beta", min_value=1e-8, value=0.10, step=0.01, format="%.6f")
    delta = st.number_input("delta", min_value=1e-8, value=0.075, step=0.005, format="%.6f")
    gamma = st.number_input("gamma", min_value=1e-8, value=1.5, step=0.05, format="%.6f")

    st.markdown("---")
    st.subheader("Auto tuning (minimize loss)")
    do_fit = st.toggle("Jalankan auto tuning", value=True)
    maxiter = st.slider("maxiter (Nelder–Mead)", min_value=300, max_value=4000, value=1500, step=100)

# Load data
file_bytes = uploaded.getvalue() if uploaded is not None else None
filename = uploaded.name if uploaded is not None else None

try:
    df, colmap = load_data(file_bytes, filename)
except FileNotFoundError:
    st.error(
        f"Tidak ketemu file default: {DEFAULT_DATA_PATH}. "
        "Taruh hare_lynx_data.csv di folder yang sama dengan app.py, atau upload CSV di sidebar."
    )
    st.stop()

# Prepare time and scaled series
prey_raw = df["Prey"].to_numpy(dtype=float)
pred_raw = df["Predator"].to_numpy(dtype=float)
t_year = df["Year"].to_numpy(dtype=float)

t0 = float(np.nanmin(t_year))
t = t_year - t0
T = float(np.nanmax(t))

prey = prey_raw / float(scale)
pred = pred_raw / float(scale)

x0, y0 = float(prey[0]), float(pred[0])
t_eval = t

# Simulate with current params
params = (float(alpha), float(beta), float(delta), float(gamma))
sim0 = simulate(t_eval, T, x0, y0, params)

# Layout
tab1, tab2, tab3 = st.tabs(["📄 Data", "📈 Simulasi (Manual)", "🤖 Auto Tuning"])

with tab1:
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        st.subheader("Preview data")
        st.write("Kolom terdeteksi:", colmap)
        st.dataframe(df.head(20), use_container_width=True)
    with c2:
        st.subheader("Statistik ringkas")
        st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Grafik data asli (tanpa scaling)")
    st.pyplot(fig_raw_timeseries(df), clear_figure=True)

with tab2:
    st.subheader("Simulasi dengan parameter manual")
    st.write(
        {
            "SCALE": float(scale),
            "t range (shifted)": (float(np.min(t)), float(np.max(t))),
            "T": float(T),
            "initial (x0,y0)": (x0, y0),
            "params (alpha,beta,delta,gamma)": params,
        }
    )

    if sim0 is None:
        st.error("Simulasi gagal (parameter tidak valid atau solver gagal). Coba ubah parameter.")
    else:
        x_sim, y_sim = sim0
        c1, c2 = st.columns([2, 1], gap="large")
        with c1:
            st.pyplot(fig_overlay(t_year, prey, pred, x_sim, y_sim, "Overlay Data vs Simulasi (Manual)"), clear_figure=True)
        with c2:
            st.pyplot(fig_phase(prey, pred, x_sim, y_sim, "Phase Portrait: Prey vs Predator", "Simulasi (manual)"), clear_figure=True)

with tab3:
    st.subheader("Auto tuning (fit parameter)")
    st.write("Metode: Nelder–Mead, loss = MSE(prey) + MSE(predator) pada data scaled.")

    if not do_fit:
        st.info("Toggle 'Jalankan auto tuning' di sidebar untuk menjalankan fitting.")
    else:
        with st.spinner("Sedang fitting parameter..."):
            res, best, best_loss, sim_best = fit_params(
                t_eval=t_eval,
                T=T,
                x0=x0,
                y0=y0,
                prey=prey,
                pred=pred,
                init_params=params,
                maxiter=int(maxiter),
            )

        st.success("Selesai!")
        st.write("Best params [alpha, beta, delta, gamma] =", best)
        st.write("Loss =", float(best_loss))
        st.write(
            {
                "n_iter": getattr(res, "nit", None),
                "n_eval": getattr(res, "nfev", None),
                "success": bool(getattr(res, "success", False)),
                "message": str(getattr(res, "message", "")),
            }
        )

        if sim_best is None:
            st.error("Simulasi best gagal (solver gagal). Coba scale/initial/parameter awal lain.")
        else:
            x_sim, y_sim = sim_best
            c1, c2 = st.columns([2, 1], gap="large")
            with c1:
                st.pyplot(fig_overlay(t_year, prey, pred, x_sim, y_sim, "Overlay Data vs Simulasi (Best Fit)"), clear_figure=True)
            with c2:
                st.pyplot(fig_phase(prey, pred, x_sim, y_sim, "Phase Portrait (Best Fit)", "Simulasi (best)"), clear_figure=True)

st.markdown("---")
st.caption(
    "Catatan: kalau CSV kamu punya nama kolom beda-beda, app ini coba deteksi otomatis. "
    "Kalau salah deteksi, rename kolom jadi Year/Prey/Predator atau yang mirip (year, hare, lynx)."
)
