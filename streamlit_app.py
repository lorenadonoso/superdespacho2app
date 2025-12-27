import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# =========================
# Config
# =========================
st.set_page_config(page_title="SuperDespacho • Forecast V2", layout="wide")

ART_DIR = Path(__file__).parent / "artifacts"

PANEL_PROD_PATH = ART_DIR / "panel_producto_mes.parquet"
PANEL_CLI_PATH  = ART_DIR / "panel_cliente_mes.parquet"
PANEL_CAT_PATH  = ART_DIR / "panel_categoria_mes.parquet"

PARAMS_PROD_PATH = ART_DIR / "params_producto.parquet"
PARAMS_CLI_PATH  = ART_DIR / "params_cliente.parquet"
EMP_PARAMS_PATH  = ART_DIR / "empresa_params.parquet"

SEAS_CAT_PATH    = ART_DIR / "seasonality_categoria.parquet"
SEAS_GLOB_PATH   = ART_DIR / "seasonality_global.parquet"

EPS = 1e-9
GAMMA = 0.6  # igual a colab

SCENARIOS = {
    "Conservador (-5%)": 0.95,
    "Base": 1.00,
    "Optimista (+5%)": 1.05,
}

# =========================
# Helpers
# =========================
def month_start(x) -> pd.Timestamp:
    return pd.to_datetime(x).to_period("M").to_timestamp()

def parse_yyyymm(s: str) -> pd.Timestamp:
    # acepta "YYYY-MM"
    return pd.to_datetime(str(s).strip() + "-01").to_period("M").to_timestamp()

def months_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return (a.to_period("M") - b.to_period("M")).n

def activity_factor(recency: int) -> float:
    # misma regla que definimos en Colab
    if recency <= 1:
        return 1.0
    if recency == 2:
        return 0.7
    if recency == 3:
        return 0.4
    return 0.2

def fmt_clp_mm(x: float) -> str:
    # millones CLP (MM CLP)
    return f"{x/1e6:,.1f} MM CLP"

def fmt_units(x: float) -> str:
    return f"{x:,.0f} u."

def forecast_logy(mu_y, beta_y, recency, S, h, scen_factor):
    A = activity_factor(int(recency))
    return float(mu_y + beta_y * h + GAMMA * S + np.log(max(A, 1e-6)) + np.log(scen_factor))

def q_from_y(yhat):
    return float(max(0.0, np.expm1(yhat)))

def compute_point_and_band(mu_y, beta_y, recency, p10_err, p90_err, S, h, scen_factor):
    yhat = forecast_logy(mu_y, beta_y, recency, S, h, scen_factor)
    qhat = q_from_y(yhat)
    qlo  = q_from_y(yhat + float(p10_err))
    qhi  = q_from_y(yhat + float(p90_err))
    return qhat, qlo, qhi

def build_history_tail(df, id_col, id_val, date_col="anio_mes", cols=None, tail=24):
    sub = df[df[id_col] == id_val].copy()
    if sub.empty:
        return sub
    sub[date_col] = pd.to_datetime(sub[date_col]).dt.to_period("M").dt.to_timestamp()
    sub = sub.sort_values(date_col)
    if cols is not None:
        keep = [date_col] + cols
        keep = [c for c in keep if c in sub.columns]
        sub = sub[keep]
    return sub.tail(tail)

def make_forecast_plot(hist_df, date_col, y_col, target_month, qhat, qlo, qhi, title):
    """
    Usa altair para evitar dependencia matplotlib.
    """
    import altair as alt

    base = hist_df.copy()
    base[date_col] = pd.to_datetime(base[date_col])

    # Serie histórica
    line_hist = (
        alt.Chart(base)
        .mark_line()
        .encode(
            x=alt.X(f"{date_col}:T", title="Mes"),
            y=alt.Y(f"{y_col}:Q", title="Unidades"),
            tooltip=[alt.Tooltip(f"{date_col}:T", title="Mes"), alt.Tooltip(f"{y_col}:Q", title="Q")]
        )
    )

    # Punto forecast
    df_f = pd.DataFrame({
        date_col: [pd.to_datetime(target_month)],
        "qhat": [qhat],
        "qlo": [qlo],
        "qhi": [qhi],
    })

    band = (
        alt.Chart(df_f)
        .mark_rule(opacity=0.25)
        .encode(
            x=alt.X(f"{date_col}:T"),
            y=alt.Y("qlo:Q"),
            y2=alt.Y2("qhi:Q"),
            tooltip=[alt.Tooltip("qlo:Q", title="Banda baja"), alt.Tooltip("qhi:Q", title="Banda alta")]
        )
    )

    point = (
        alt.Chart(df_f)
        .mark_point(size=90)
        .encode(
            x=alt.X(f"{date_col}:T"),
            y=alt.Y("qhat:Q"),
            tooltip=[alt.Tooltip("qhat:Q", title="Forecast")]
        )
    )

    chart = (line_hist + band + point).properties(title=title, height=380).interactive()
    return chart

def format_clp(x: float) -> str:
    """Formatea CLP con unidad dinámica: CLP, mil CLP, MM CLP."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    x = float(x)
    ax = abs(x)

    if ax >= 1e9:
        return f"{x/1e9:,.2f} mil MM CLP"
    if ax >= 1e6:
        return f"{x/1e6:,.2f} MM CLP"
    if ax >= 1e3:
        return f"{x/1e3:,.1f} mil CLP"
    return f"{x:,.0f} CLP"

# =========================
# Loaders
# =========================
@st.cache_data
def load_all():
    # Chequeo básico
    for p in [
        PANEL_PROD_PATH, PANEL_CLI_PATH, PANEL_CAT_PATH,
        PARAMS_PROD_PATH, PARAMS_CLI_PATH, EMP_PARAMS_PATH,
        SEAS_CAT_PATH, SEAS_GLOB_PATH
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Falta archivo: {p}")

    panel_prod = pd.read_parquet(PANEL_PROD_PATH)
    panel_cli  = pd.read_parquet(PANEL_CLI_PATH)
    panel_cat  = pd.read_parquet(PANEL_CAT_PATH)

    params_prod = pd.read_parquet(PARAMS_PROD_PATH)
    params_cli  = pd.read_parquet(PARAMS_CLI_PATH)
    emp_params  = pd.read_parquet(EMP_PARAMS_PATH)

    seas_cat    = pd.read_parquet(SEAS_CAT_PATH)
    seas_glob   = pd.read_parquet(SEAS_GLOB_PATH)

    # Normalizar fechas
    for df in [panel_prod, panel_cli, panel_cat]:
        df["anio_mes"] = pd.to_datetime(df["anio_mes"]).dt.to_period("M").dt.to_timestamp()

    # Asegurar columnas estándar mínimas
    # Producto: soporta que tu id se llame "producto" o "producto_normalizado"
    if "producto" not in panel_prod.columns and "producto_normalizado" in panel_prod.columns:
        panel_prod = panel_prod.rename(columns={"producto_normalizado": "producto"})
    if "producto" not in params_prod.columns and "producto_normalizado" in params_prod.columns:
        params_prod = params_prod.rename(columns={"producto_normalizado": "producto"})

    # Estacionalidad month int
    seas_cat["month"] = seas_cat["month"].astype(int)
    seas_glob["month"] = seas_glob["month"].astype(int)

    return panel_prod, panel_cli, panel_cat, params_prod, params_cli, emp_params, seas_cat, seas_glob


# =========================
# App
# =========================
st.title("SuperDespacho • Forecast 2.0")

try:
    panel_prod, panel_cli, panel_cat, params_prod, params_cli, emp_params, seas_cat, seas_glob = load_all()
except Exception as e:
    st.error(str(e))
    st.stop()

# Sidebar
st.sidebar.header("Configuración")
scenario_label = st.sidebar.selectbox("Escenario", list(SCENARIOS.keys()), index=1)
scenario_factor = SCENARIOS[scenario_label]

# Mostrar disponibilidad temporal
max_month_prod = panel_prod["anio_mes"].max()
max_month_cli  = panel_cli["anio_mes"].max()
max_month = max(max_month_prod, max_month_cli)
st.caption(f"Último mes disponible en datos: **{max_month:%Y-%m}**")

tabs = st.tabs(["Producto", "Cliente", "Empresa"])

# =========================
# TAB PRODUCTO
# =========================
with tabs[0]:
    st.subheader("Pronóstico por producto")

    # Búsqueda + select (type-to-search funciona en selectbox)
    productos = sorted(params_prod["producto"].dropna().unique().tolist())
    producto_sel = st.selectbox("Producto", productos)

    # Params producto
    row = params_prod.loc[params_prod["producto"] == producto_sel]
    if row.empty:
        st.error("Producto no encontrado en params_producto.")
        st.stop()
    row = row.iloc[0]

    last_month = month_start(row["last_anio_mes"])
    default_next = (last_month + pd.offsets.MonthBegin(1)).to_period("M").to_timestamp()
    mes_str = st.text_input("Mes objetivo (YYYY-MM)", value=default_next.strftime("%Y-%m"))

    try:
        target_month = parse_yyyymm(mes_str)
    except Exception:
        st.error("Formato inválido. Usa YYYY-MM (ej: 2026-02).")
        st.stop()

    if target_month <= last_month:
        st.warning(f"El mes objetivo debe ser futuro. Último mes para este producto: {last_month:%Y-%m}")
        st.stop()

    h = months_between(target_month, last_month)
    st.caption(f"Horizonte: **{h}** mes(es) hacia adelante.")

    # Estacionalidad por categoría
    cat = row.get("categoria_final", None)
    m = int(target_month.month)

    if cat is not None and pd.notna(cat):
        s_row = seas_cat.loc[(seas_cat["categoria_final"] == cat) & (seas_cat["month"] == m)]
        S = float(s_row["S_km"].iloc[0]) if not s_row.empty else 0.0
    else:
        S = 0.0

    qhat, qlo, qhi = compute_point_and_band(
        mu_y=row["mu_y"],
        beta_y=row["beta_y"],
        recency=row["recency"],
        p10_err=row["p10_err"],
        p90_err=row["p90_err"],
        S=S,
        h=h,
        scen_factor=scenario_factor
    )

    # Ventas/margen
    pu = float(row["pu_ewma"])
    rr = float(row["r_ewma"])
    ventas_hat = qhat * pu
    margen_hat = ventas_hat * rr

    col1, col2, col3 = st.columns(3)
    col1.metric("Unidades pronosticadas", fmt_units(qhat), f"Banda: {fmt_units(qlo)} – {fmt_units(qhi)}")
    col2.metric("Ventas esperadas", format_clp(ventas_hat))
    col3.metric("Margen esperado", format_clp(margen_hat))

    # Tabla últimos 24 meses
    hist = build_history_tail(
        panel_prod, id_col="producto", id_val=producto_sel,
        cols=["q_total_mes", "ventas_total_mes", "margen_total_mes", "clientes_distintos"],
        tail=24
    )

    st.write("Últimos 24 meses (histórico):")
    st.dataframe(hist, use_container_width=True)

    # Gráfico
    try:
        chart = make_forecast_plot(
            hist_df=hist,
            date_col="anio_mes",
            y_col="q_total_mes",
            target_month=target_month,
            qhat=qhat, qlo=qlo, qhi=qhi,
            title=f"Producto: {producto_sel} • Histórico (24m) + Forecast {target_month:%Y-%m}"
        )
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.warning(f"No se pudo graficar (altair): {e}")

# =========================
# TAB CLIENTE
# =========================
with tabs[1]:
    st.subheader("Pronóstico por cliente")

    clientes = sorted(params_cli["cliente"].dropna().unique().tolist())
    cliente_sel = st.selectbox("Cliente", clientes)

    row = params_cli.loc[params_cli["cliente"] == cliente_sel]
    if row.empty:
        st.error("Cliente no encontrado en params_cliente.")
        st.stop()
    row = row.iloc[0]

    last_month = month_start(row["last_anio_mes"])
    default_next = (last_month + pd.offsets.MonthBegin(1)).to_period("M").to_timestamp()
    mes_str = st.text_input("Mes objetivo (YYYY-MM)", value=default_next.strftime("%Y-%m"), key="mes_cliente")

    try:
        target_month = parse_yyyymm(mes_str)
    except Exception:
        st.error("Formato inválido. Usa YYYY-MM (ej: 2026-02).")
        st.stop()

    if target_month <= last_month:
        st.warning(f"El mes objetivo debe ser futuro. Último mes para este cliente: {last_month:%Y-%m}")
        st.stop()

    h = months_between(target_month, last_month)
    st.caption(f"Horizonte: **{h}** mes(es) hacia adelante.")

    # Estacionalidad global (clientes usan global)
    m = int(target_month.month)
    s_row = seas_glob.loc[seas_glob["month"] == m]
    S = float(s_row["S_global_m"].iloc[0]) if not s_row.empty else 0.0

    qhat, qlo, qhi = compute_point_and_band(
        mu_y=row["mu_y"],
        beta_y=row["beta_y"],
        recency=row["recency"],
        p10_err=row["p10_err"],
        p90_err=row["p90_err"],
        S=S,
        h=h,
        scen_factor=scenario_factor
    )

    pu = float(row["pu_ewma"])
    rr = float(row["r_ewma"])
    ventas_hat = qhat * pu
    margen_hat = ventas_hat * rr

    col1, col2, col3 = st.columns(3)
    col1.metric("Unidades pronosticadas (cliente)", fmt_units(qhat), f"Banda: {fmt_units(qlo)} – {fmt_units(qhi)}")
    col2.metric("Ventas esperadas", fmt_clp_mm(ventas_hat))
    col3.metric("Margen esperado", fmt_clp_mm(margen_hat))

    hist = build_history_tail(
        panel_cli, id_col="cliente", id_val=cliente_sel,
        cols=["q_total_mes","ventas_total_mes","margen_total_mes","productos_distintos","categorias_distintas"],
        tail=24
    )

    st.write("Últimos 24 meses (histórico):")
    st.dataframe(hist, use_container_width=True)

    try:
        chart = make_forecast_plot(
            hist_df=hist,
            date_col="anio_mes",
            y_col="q_total_mes",
            target_month=target_month,
            qhat=qhat, qlo=qlo, qhi=qhi,
            title=f"Cliente: {cliente_sel} • Histórico (24m) + Forecast {target_month:%Y-%m}"
        )
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.warning(f"No se pudo graficar (altair): {e}")

# =========================
# TAB EMPRESA
# =========================
with tabs[2]:
    st.subheader("Pronóstico empresa (total mensual)")

    if emp_params.empty:
        st.error("empresa_params vacío.")
        st.stop()

    ep = emp_params.iloc[0]
    last_month = month_start(ep["last_anio_mes"])
    default_next = (last_month + pd.offsets.MonthBegin(1)).to_period("M").to_timestamp()
    mes_str = st.text_input("Mes objetivo (YYYY-MM)", value=default_next.strftime("%Y-%m"), key="mes_empresa")

    try:
        target_month = parse_yyyymm(mes_str)
    except Exception:
        st.error("Formato inválido. Usa YYYY-MM (ej: 2026-02).")
        st.stop()

    if target_month <= last_month:
        st.warning(f"Mes objetivo debe ser futuro. Último mes empresa: {last_month:%Y-%m}")
        st.stop()

    h = months_between(target_month, last_month)
    m = int(target_month.month)
    s_row = seas_glob.loc[seas_glob["month"] == m]
    S = float(s_row["S_global_m"].iloc[0]) if not s_row.empty else 0.0

    # Q empresa
    yhat = forecast_logy(ep["mu_y_emp"], ep["beta_y_emp"], recency=0, S=S, h=h, scen_factor=scenario_factor)
    qhat = q_from_y(yhat)
    qlo  = q_from_y(yhat + float(ep["p10_err_emp"]))
    qhi  = q_from_y(yhat + float(ep["p90_err_emp"]))

    ventas_hat = qhat * float(ep["pu_ewma_emp"])
    margen_hat = ventas_hat * float(ep["r_ewma_emp"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Unidades empresa", fmt_units(qhat), f"Banda: {fmt_units(qlo)} – {fmt_units(qhi)}")
    col2.metric("Ventas empresa", fmt_clp_mm(ventas_hat))
    col3.metric("Margen empresa", fmt_clp_mm(margen_hat))

    # Histórico empresa desde panel_cli (suma por mes)
    emp_hist = (
        panel_cli.groupby("anio_mes", as_index=False)
        .agg(q_total_mes=("q_total_mes","sum"))
        .sort_values("anio_mes")
        .tail(24)
    )
    st.write("Últimos 24 meses (empresa):")
    st.dataframe(emp_hist, use_container_width=True)

    try:
        chart = make_forecast_plot(
            hist_df=emp_hist,
            date_col="anio_mes",
            y_col="q_total_mes",
            target_month=target_month,
            qhat=qhat, qlo=qlo, qhi=qhi,
            title=f"Empresa • Histórico (24m) + Forecast {target_month:%Y-%m}"
        )
        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.warning(f"No se pudo graficar (altair): {e}")

    # Ranking simple: top 10 categorías por margen histórico (últimos 12m) como proxy
    st.markdown("### Top categorías (proxy histórico últimos 12 meses)")
    cat12 = (
        panel_cat[panel_cat["anio_mes"] > (panel_cat["anio_mes"].max() - pd.DateOffset(months=12))]
        .groupby("categoria_final", as_index=False)
        .agg(margen_total=("margen_total_mes","sum"), ventas_total=("ventas_total_mes","sum"))
        .sort_values("margen_total", ascending=False)
        .head(10)
    )
    st.dataframe(cat12, use_container_width=True)