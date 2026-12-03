import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt


def encontrar_archivo(nombre_archivo: str) -> str:
    """Busca el archivo en el directorio actual, en la carpeta del script o en subcarpetas."""
    candidatos = [os.path.join(os.getcwd(), nombre_archivo)]
    try:
        candidatos.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), nombre_archivo))
    except NameError:
        pass

    for ruta in candidatos:
        if os.path.exists(ruta):
            return ruta

    for raiz, _, archivos in os.walk(os.getcwd()):
        if nombre_archivo in archivos:
            return os.path.join(raiz, nombre_archivo)

    raise FileNotFoundError(
        f"No se encontró '{nombre_archivo}' en '{os.getcwd()}' ni en sus subcarpetas."
    )


def dibujar_boxplot(ax, datos, etiquetas, colores):
    """Compatibilidad con versiones de Matplotlib que usan 'tick_labels' o 'labels'."""
    try:
        bp = ax.boxplot(
            datos,
            tick_labels=etiquetas,
            patch_artist=True,
            widths=0.45,
        )
    except TypeError:
        bp = ax.boxplot(
            datos,
            labels=etiquetas,
            patch_artist=True,
            widths=0.45,
        )
    for patch, color in zip(bp["boxes"], colores):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    return bp


def generar_qqplot(
    df_sub: pd.DataFrame,
    carpeta_salida: str,
    columna: str = "total",
    distritos: list[str] | None = None,
) -> str:
    """Genera gráficos Q-Q de normalidad por distrito para una variable continua."""
    if distritos is None:
        distritos = ["Manhattan", "Queens"]

    fig, axes = plt.subplots(1, len(distritos), figsize=(11, 4.2))
    if len(distritos) == 1:
        axes = [axes]

    for i, dist in enumerate(distritos):
        serie = df_sub[df_sub["pickup_borough"] == dist][columna].dropna()
        stats.probplot(serie, dist="norm", plot=axes[i])
        axes[i].set_title(f"Q-Q plot de monto total ({dist})")
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

    plt.tight_layout()
    ruta_qq = os.path.join(carpeta_salida, f"qqplot_{columna}_borough.png")
    plt.savefig(ruta_qq, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta_qq


def main() -> None:
    print("Iniciando análisis estadístico (nivel de distrito, Queens n=100)...")
    ruta_csv = encontrar_archivo("taxis.csv")
    carpeta_salida = os.getcwd()
    try:
        carpeta_salida = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        pass

    df_all = pd.read_csv(ruta_csv)

    for col in ["color", "payment", "pickup_borough", "dropoff_borough", "pickup_zone", "dropoff_zone"]:
        if col in df_all.columns and df_all[col].dtype == object:
            df_all[col] = df_all[col].astype(str).str.strip()
            df_all.loc[df_all[col] == "nan", col] = np.nan

    # Filtro intra-distrital a nivel de distrito (borough) para taxis amarillos
    df_sub = df_all[
        (df_all["color"] == "yellow")
        & (df_all["payment"].isin(["credit card", "cash"]))
        & (df_all["pickup_borough"].notna())
        & (df_all["dropoff_borough"].notna())
        & (df_all["pickup_borough"] == df_all["dropoff_borough"])
        & (df_all["pickup_borough"].isin(["Manhattan", "Queens"]))
    ].copy()

    if df_sub.empty:
        print("ADVERTENCIA: El subconjunto filtrado está vacío.")
        sys.exit(1)

    # 1. Tabla de contingencia 2x2 y pruebas no paramétricas para variables categóricas
    ct = pd.crosstab(df_sub["pickup_borough"], df_sub["payment"]).reindex(
        index=["Manhattan", "Queens"],
        columns=["credit card", "cash"],
        fill_value=0,
    )

    chi2_pearson, p_pearson, dof, expected = stats.chi2_contingency(ct, correction=False)
    chi2_yates, p_yates, _, _ = stats.chi2_contingency(ct, correction=True)
    odds_ratio, p_fisher = stats.fisher_exact(ct)

    n_total = int(ct.values.sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = np.sqrt(chi2_pearson / (n_total * min_dim))

    n1 = int(ct.loc["Manhattan"].sum())
    n2 = int(ct.loc["Queens"].sum())
    x1 = int(ct.loc["Manhattan", "credit card"])
    x2 = int(ct.loc["Queens", "credit card"])

    p1 = x1 / n1
    p2 = x2 / n2
    p_pool = (x1 + x2) / n_total
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z_stat = (p1 - p2) / se_pool
    p_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # 2. Tabla de resultados en el formato exacto solicitado
    rows = []
    for idx, dist in enumerate(["Manhattan", "Queens"]):
        c_n = int(ct.loc[dist, "credit card"])
        ca_n = int(ct.loc[dist, "cash"])
        tot_n = c_n + ca_n
        c_pct = (c_n / tot_n) * 100
        ca_pct = (ca_n / tot_n) * 100
        rows.append({
            "Distrito de origen": dist,
            "Tarjeta de crédito (n / %)": f"{c_n} ({c_pct:.2f} %)",
            "Efectivo (n / %)": f"{ca_n} ({ca_pct:.2f} %)",
            "Total (n)": tot_n,
            "Frecuencia esperada (tarjeta / efectivo)": f"{expected[idx, 0]:.2f} / {expected[idx, 1]:.2f}",
        })

    tot_c = int(ct["credit card"].sum())
    tot_ca = int(ct["cash"].sum())
    rows.append({
        "Distrito de origen": "Total",
        "Tarjeta de crédito (n / %)": f"{tot_c} ({tot_c / n_total * 100:.2f} %)",
        "Efectivo (n / %)": f"{tot_ca} ({tot_ca / n_total * 100:.2f} %)",
        "Total (n)": n_total,
        "Frecuencia esperada (tarjeta / efectivo)": f"{float(tot_c):.2f} / {float(tot_ca):.2f}",
    })

    tabla_resultados = pd.DataFrame(rows)
    ruta_tabla = os.path.join(carpeta_salida, "tabla_resultados.csv")
    tabla_resultados.to_csv(ruta_tabla, index=False)

    print("\n=== TABLA DE RESULTADOS ===")
    print(tabla_resultados.to_csv(index=False))

    print("=== PRUEBAS INFERENCIALES Y TAMAÑO DEL EFECTO ===")
    print(f"Proporción Manhattan (tarjeta): {p1:.4f} ({x1}/{n1})")
    print(f"Proporción Queens (tarjeta):    {p2:.4f} ({x2}/{n2})")
    print(f"Diferencia de proporciones:     {p1 - p2:.4f} ({(p1 - p2) * 100:.2f} pp)")
    print(f"Prueba z: z = {z_stat:.4f}, p = {p_z:.6e}")
    print(f"Chi-cuadrado Pearson: chi2 = {chi2_pearson:.4f}, gl = {dof}, p = {p_pearson:.6e}")
    print(f"Chi-cuadrado con Yates: chi2 = {chi2_yates:.4f}, gl = {dof}, p = {p_yates:.6e}")
    print(f"Prueba exacta de Fisher: p = {p_fisher:.6e}, OR = {odds_ratio:.4f}")
    print(f"V de Cramér: V = {cramers_v:.4f}")

    # 3. Verificación de normalidad y estadísticos no paramétricos para variables continuas ('total')
    print("\n=== NORMALIDAD Y DESCRIPTIVOS CONTINUOS ('total') ===")
    for dist in ["Manhattan", "Queens"]:
        s = df_sub[df_sub["pickup_borough"] == dist]["total"].dropna()
        med = s.median()
        iqr = s.quantile(0.75) - s.quantile(0.25)
        mean = s.mean()
        sd = s.std(ddof=1)
        sk = stats.skew(s, bias=False)
        ku = stats.kurtosis(s, bias=False)
        w_stat, p_sw = stats.shapiro(s)
        print(
            f"{dist} (n={len(s)}): Mediana={med:.2f}, RIC={iqr:.2f}, "
            f"Media={mean:.2f}, DE={sd:.2f}, Asimetria={sk:.2f}, Curtosis={ku:.2f}, "
            f"Shapiro W={w_stat:.4f}, p={p_sw:.4e}"
        )

    m_tot = df_sub[df_sub["pickup_borough"] == "Manhattan"]["total"].dropna()
    q_tot = df_sub[df_sub["pickup_borough"] == "Queens"]["total"].dropna()
    u_stat, p_mw = stats.mannwhitneyu(m_tot, q_tot, alternative="two-sided")
    r_rb = 1 - (2 * u_stat) / (len(m_tot) * len(q_tot))
    print(f"Mann-Whitney ('total'): U={u_stat:.1f}, p={p_mw:.6e}, r_biserial={r_rb:.4f}")

    # 4. Boxplot de monto total por distrito
    fig, ax = plt.subplots(figsize=(7, 4.5))
    dibujar_boxplot(
        ax,
        [m_tot, q_tot],
        [f"Manhattan\n(n={len(m_tot)})", f"Queens\n(n={len(q_tot)})"],
        ["#3B82F6", "#F59E0B"],
    )
    ax.set_title("Distribución del monto total por distrito de origen (viajes intra-distrito)")
    ax.set_xlabel("Distrito de origen")
    ax.set_ylabel("Monto total (USD)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    ruta_box = os.path.join(carpeta_salida, "boxplot_total_borough.png")
    plt.savefig(ruta_box, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Gráfico de frecuencias absolutas por método de pago y distrito
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(2)
    width = 0.35
    card_counts = [int(ct.loc["Manhattan", "credit card"]), int(ct.loc["Queens", "credit card"])]
    cash_counts = [int(ct.loc["Manhattan", "cash"]), int(ct.loc["Queens", "cash"])]

    bars1 = ax.bar(x - width / 2, card_counts, width, label="Tarjeta de crédito", color="#2563EB")
    bars2 = ax.bar(x + width / 2, cash_counts, width, label="Efectivo", color="#94A3B8")

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 45, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 45, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Manhattan (n={n1})", f"Queens (n={n2})"])
    ax.set_xlabel("Distrito de origen")
    ax.set_ylabel("Frecuencia absoluta (número de viajes)")
    ax.set_title("Frecuencia de viajes por método de pago y distrito de origen")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    ruta_freq = os.path.join(carpeta_salida, "frecuencias_metodos_pago_borough.png")
    plt.savefig(ruta_freq, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Gráfico Q-Q de normalidad
    ruta_qq = generar_qqplot(df_sub, carpeta_salida, columna="total", distritos=["Manhattan", "Queens"])

    print("\nArchivos generados correctamente:")
    print(f" - {ruta_tabla}")
    print(f" - {ruta_box}")
    print(f" - {ruta_freq}")
    print(f" - {ruta_qq}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR durante la ejecución: {e}")
        sys.exit(1)