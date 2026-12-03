"""
Análisis estadístico: proporción de viajes pagados con tarjeta de crédito
en taxis amarillos intra-distritales de Manhattan vs. Queens (marzo 2019).

H0: p_Manhattan = p_Queens      H1: p_Manhattan != p_Queens      alpha = 0.05 (bilateral)

Procedimiento:
  1. Preprocesamiento y estadística descriptiva (frecuencias y porcentajes).
  2. Verificación de supuestos (independencia, frecuencias esperadas >= 5,
     >= 10 observaciones por grupo). La normalidad no aplica: la variable
     de respuesta es nominal.
  3. Pruebas: chi-cuadrado de Pearson (principal) y z de dos proporciones.
  4. Tamaño del efecto: diferencia de proporciones (con IC 95 %) y V de Cramér.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats

ALPHA = 0.05
DISTRITOS = ["Manhattan", "Queens"]
PAGOS = ["credit card", "cash"]


def encontrar_archivo(nombre_archivo):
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
    raise FileNotFoundError(f"No se encontró '{nombre_archivo}' en '{os.getcwd()}' ni en sus subcarpetas.")


def preprocesar(df_all, lineas_log):
    """Filtra el subconjunto de análisis y conserva solo las columnas necesarias."""
    df = df_all.copy()
    for col in ["color", "payment", "pickup_borough", "dropoff_borough"]:
        df[col] = df[col].astype("string").str.strip()

    emitir("=== PREPROCESAMIENTO ===", lineas_log)
    emitir(f"Registros iniciales: {len(df)}", lineas_log)

    df = df[df["color"] == "yellow"]
    emitir(f"Taxis amarillos: {len(df)}", lineas_log)

    df = df[df["payment"].isin(PAGOS)]
    emitir(f"Con método de pago válido (credit card / cash): {len(df)}", lineas_log)

    df = df[df["pickup_borough"].notna() & df["dropoff_borough"].notna()]
    emitir(f"Con distrito de origen y destino: {len(df)}", lineas_log)

    df = df[df["pickup_borough"] == df["dropoff_borough"]]
    emitir(f"Viajes intra-distritales: {len(df)}", lineas_log)

    df = df[df["pickup_borough"].isin(DISTRITOS)]
    emitir(f"Solo Manhattan y Queens: {len(df)}", lineas_log)

    return df[["pickup_borough", "payment"]].copy()


def emitir(texto, lineas_log):
    """Imprime en consola y acumula en el log de verificación."""
    print(texto)
    lineas_log.append(texto)


def estilizar_ejes(ax):
    """Aplica estilo limpio de publicación."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def graficar_barras_agrupadas(p_m, p_q, x_m, x_q, n_m, n_q, ruta_fig):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(2)
    w = 0.35
    pct_t = [p_m * 100, p_q * 100]
    pct_c = [(1 - p_m) * 100, (1 - p_q) * 100]
    n_t, n_c = [x_m, x_q], [n_m - x_m, n_q - x_q]
    b1 = ax.bar(x - w / 2, pct_t, w, label="Tarjeta de crédito", color="#2563EB")
    b2 = ax.bar(x + w / 2, pct_c, w, label="Efectivo", color="#94A3B8")
    for barras, ns in ((b1, n_t), (b2, n_c)):
        for bar, n in zip(barras, ns):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{h:.1f} %\n(n = {n})",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Manhattan (n = {n_m})", f"Queens (n = {n_q})"])
    ax.set_xlabel("Distrito de origen")
    ax.set_ylabel("Porcentaje de viajes dentro del distrito (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Método de pago por distrito de origen (viajes intra-distritales)")
    ax.legend(frameon=False)
    estilizar_ejes(ax)
    plt.tight_layout()
    plt.savefig(ruta_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def graficar_barras_apiladas_100(p_m, p_q, x_m, x_q, n_m, n_q, ruta_fig):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    x = np.arange(2)
    w = 0.45
    pct_t = np.array([p_m, p_q]) * 100
    pct_c = np.array([1 - p_m, 1 - p_q]) * 100
    n_t = [x_m, x_q]
    n_c = [n_m - x_m, n_q - x_q]

    ax.bar(x, pct_t, w, label="Tarjeta de crédito", color="#2563EB")
    ax.bar(x, pct_c, w, bottom=pct_t, label="Efectivo", color="#94A3B8")

    for i in range(2):
        if pct_t[i] >= 12:
            ax.text(x[i], pct_t[i] / 2, f"{pct_t[i]:.1f} %\n(n = {n_t[i]})",
                    ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if pct_c[i] >= 12:
            ax.text(x[i], pct_t[i] + pct_c[i] / 2, f"{pct_c[i]:.1f} %\n(n = {n_c[i]})",
                    ha="center", va="center", color="#0F172A", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Manhattan (n = {n_m})", f"Queens (n = {n_q})"])
    ax.set_xlabel("Distrito de origen")
    ax.set_ylabel("Composición porcentual (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Composición porcentual del método de pago por distrito")
    ax.legend(frameon=False, loc="upper right")
    estilizar_ejes(ax)
    plt.tight_layout()
    plt.savefig(ruta_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def graficar_lollipop_tarjeta(p_m, p_q, p_pool, x_m, x_q, n_m, n_q, ruta_fig):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    grupos = [f"Queens\n(n = {n_q})", f"Manhattan\n(n = {n_m})"]
    vals = [p_q * 100, p_m * 100]
    counts = [f"{x_q}/{n_q}", f"{x_m}/{n_m}"]
    y = np.arange(len(grupos))

    ax.axvline(p_pool * 100, color="#DC2626", linestyle="--", linewidth=1.2,
               label=f"Proporción global ({p_pool * 100:.1f} %)")
    ax.hlines(y=y, xmin=0, xmax=vals, color="#64748B", linewidth=2.5)
    ax.scatter(vals, y, color="#2563EB", s=90, zorder=3)

    for yi, v_pct, cnt in zip(y, vals, counts):
        ax.text(v_pct + 1.5, yi, f"{v_pct:.1f} % ({cnt})",
                va="center", ha="left", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(grupos)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Viajes pagados con tarjeta de crédito (%)")
    ax.set_title("Proporción de pagos con tarjeta frente al promedio global")
    ax.legend(frameon=False, loc="lower right")
    estilizar_ejes(ax)
    plt.tight_layout()
    plt.savefig(ruta_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def graficar_mosaico(p_m, p_q, x_m, x_q, n_m, n_q, N, ruta_fig):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    w_m = n_m / N
    w_q = n_q / N
    gap = 0.015

    ax.add_patch(Rectangle((0.0, 0.0), w_m - gap / 2, p_m,
                             facecolor="#2563EB", edgecolor="white", linewidth=1.5))
    ax.add_patch(Rectangle((0.0, p_m), w_m - gap / 2, 1.0 - p_m,
                             facecolor="#94A3B8", edgecolor="white", linewidth=1.5))

    x0_q = w_m + gap / 2
    ax.add_patch(Rectangle((x0_q, 0.0), w_q - gap / 2, p_q,
                             facecolor="#2563EB", edgecolor="white", linewidth=1.5))
    ax.add_patch(Rectangle((x0_q, p_q), w_q - gap / 2, 1.0 - p_q,
                             facecolor="#94A3B8", edgecolor="white", linewidth=1.5))

    ax.text((w_m - gap / 2) / 2, p_m / 2,
            f"Tarjeta\n{p_m * 100:.1f} %\n(n={x_m})",
            ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    if 1.0 - p_m >= 0.14:
        ax.text((w_m - gap / 2) / 2, p_m + (1.0 - p_m) / 2,
                f"Efectivo: {(1 - p_m) * 100:.1f} % (n={n_m - x_m})",
                ha="center", va="center", color="#0F172A", fontsize=8.5, fontweight="bold")

    ax.text(x0_q + (w_q - gap / 2) / 2, 1.03,
            f"Queens\n({w_q * 100:.1f} % del total)",
            ha="center", va="bottom", fontsize=8.5)
    ax.text((w_m - gap / 2) / 2, 1.03,
            f"Manhattan ({w_m * 100:.1f} % del total)",
            ha="center", va="bottom", fontsize=8.5)

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.16)
    ax.set_xticks([])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_ylabel("Proporción dentro de cada distrito")
    ax.set_title("Gráfico de mosaico: tamaño relativo del distrito y método de pago")

    leyenda_items = [
        Rectangle((0, 0), 1, 1, facecolor="#2563EB", label="Tarjeta de crédito"),
        Rectangle((0, 0), 1, 1, facecolor="#94A3B8", label="Efectivo"),
    ]
    ax.legend(handles=leyenda_items, frameon=False, loc="lower right")
    estilizar_ejes(ax)
    plt.tight_layout()
    plt.savefig(ruta_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    lineas_log = []
    ruta_csv = encontrar_archivo("taxis.csv")
    try:
        salida = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        salida = os.getcwd()

    df = preprocesar(pd.read_csv(ruta_csv), lineas_log)
    if df.empty:
        print("ADVERTENCIA: el subconjunto filtrado está vacío.")
        sys.exit(1)

    # ---------------- 1. Descriptiva ----------------
    ct = pd.crosstab(df["pickup_borough"], df["payment"]).reindex(
        index=DISTRITOS, columns=PAGOS, fill_value=0
    )
    N = int(ct.values.sum())
    n_m, n_q = int(ct.loc["Manhattan"].sum()), int(ct.loc["Queens"].sum())
    x_m, x_q = int(ct.loc["Manhattan", "credit card"]), int(ct.loc["Queens", "credit card"])
    c_m, c_q = int(ct.loc["Manhattan", "cash"]), int(ct.loc["Queens", "cash"])
    tot_cc, tot_cash = int(ct["credit card"].sum()), int(ct["cash"].sum())
    p_m, p_q = x_m / n_m, x_q / n_q

    filas = []
    for d in DISTRITOS:
        t, c = int(ct.loc[d, "credit card"]), int(ct.loc[d, "cash"])
        filas.append({"Distrito de origen": d,
                      "Tarjeta de crédito (n / %)": f"{t} ({t / (t + c) * 100:.2f} %)",
                      "Efectivo (n / %)": f"{c} ({c / (t + c) * 100:.2f} %)",
                      "Total (n)": t + c})
    filas.append({"Distrito de origen": "Total",
                  "Tarjeta de crédito (n / %)": f"{tot_cc} ({tot_cc / N * 100:.2f} %)",
                  "Efectivo (n / %)": f"{tot_cash} ({tot_cash / N * 100:.2f} %)",
                  "Total (n)": N})
    tabla = pd.DataFrame(filas)
    ruta_tabla = os.path.join(salida, "tabla_resultados.csv")
    tabla.to_csv(ruta_tabla, index=False)

    emitir("\n=== ESTADÍSTICA DESCRIPTIVA (tabla de contingencia 2x2) ===", lineas_log)
    emitir(tabla.to_string(index=False), lineas_log)
    emitir("\n--- Desglose de celdas y marginales para verificación ---", lineas_log)
    emitir(f"Manhattan credit card = {x_m} | Manhattan cash = {c_m} | Fila Manhattan (n_M) = {n_m}", lineas_log)
    emitir(f"Queens credit card    = {x_q} | Queens cash    = {c_q} | Fila Queens (n_Q)    = {n_q}", lineas_log)
    emitir(f"Columna credit card   = {tot_cc} | Columna cash  = {tot_cash} | Total general (N)  = {N}", lineas_log)
    emitir(f"p_hat_Manhattan = {x_m}/{n_m} = {p_m:.6f} ({p_m * 100:.2f} %)", lineas_log)
    emitir(f"p_hat_Queens    = {x_q}/{n_q} = {p_q:.6f} ({p_q * 100:.2f} %)", lineas_log)

    # ---------------- 2. Supuestos ----------------
    chi2, p_chi2, gl, esperadas = stats.chi2_contingency(ct, correction=False)
    esp = pd.DataFrame(esperadas, index=DISTRITOS, columns=PAGOS)
    emitir("\n=== VERIFICACIÓN DE SUPUESTOS ===", lineas_log)
    emitir("Frecuencias esperadas bajo H0 (E_ij = (total_fila * total_col) / N):", lineas_log)
    emitir(esp.round(4).to_string(), lineas_log)
    for d in DISTRITOS:
        for p in PAGOS:
            obs_val = int(ct.loc[d, p])
            esp_val = float(esp.loc[d, p])
            emitir(f"  Celda [{d}, {p}]: O = {obs_val}, E = {esp_val:.4f}, (O - E) = {obs_val - esp_val:.4f}", lineas_log)

    min_esp = esperadas.min()
    emitir(f"Mínima frecuencia esperada: {min_esp:.4f} -> "
           f"{'cumple (>= 5): chi-cuadrado válido' if min_esp >= 5 else 'NO cumple (>= 5)'}", lineas_log)
    min_obs = min(n_m, n_q)
    emitir(f"Mínimo tamaño de grupo: {min_obs} -> "
           f"{'cumple (>= 10) para la prueba z' if min_obs >= 10 else 'NO cumple'}", lineas_log)
    emitir("Independencia: grupos mutuamente excluyentes; un viaje = una observación (por diseño).", lineas_log)

    # ---------------- 3. Pruebas ----------------
    p_pool = (x_m + x_q) / N
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_m + 1 / n_q))
    z = (p_m - p_q) / se_pool
    p_z = 2 * stats.norm.sf(abs(z))

    emitir("\n=== PRUEBAS DE HIPÓTESIS (bilaterales, alpha = %.2f) ===" % ALPHA, lineas_log)
    emitir("--- Valores intermedios de la prueba z ---", lineas_log)
    emitir(f"  Proporción combinada (p_pool) = ({x_m} + {x_q}) / {N} = {p_pool:.6f}", lineas_log)
    emitir(f"  Error estándar combinado (SE) = {se_pool:.6f}", lineas_log)
    emitir(f"  Estadístico z = ({p_m:.6f} - {p_q:.6f}) / {se_pool:.6f} = {z:.6f}", lineas_log)
    emitir(f"  Verificación z^2 vs chi2: z^2 = {z ** 2:.6f} | chi2 = {chi2:.6f} | dif = {abs(z ** 2 - chi2):.2e}", lineas_log)

    emitir("\n--- Resumen comparativo de pruebas ---", lineas_log)
    resultados = [
        ("Chi-cuadrado de Pearson (principal)", f"chi2 = {chi2:.6f}, gl = {gl}", p_chi2),
        ("z de dos proporciones", f"z = {z:.6f} (z^2 = {z ** 2:.6f})", p_z),
    ]
    for nombre, est, p in resultados:
        decision = "rechaza H0" if p < ALPHA else "no rechaza H0"
        emitir(f"  {nombre}: {est}, p = {p:.6e} -> {decision}", lineas_log)

    decisiones = {p < ALPHA for _, _, p in resultados}
    emitir("Ambas pruebas coinciden en la decisión." if len(decisiones) == 1
           else "ATENCIÓN: las pruebas NO coinciden; discutir en el artículo.", lineas_log)

    # ---------------- 4. Tamaño del efecto ----------------
    delta = p_m - p_q
    se_d = np.sqrt(p_m * (1 - p_m) / n_m + p_q * (1 - p_q) / n_q)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    ic_d_lo, ic_d_hi = delta - zc * se_d, delta + zc * se_d
    v = np.sqrt(chi2 / (N * min(ct.shape[0] - 1, ct.shape[1] - 1)))

    emitir("\n=== TAMAÑO DEL EFECTO Y VERIFICACIÓN DE INTERMEDIOS ===", lineas_log)
    emitir(f"  Valor crítico z (1 - alpha/2) = {zc:.6f}", lineas_log)
    emitir(f"  Diferencia de proporciones (delta = p_M - p_Q) = {delta:.6f} ({delta * 100:.2f} pp)", lineas_log)
    emitir(f"  SE diferencia = {se_d:.6f} -> IC 95 %: {ic_d_lo * 100:.2f} pp a {ic_d_hi * 100:.2f} pp", lineas_log)
    emitir(f"  V de Cramér = sqrt({chi2:.6f} / {N}) = {v:.6f}", lineas_log)

    # ---------------- Figuras ----------------
    ruta_fig_agrup = os.path.join(salida, "porcentajes_metodo_pago_borough.png")
    ruta_fig_apil = os.path.join(salida, "barras_apiladas_100_metodo_pago.png")
    ruta_fig_loll = os.path.join(salida, "lollipop_proporcion_tarjeta.png")
    ruta_fig_mos = os.path.join(salida, "grafico_mosaico_contingencia.png")

    graficar_barras_agrupadas(p_m, p_q, x_m, x_q, n_m, n_q, ruta_fig_agrup)
    graficar_barras_apiladas_100(p_m, p_q, x_m, x_q, n_m, n_q, ruta_fig_apil)
    graficar_lollipop_tarjeta(p_m, p_q, p_pool, x_m, x_q, n_m, n_q, ruta_fig_loll)
    graficar_mosaico(p_m, p_q, x_m, x_q, n_m, n_q, N, ruta_fig_mos)

    ruta_log = os.path.join(salida, "resumen_verificacion.txt")
    with open(ruta_log, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas_log) + "\n")

    print("\nArchivos generados:")
    for r in (ruta_tabla, ruta_fig_agrup, ruta_fig_apil, ruta_fig_loll, ruta_fig_mos, ruta_log):
        print(f" - {r}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR durante la ejecución: {e}")
        sys.exit(1)