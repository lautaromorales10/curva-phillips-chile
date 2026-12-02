"""Paso 11. Pruebas complementarias solicitadas en la revisión de la memoria:
  A. Pruebas de raíz unitaria adicionales: Phillips-Perron (1988), DF-GLS (Elliott, Rothenberg y Stock, 1996)
     y Zivot-Andrews (1992), con valores críticos simulados por Monte Carlo para el tamaño exacto de cada muestra.
  B. Cointegración: entre las series de hombres y mujeres (ingreso real por hora, desempleo, educación superior)
     y en las regresiones en niveles, mediante la prueba de la brecha con vector conocido, Engle-Granger (1987) y
     la traza de Johansen (1991), también con valores críticos simulados.
  C. Curva salarial con término de corrección de errores.
  D. Diagnóstico de la Parte I: h de Durbin (1970), Breusch-Godfrey y factores de inflación de varianza (FIV).
  E. Sensibilidad de la Parte I a la medición de la brecha de desempleo (lambda del filtro HP y filtro de Hamilton, 2018).
Salida: resultados/pruebas_adicionales.json y tablas LaTeX en resultados/tablas/."""
import json, runpy
import numpy as np, pandas as pd
from scipy import stats
from config import RES, TEX, BASE, B, SEMILLA
from econometria import ols, wild_t, adf, kpss, newey_west, durbin_watson, filtro_hp

R_MC = 20000                         # réplicas de Monte Carlo para los valores críticos
rng = np.random.default_rng(SEMILLA)


# =========================================================================== Estadísticos
def _det(T, reg):
    return np.ones((T, 1)) if reg == "c" else np.column_stack([np.ones(T), np.arange(1, T + 1)])


def adf_t(x, reg="c", lags=0):
    """t de Dickey-Fuller aumentada (reg = 'n' sin términos determinísticos, 'c' o 'ct')."""
    x = np.asarray(x, float); dx = np.diff(x); y = dx[lags:]; T = len(y)
    cols = [x[lags:-1]] + [dx[lags - j:-j] for j in range(1, lags + 1)]
    if reg in ("c", "ct"):
        cols.append(np.ones(T))
    if reg == "ct":
        cols.append(np.arange(T, dtype=float))
    X = np.column_stack(cols); XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    s2 = e @ e / (T - X.shape[1])
    return b[0] / np.sqrt(s2 * XtXi[0, 0])


def pp_t(x, reg="c", L=None):
    """Estadístico Z_t de Phillips y Perron (1988): t de Dickey-Fuller corregido con la varianza de largo
    plazo de los residuos (ventana de Bartlett con L rezagos)."""
    x = np.asarray(x, float); y = x[1:]; T = len(y)
    L = int(np.floor(4 * (T / 100) ** (2 / 9))) if L is None else L
    X = np.column_stack([x[:-1], _det(T, reg)])
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    s2 = e @ e / (T - X.shape[1]); se = np.sqrt(s2 * XtXi[0, 0]); t = (b[0] - 1) / se
    g0 = e @ e / T
    lam2 = g0 + 2 * sum((1 - j / (L + 1)) * (e[j:] @ e[:-j]) / T for j in range(1, L + 1))
    return np.sqrt(g0 / lam2) * t - 0.5 * (lam2 - g0) / np.sqrt(lam2) * T * se / np.sqrt(s2)


def dfgls_t(x, reg="c", lags=0):
    """DF-GLS de Elliott, Rothenberg y Stock (1996): elimina la tendencia por MCG con
    cuasi-diferencias (c = -7 con constante; -13,5 con tendencia) y aplica la ADF sin términos determinísticos."""
    x = np.asarray(x, float); T = len(x)
    a = 1 + (-7.0 if reg == "c" else -13.5) / T
    z = _det(T, reg)
    xq = np.r_[x[0], x[1:] - a * x[:-1]]; zq = np.vstack([z[0], z[1:] - a * z[:-1]])
    beta = np.linalg.lstsq(zq, xq, rcond=None)[0]
    return adf_t(x - z @ beta, "n", lags)


def za_t(x, lags=4, trim=0.15):
    """Zivot y Andrews (1992), modelo A: quiebre de nivel en fecha desconocida, con constante y tendencia.
    Devuelve el mínimo del estadístico t de raíz unitaria y el índice del quiebre."""
    x = np.asarray(x, float); dx = np.diff(x); y = dx[lags:]; T = len(y); n = len(x)
    base = [x[lags:-1]] + [dx[lags - j:-j] for j in range(1, lags + 1)] + [np.ones(T), np.arange(T, dtype=float)]
    mejor = (np.inf, None)
    for tb in range(int(trim * n), int((1 - trim) * n)):
        du = (np.arange(lags + 1, n) > tb).astype(float)
        X = np.column_stack(base + [du]); XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
        t = b[0] / np.sqrt(e @ e / (T - X.shape[1]) * XtXi[0, 0])
        if t < mejor[0]:
            mejor = (t, tb)
    return mejor


def eg_t(y, X, lags=0):
    """Engle y Granger (1987): ADF sin términos determinísticos sobre los residuos de la regresión en niveles."""
    Z = np.column_stack([np.ones(len(y)), X]); e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return adf_t(e, "n", lags)


def johansen_traza(Y):
    """Traza de Johansen (1991) en un VAR(1) en niveles con constante no restringida: estadísticos para
    H0: r = 0 y H0: r <= 1 (dos variables)."""
    Y = np.asarray(Y, float); dY = np.diff(Y, axis=0); Yl = Y[:-1]; T = len(dY)
    R0 = dY - dY.mean(0); R1 = Yl - Yl.mean(0)
    S00, S11, S01 = R0.T @ R0 / T, R1.T @ R1 / T, R0.T @ R1 / T
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S01.T) @ np.linalg.solve(S00, S01)).real)[::-1]
    lam = np.clip(lam, 0, 1 - 1e-12)
    return [-T * np.log(1 - lam[r:]).sum() for r in range(Y.shape[1])]


# =========================================================================== Valores críticos simulados
def critico(fun, gen, cola="izq"):
    """Percentiles 1, 5 y 10% de 'fun' aplicada a R_MC series generadas bajo la hipótesis nula."""
    v = np.array([fun(gen()) for _ in range(R_MC)])
    q = {1: 1, 5: 5, 10: 10} if cola == "izq" else {1: 99, 5: 95, 10: 90}
    return {k: float(np.percentile(v, p)) for k, p in q.items()}


def paseo(T, deriva=0.0):
    return np.cumsum(deriva + rng.standard_normal(T))


def est(t, c, cola="izq"):
    if cola == "izq":
        return "***" if t < c[1] else "**" if t < c[5] else "*" if t < c[10] else ""
    return "***" if t > c[1] else "**" if t > c[5] else "*" if t > c[10] else ""


out = {}
# =========================================================================== A. Raíz unitaria, Parte II (anual)
b = pd.read_csv(RES / BASE).sort_values(["sexo", "anio"])
b["lw"] = np.log(b.salario_real_hora)
H, M = b[b.sexo == 0].set_index("anio"), b[b.sexo == 1].set_index("anio")
SERIES_A = [("Tasa de desocupación", "H", H.desempleo, "c"), ("Tasa de desocupación", "M", M.desempleo, "c"),
            ("Inflación", "--", H.inflacion, "c"),
            ("Educación superior", "H", H.educ_sup, "ct"), ("Educación superior", "M", M.educ_sup, "ct"),
            ("Log. ingreso real por hora", "H", H.lw, "ct"), ("Log. ingreso real por hora", "M", M.lw, "ct")]
cv_cache = {}


def cvs(T, reg, lags_df=0):
    k = (T, reg, lags_df)
    if k not in cv_cache:
        cv_cache[k] = dict(pp=critico(lambda x: pp_t(x, reg), lambda: paseo(T)),
                           dfgls=critico(lambda x: dfgls_t(x, reg, lags_df), lambda: paseo(T)))
    return cv_cache[k]


filas = []
for nom, sx, s, reg in SERIES_A:
    for forma, x, r in (("Nivel", s.values, reg), ("Diferencia", np.diff(s.values), "c")):
        c = cvs(len(x), r)
        pp, dg = pp_t(x, r), dfgls_t(x, r)
        t_adf, c_adf = adf(x, r)
        filas.append(dict(serie=nom, sexo=sx, forma=forma, det=r, T=len(x), adf=t_adf, adf_c5=c_adf[5],
                          pp=pp, pp_c=c["pp"], dfgls=dg, dfgls_c=c["dfgls"], kpss=kpss(x, r)[0]))
out["raiz_anual"] = filas
print("\n===== A1. Raíz unitaria, series anuales (Parte II) =====")
for f in filas:
    print(f"{f['serie'][:22]:22s} {f['sexo']:2s} {f['forma']:10s} {f['det']:2s} T={f['T']:2d} | ADF {f['adf']:6.2f} | "
          f"PP {f['pp']:6.2f} (5%: {f['pp_c'][5]:6.2f}){est(f['pp'], f['pp_c'])} | "
          f"DF-GLS {f['dfgls']:6.2f} (5%: {f['dfgls_c'][5]:6.2f}){est(f['dfgls'], f['dfgls_c'])}")

# =========================================================================== A. Raíz unitaria, Parte I (trimestral)
g = runpy.run_path("10_curva_macro.py", run_name="macro")       # reconstruye la base trimestral y las funciones
q, INI, FIN = g["q"], g["INI"], g["FIN"]
SERIES_Q = [("Inflación", "pi"), ("Expectativa formada un año antes", "pie_a"), ("Inflación no anticipada", "sorpresa"),
            ("Variación de la inflación", "acel"), ("Tasa de desocupación", "u"), ("Brecha de desempleo", "brecha")]
Tq = len(q.loc[INI:FIN])
cq = dict(pp=critico(lambda x: pp_t(x, "c"), lambda: paseo(Tq)),
          dfgls=critico(lambda x: dfgls_t(x, "c", 4), lambda: paseo(Tq)))
R_ZA = R_MC
cq["za"] = {k: float(v) for k, v in zip((1, 5, 10), np.percentile([za_t(paseo(Tq))[0] for _ in range(R_ZA // 4)], [1, 5, 10]))}
filas = []
for nom, v in SERIES_Q:
    x = q.loc[INI:FIN, v].values
    zt, tb = za_t(x)
    filas.append(dict(serie=nom, v=v, T=len(x), pp=pp_t(x, "c"), dfgls=dfgls_t(x, "c", 4), za=zt,
                      za_quiebre=str(q.loc[INI:FIN].index[tb])))
out["raiz_trimestral"] = dict(series=filas, criticos=cq)
print("\n===== A2. Raíz unitaria, series trimestrales (Parte I) =====")
print("críticos 5%: PP", round(cq["pp"][5], 2), "DF-GLS", round(cq["dfgls"][5], 2), "ZA", round(cq["za"][5], 2))
for f in filas:
    print(f"{f['serie'][:30]:30s} PP {f['pp']:6.2f}{est(f['pp'], cq['pp']):3s} DF-GLS {f['dfgls']:6.2f}{est(f['dfgls'], cq['dfgls']):3s} "
          f"ZA {f['za']:6.2f}{est(f['za'], cq['za']):3s} (quiebre {f['za_quiebre']})")

# =========================================================================== B. Cointegración
print("\n===== B. Cointegración =====")
co = {}
T = len(H)
for nom, a_h, a_m in (("Log. ingreso real por hora", H.lw, M.lw), ("Tasa de desocupación", H.desempleo, M.desempleo),
                      ("Educación superior", H.educ_sup, M.educ_sup)):
    gap = (a_m - a_h).values
    t_gap, c_gap = adf(gap, "c")
    der = np.mean(np.diff(np.column_stack([a_h, a_m]), axis=0), axis=0)
    gen2 = lambda: np.column_stack([paseo(T, der[0] / np.std(np.diff(a_h))), paseo(T, der[1] / np.std(np.diff(a_m)))])
    c_eg = critico(lambda Y: eg_t(Y[:, 1], Y[:, [0]]), gen2)
    sims = np.array([johansen_traza(gen2()) for _ in range(R_MC)])
    c_j0 = {k: float(np.percentile(sims[:, 0], 100 - k)) for k in (1, 5, 10)}
    c_j1 = {k: float(np.percentile(sims[:, 1], 100 - k)) for k in (1, 5, 10)}
    eg_mh, eg_hm = eg_t(a_m.values, a_h.values[:, None]), eg_t(a_h.values, a_m.values[:, None])
    tr = johansen_traza(np.column_stack([a_h, a_m]))
    beta = np.polyfit(a_h.values, a_m.values, 1)[0]
    co[nom] = dict(gap_adf=t_gap, gap_c=c_gap, gap_kpss=kpss(gap, "c")[0], gap_pp=pp_t(gap, "c"),
                   eg_mh=eg_mh, eg_hm=eg_hm, eg_c=c_eg, beta=beta, traza0=tr[0], traza1=tr[1], traza0_c=c_j0, traza1_c=c_j1,
                   corr_dif=float(np.corrcoef(np.diff(a_h), np.diff(a_m))[0, 1]))
    o = co[nom]
    print(f"{nom}: brecha ADF {t_gap:.2f} (5%: {c_gap[5]:.2f}){est(t_gap, c_gap)} KPSS {o['gap_kpss']:.3f} PP {o['gap_pp']:.2f} | "
          f"EG M~H {eg_mh:.2f} H~M {eg_hm:.2f} (5%: {c_eg[5]:.2f}) beta {beta:.2f} | traza r=0 {tr[0]:.2f} (5%: {c_j0[5]:.2f}){est(tr[0], c_j0, 'der')} "
          f"r<=1 {tr[1]:.2f} (5%: {c_j1[5]:.2f}) | corr. de las variaciones {o['corr_dif']:.2f}")

# Regresiones en niveles de la Parte II, por sexo: desempleo ~ inflación (+ educación superior)
for sx, D in (("H", H), ("M", M)):
    for nom, X in (("U ~ pi", D[["inflacion"]].values), ("U ~ pi + E", D[["inflacion", "educ_sup"]].values)):
        k = X.shape[1]
        sd = np.std(np.diff(X, axis=0), axis=0); dr = np.mean(np.diff(X, axis=0), axis=0) / sd
        gen = lambda: np.column_stack([paseo(T)] + [paseo(T, dr[j]) for j in range(k)])
        c = critico(lambda Y: eg_t(Y[:, 0], Y[:, 1:]), gen)
        t = eg_t(D.desempleo.values, X)
        co[f"{nom} ({sx})"] = dict(eg=t, eg_c=c)
        print(f"Niveles {nom} ({sx}): EG {t:.2f} (5%: {c[5]:.2f}){est(t, c)}")
# Parte I en niveles: inflación ~ expectativa + desocupación (formulación aumentada en niveles)
Xq = q.loc[INI:FIN, ["pie_a", "u"]].values; yq = q.loc[INI:FIN, "pi"].values
cq_eg = critico(lambda Y: eg_t(Y[:, 0], Y[:, 1:], 4), lambda: np.column_stack([paseo(Tq) for _ in range(3)]))
t = eg_t(yq, Xq, 4); co["pi ~ pie + U (trimestral)"] = dict(eg=t, eg_c=cq_eg)
print(f"Parte I, pi ~ pie + U: EG {t:.2f} (5%: {cq_eg[5]:.2f}){est(t, cq_eg)}")
out["cointegracion"] = co

# =========================================================================== C. Curva salarial con corrección de errores
print("\n===== C. Curva salarial con término de corrección de errores =====")
bb = b.copy()
z = (M.lw - H.lw); bb["ect"] = bb.anio.map(z.shift(1) - z.mean())          # brecha salarial (log) rezagada, centrada
bb["ect_x_sexo"] = bb.ect * bb.sexo
bb["desempleo_x_sexo"] = bb.desempleo * bb.sexo
for a in (2019, 2020, 2021):
    bb[f"d{a}"] = (bb.anio == a).astype(int)
DD = ["d2019", "d2020", "d2021"]
ecm = {}
for etq, xs in (("base", ["desempleo", "desempleo_x_sexo", "sexo"] + DD),
                ("ecm", ["desempleo", "desempleo_x_sexo", "ect", "ect_x_sexo", "sexo"] + DD)):
    d = bb.dropna(subset=["d_salario"] + xs)
    X = np.column_stack([np.ones(len(d))] + [d[x].values for x in xs]); Y = d.d_salario.values; gr = d.anio.values
    r = ols(Y, X, cluster=gr)
    def pv(pesos):
        R = np.zeros(X.shape[1])
        for v, w in pesos.items():
            R[1 + xs.index(v)] = w
        return float(R @ r["b"]), wild_t(X, Y, gr, R, rng, B)[1]
    res_ = dict(n=int(r["n"]), r2a=float(r["r2a"]), h=pv({"desempleo": 1}), m=pv({"desempleo": 1, "desempleo_x_sexo": 1}))
    if etq == "ecm":
        res_["ect_h"] = pv({"ect": 1}); res_["ect_m"] = pv({"ect": 1, "ect_x_sexo": 1})
    ecm[etq] = res_
    print(etq, {k: (tuple(round(x, 3) for x in v) if isinstance(v, tuple) else round(v, 3)) for k, v in res_.items()})
out["ecm_salarial"] = ecm

# =========================================================================== D. Diagnóstico de la Parte I
print("\n===== D. h de Durbin, Breusch-Godfrey y FIV (Parte I) =====")
FORM, CTR, DUM, estimar = g["FORM"], g["CTR"], g["DUM"], g["estimar"]


def diagnostico(y, xs, rezago_dep=None):
    dd = q.loc[INI:FIN, [y] + xs].dropna()
    X = np.column_stack([np.ones(len(dd))] + [dd[x].values for x in xs]); Y = dd[y].values; n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X); bb_ = XtXi @ X.T @ Y; e = Y - X @ bb_; s2 = e @ e / (n - k)
    d = durbin_watson(e); o = dict(dw=d)
    if rezago_dep:
        v = s2 * XtXi[1 + xs.index(rezago_dep), 1 + xs.index(rezago_dep)]
        o["h"] = float((1 - d / 2) * np.sqrt(n / (1 - n * v))) if n * v < 1 else None
        o["h_p"] = float(2 * stats.norm.sf(abs(o["h"]))) if o["h"] is not None else None
    for p in (1, 4):                                           # Breusch-Godfrey de orden p
        E = np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in range(1, p + 1)])
        Za = np.column_stack([X, E]); u = e - Za @ np.linalg.lstsq(Za, e, rcond=None)[0]
        lm = n * (1 - (u @ u) / ((e - e.mean()) @ (e - e.mean())))
        o[f"bg{p}"] = float(lm); o[f"bg{p}_p"] = float(stats.chi2.sf(lm, p))
    fiv = {}
    for j, x in enumerate(xs):                                 # FIV = 1 / (1 - R2_j)
        if x in DUM:
            continue
        Xo = np.delete(X, 1 + j, axis=1); xj = X[:, 1 + j]
        u = xj - Xo @ np.linalg.lstsq(Xo, xj, rcond=None)[0]
        fiv[x] = float(1 / ((u @ u) / ((xj - xj.mean()) @ (xj - xj.mean()))))
    o["fiv"] = fiv
    return o


diag = {}
for nombre, (y, xs, h) in FORM.items():
    diag[nombre] = diagnostico(y, xs + [h] + CTR + DUM, "pi_l1" if nombre == "hibrida" else None)
diag["lucas"] = diagnostico("brecha", ["sorpresa", "brecha_l1"] + DUM, "brecha_l1")
for k, o in diag.items():
    hs = f" h {o['h']:.2f} (p {o['h_p']:.3f})" if o.get("h") is not None else ""
    print(f"{k:16s} DW {o['dw']:.2f}{hs} | BG(1) p {o['bg1_p']:.3f} BG(4) p {o['bg4_p']:.3f} | FIV máx {max(o['fiv'].values()):.2f} "
          f"({max(o['fiv'], key=o['fiv'].get)}); brecha {o['fiv'].get('brecha', float('nan')):.2f}")
out["diagnostico_macro"] = diag

# FIV de la Parte II (modelos en diferencias), por sexo para evitar el efecto mecánico de las interacciones
fiv2 = {}
for sx, D in (("H", H), ("M", M)):
    d = D.assign(d2019=(D.index == 2019) * 1, d2020=(D.index == 2020) * 1, d2021=(D.index == 2021) * 1).dropna(subset=["d_desempleo"])
    X = d[["d_inflacion", "d_educ_sup", "d2019", "d2020", "d2021"]].values; Xc = np.column_stack([np.ones(len(d)), X])
    f = {}
    for j, v in enumerate(["d_inflacion", "d_educ_sup"]):
        Xo = np.delete(Xc, 1 + j, axis=1); xj = Xc[:, 1 + j]; u = xj - Xo @ np.linalg.lstsq(Xo, xj, rcond=None)[0]
        f[v] = float((xj - xj.mean()) @ (xj - xj.mean()) / (u @ u))
    fiv2[sx] = f
out["fiv_parte2"] = fiv2
print("FIV Parte II (diferencias):", {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in fiv2.items()})

# =========================================================================== E. Medición de la brecha de desempleo
print("\n===== E. Sensibilidad a la brecha de desempleo (Parte I) =====")
brecha_hp, con_post, resumen = g["brecha_hp"], g["con_post"], g["resumen"]


def hamilton(u, h=8, p=4):
    """Filtro de Hamilton (2018): residuo de la regresión de u_{t+h} sobre u_t, ..., u_{t-p+1}."""
    df = pd.DataFrame({"y": u})
    for j in range(p):
        df[f"l{j}"] = u.shift(h + j)
    d = df.dropna(); X = np.column_stack([np.ones(len(d))] + [d[f"l{j}"].values for j in range(p)])
    return pd.Series(d.y.values - X @ np.linalg.lstsq(X, d.y.values, rcond=None)[0], index=d.index)


def hamilton_interp(u, h=8, p=4, interp=("2020Q2", "2021Q1")):
    """Filtro de Hamilton con el mismo tratamiento de la pandemia que el filtro HP: la regresión se estima con
    los trimestres de 2020Q2-2021Q1 interpolados, y la brecha es la desocupación observada menos el valor ajustado."""
    ui = u.copy(); ui.loc[interp[0]:interp[1]] = np.nan; ui = ui.interpolate()
    df = pd.DataFrame({"y": ui, "obs": u})
    for j in range(p):
        df[f"l{j}"] = ui.shift(h + j)
    d = df.dropna(); X = np.column_stack([np.ones(len(d))] + [d[f"l{j}"].values for j in range(p)])
    return pd.Series(d.obs.values - X @ np.linalg.lstsq(X, d.y.values, rcond=None)[0], index=d.index)


sens = {}
for etq, serie in [("HP, lambda = 400", brecha_hp(q.u, INI, "2026Q2", ("2020Q2", "2021Q1"), 400)),
                   ("HP, lambda = 1.600 (base)", q.brecha),
                   ("HP, lambda = 6.400", brecha_hp(q.u, INI, "2026Q2", ("2020Q2", "2021Q1"), 6400)),
                   ("HP sin interpolar la pandemia", pd.Series(q.u.loc[INI:"2026Q2"].values - filtro_hp(q.u.loc[INI:"2026Q2"].values, 1600), index=q.loc[INI:"2026Q2"].index)),
                   ("Filtro de Hamilton (2018)", hamilton(q.u.loc[INI:"2026Q2"])),
                   ("Filtro de Hamilton, pandemia interpolada", hamilton_interp(q.u.loc[INI:"2026Q2"]))]:
    qq = q.copy(); qq["brecha"] = serie
    ini = str(serie.dropna().index[0])
    trad = resumen(estimar(qq, "pi", ["brecha"] + CTR + DUM, g["L_T"], ini), "brecha")["pendiente"]
    hib = resumen(estimar(qq, "pi", ["pie_l1", "pi_l1", "brecha"] + CTR + DUM, g["L_T"], ini), "brecha")["pendiente"]
    post = con_post(qq, "pi", ["pie_l1", "pi_l1"], "brecha", "2022Q1", g["L_T"], ini)
    sens[etq] = dict(ini=ini, n=post["n"], trad=trad, hib=hib, antes=post["antes"], despues=post["despues"],
                     corr_base=float(np.corrcoef(serie.loc[ini:FIN], q.brecha.loc[ini:FIN])[0, 1]))
    s = sens[etq]
    print(f"{etq:32s} desde {ini} n={s['n']} corr {s['corr_base']:.2f} | trad {trad['b']:6.3f} (p {trad['p']:.3f}) | "
          f"híbrida {hib['b']:6.3f} (p {hib['p']:.3f}) | antes {s['antes']['b']:6.3f} después {s['despues']['b']:6.3f} (p {s['despues']['p']:.3f})")
out["brecha_alternativa"] = sens

# Formulación híbrida con cuatro rezagos de la inflación: reduce la autocorrelación inducida por el traslape de las
# variaciones en doce meses, que sesga el coeficiente de la inflación rezagada cuando los errores están correlacionados
qq = q.copy()
for j in (2, 3, 4):
    qq[f"pi_l{j}"] = qq.pi.shift(j)
X4 = ["pie_l1", "pi_l1", "pi_l2", "pi_l3", "pi_l4"]
g["q"] = qq
r4 = resumen(estimar(qq, "pi", X4 + ["brecha"] + CTR + DUM, g["L_T"]), "brecha")["pendiente"]
p4 = con_post(qq, "pi", X4, "brecha", "2022Q1", g["L_T"])
q_bak = q; q = qq
d4 = diagnostico("pi", X4 + ["brecha"] + CTR + DUM, "pi_l1"); q = q_bak
out["hibrida_4_rezagos"] = dict(pendiente=r4, antes=p4["antes"], despues=p4["despues"], dw=d4["dw"], h=d4.get("h"),
                                h_p=d4.get("h_p"), bg4_p=d4["bg4_p"])
print(f"Híbrida con 4 rezagos: pendiente {r4['b']:.3f} (p {r4['p']:.3f}) | después {p4['despues']['b']:.3f} (p {p4['despues']['p']:.3f}) | "
      f"DW {d4['dw']:.2f} h {d4.get('h')} BG(4) p {d4['bg4_p']:.3f}")


# =========================================================================== F. No linealidad polinomial
# La curva original de Phillips es convexa; además de 1/U y de la pendiente por tramos (paso 10), se agrega un
# polinomio de segundo y tercer grado en la brecha de desempleo a la formulación tradicional y a la híbrida.
print("\n===== F. No linealidad polinomial =====")
qq = q.copy(); qq["brecha2"] = qq.brecha ** 2; qq["brecha3"] = qq.brecha ** 3
comb = g["comb"]
poli = {}
for nombre, xs in (("tradicional", []), ("hibrida", ["pie_l1", "pi_l1"])):
    r2 = estimar(qq, "pi", xs + ["brecha", "brecha2"] + CTR + DUM, g["L_T"])
    r3 = estimar(qq, "pi", xs + ["brecha", "brecha2", "brecha3"] + CTR + DUM, g["L_T"])
    R = np.zeros((2, len(r3["b"]))); R[0, r3["xs"].index("brecha2")] = 1; R[1, r3["xs"].index("brecha3")] = 1
    d = R @ r3["b"]; F = float(d @ np.linalg.solve(R @ r3["V"] @ R.T, d) / 2)
    poli[nombre] = dict(cuad=comb(r2, {"brecha2": 1}), lin=comb(r2, {"brecha": 1}), F_cub=F,
                        p_cub=float(stats.f.sf(F, 2, r3["df"])))
    o = poli[nombre]
    print(f"{nombre:12s} brecha {o['lin']['b']:.3f} brecha^2 {o['cuad']['b']:.3f} (p {o['cuad']['p']:.3f}) | "
          f"conjunta grado 2 y 3: F {F:.2f} (p {o['p_cub']:.3f})")
out["polinomial"] = poli


# =========================================================================== Tablas LaTeX
def n2(x, d=2):
    s = f"{x:.{d}f}".replace(".", ",")
    return s.replace("-", "$-$") if s.startswith("-") else s


def m(t, c, cola="izq"):
    e = est(t, c, cola)
    return n2(t) + (f"$^{{{e}}}$" if e else "")


ra = {(f["serie"], f["sexo"], f["forma"]): f for f in out["raiz_anual"]}
filas = []
for nom, sx, s_, reg in SERIES_A:
    for forma in ("Nivel", "Diferencia"):
        f = ra[(nom, sx, forma)]
        sxl = {"H": "Hombres", "M": "Mujeres", "--": "--"}[sx]
        kc = 0.463 if f["det"] == "c" else 0.146
        filas.append(f"{nom} & {sxl} & {forma} & {'C' if f['det'] == 'c' else 'C + T'} & "
                     f"{n2(f['adf'])}{'$^{**}$' if f['adf'] < f['adf_c5'] else ''} & {m(f['pp'], f['pp_c'])} & "
                     f"{m(f['dfgls'], f['dfgls_c'])} & {n2(f['kpss'], 3)}{'$^{**}$' if f['kpss'] > kc else ''} \\\\")
tex = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Pruebas de raíz unitaria y de estacionariedad de las series anuales, 2010--2025}
\label{tab:estacionariedad}
\begin{tabular}{lllcrrrr}
\toprule
Serie & Sexo & Forma & Det. & ADF & PP & DF-GLS & KPSS \\
\midrule
""" + "\n".join(filas) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{minipage}{0.92\linewidth}
\scriptsize \textit{Nota.} ADF, PP y DF-GLS: $H_0$ raíz unitaria; KPSS: $H_0$ estacionariedad. Det.: componentes determinísticos
(C: constante; T: tendencia). ADF sin rezagos, con valores críticos de \citet{mackinnon2010}; PP y DF-GLS con valores críticos
simulados para el tamaño de cada muestra. En la ADF y la KPSS, $^{**}$ indica rechazo al 5\%; en la PP y la DF-GLS,
$^{***}p<0{,}01$; $^{**}p<0{,}05$; $^{*}p<0{,}1$. Fuente: elaboración propia.
\end{minipage}
\end{table}
"""
(TEX / "tabla_raiz_anual.tex").write_text(tex, encoding="utf-8")

# Parte I: ADF y KPSS del paso 10 más PP, DF-GLS y Zivot-Andrews
macro = json.load(open(RES / "macro.json"))["raiz"]
ETQ = {"pi": "Inflación, $\\pi_t$", "pie_a": "Expectativa un año antes, $\\pi^e_{t\\mid t-4}$",
       "sorpresa": "Inflación no anticipada", "acel": "Variación de la inflación, $\\pi_t - \\pi_{t-4}$",
       "u": "Tasa de desocupación, $U_t$", "brecha": "Brecha de desempleo, $\\tilde U_t$"}
filas = []
for f in out["raiz_trimestral"]["series"]:
    a = macro[f["v"]]
    adf_s = n2(a["adf"]) + ("$^{**}$" if a["adf"] < a["adf_c5"] else ("$^{*}$" if a["adf"] < a["adf_c10"] else ""))
    kp = n2(a["kpss"], 3) + ("$^{**}$" if a["kpss"] > a["kpss_c5"] else ("$^{*}$" if a["kpss"] > a["kpss_c10"] else ""))
    za = m(f["za"], cq["za"]) + f" ({f['za_quiebre'].replace('Q', 'T')})"
    filas.append(f"{ETQ[f['v']]} & {adf_s} & {m(f['pp'], cq['pp'])} & {m(f['dfgls'], cq['dfgls'])} & {za} & {kp} \\\\")
tex = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Pruebas de raíz unitaria y de estacionariedad de las series trimestrales, 2010--2025}
\label{tab:macro_raiz}
\begin{tabular}{lccccc}
\toprule
Serie & ADF & PP & DF-GLS & Zivot--Andrews (quiebre) & KPSS \\
\midrule
""" + "\n".join(filas) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{minipage}{0.95\linewidth}
\scriptsize \textit{Nota.} Todas las pruebas con constante; Zivot--Andrews con constante, tendencia y un quiebre de nivel en fecha
desconocida. ADF y DF-GLS con cuatro rezagos. ADF, PP, DF-GLS y Zivot--Andrews: $H_0$ raíz unitaria; KPSS: $H_0$ estacionariedad.
Valores críticos de \citet{mackinnon2010} para la ADF y simulados para 64 observaciones en las demás. $^{***}p<0{,}01$; $^{**}p<0{,}05$;
$^{*}p<0{,}1$. Fuente: elaboración propia.
\end{minipage}
\end{table}
"""
(TEX / "tabla_raiz_trimestral.tex").write_text(tex, encoding="utf-8")

# Cointegración
co = out["cointegracion"]
filas = []
for nom in ("Log. ingreso real por hora", "Tasa de desocupación", "Educación superior"):
    o = co[nom]
    filas.append(f"{nom} & {n2(o['beta'])} & {m(o['gap_adf'], o['gap_c'])} & {n2(o['gap_kpss'], 3)}"
                 f"{'$^{**}$' if o['gap_kpss'] > 0.463 else ''} & {m(min(o['eg_mh'], o['eg_hm']), o['eg_c'])} & "
                 f"{m(o['traza0'], o['traza0_c'], 'der')} & {m(o['traza1'], o['traza1_c'], 'der')} \\\\")
tex = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Pruebas de cointegración entre las series de hombres y mujeres, 2010--2025}
\label{tab:cointegracion}
\begin{tabular}{lcccccc}
\toprule
 & & \multicolumn{2}{c}{Diferencia M -- H} & Engle--Granger & \multicolumn{2}{c}{Traza de Johansen} \\
\cmidrule(lr){3-4}\cmidrule(lr){6-7}
Serie & $\hat\beta$ & ADF & KPSS & ADF residuos & $r = 0$ & $r \leq 1$ \\
\midrule
""" + "\n".join(filas) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{minipage}{0.95\linewidth}
\scriptsize \textit{Nota.} $\hat\beta$: pendiente de la regresión de la serie de mujeres sobre la de hombres. Diferencia M -- H: serie de
mujeres menos serie de hombres, es decir, vector de cointegración $[1, -1]$ conocido; en la ADF, $H_0$ es la ausencia de cointegración,
y en la KPSS, la cointegración. Engle--Granger: el menor de los dos estadísticos según la serie que se usa como dependiente. Johansen:
VAR(1) con constante. Valores críticos simulados para 16 observaciones, salvo la ADF de la diferencia \citep{mackinnon2010}.
$^{***}p<0{,}01$; $^{**}p<0{,}05$; $^{*}p<0{,}1$. Fuente: elaboración propia a partir de INE y Banco Central de Chile.
\end{minipage}
\end{table}
"""
(TEX / "tabla_cointegracion.tex").write_text(tex, encoding="utf-8")


# =========================================================================== Guardar
def a_json(o):
    if isinstance(o, dict):
        return {str(k): a_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [a_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(a_json(out), open(RES / "pruebas_adicionales.json", "w"), indent=1, ensure_ascii=False)
print("\nGuardado:", RES / "pruebas_adicionales.json")
