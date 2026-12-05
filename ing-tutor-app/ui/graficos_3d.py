"""Visualizaciones 3D y de sección transversal para esfuerzos combinados en 3D."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

_COLOR_AZUL_ING = "#1e3a8a"
_COLOR_ROJO = "#dc2626"
_COLOR_VERDE = "#059669"
_COLOR_AMBAR = "#d97706"
_COLOR_GRIS_SUAVE = "#94a3b8"
_COLOR_TEXTO = "#0f172a"
_COLOR_REJILLA = "#e2e8f0"


def _inferir_tramos_pieza(
    origen_corte: np.ndarray,
    e_n: np.ndarray,
    cargas_desglose: list[dict[str, Any]],
) -> list[np.ndarray]:
    """Construye una polilínea representativa de la barra o poste acodado desde el corte hasta las cargas."""
    puntos: list[np.ndarray] = []
    norma_origen = float(np.linalg.norm(origen_corte))
    if norma_origen > 1e-6:
        puntos.append(np.zeros(3, dtype=float))
    puntos.append(origen_corte.copy())

    cargas_con_fuerza = [
        cg for cg in cargas_desglose if cg.get("modo") != "momento" and np.linalg.norm(cg.get("r", [0, 0, 0])) > 1e-9
    ]
    if not cargas_con_fuerza:
        return puntos

    # Tomar el primer brazo como rama principal y proyectar primero sobre el eje de corte (tramo poste)
    r_princ = np.asarray(cargas_con_fuerza[0]["r"], dtype=float)
    comp_n = float(np.dot(r_princ, e_n)) * e_n
    codo = origen_corte + comp_n
    if float(np.linalg.norm(codo - origen_corte)) > 1e-6:
        puntos.append(codo)
    p_fin = origen_corte + r_princ
    if float(np.linalg.norm(p_fin - puntos[-1])) > 1e-6:
        puntos.append(p_fin)

    # Cargas adicionales: trazar brazo desde el codo o corte si se desvía
    for cg in cargas_con_fuerza[1:]:
        p_cg = origen_corte + np.asarray(cg["r"], dtype=float)
        if all(float(np.linalg.norm(p_cg - p_ex)) > 1e-6 for p_ex in puntos):
            puntos.append(codo if float(np.linalg.norm(codo - origen_corte)) > 1e-6 else origen_corte)
            puntos.append(p_cg)

    return puntos


def _contorno_plano_corte(
    origen_corte: np.ndarray,
    e_1: np.ndarray,
    e_2: np.ndarray,
    sec: dict[str, Any],
    factor_sec: float,
    escala_visual: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genera las coordenadas 3D del borde representativo de la sección en el plano de corte."""
    tipo = sec.get("tipo", "circular_maciza")
    dims = sec.get("dimensiones", {})
    if tipo in ("circular_maciza", "circular_hueca"):
        radio_real = 0.5 * float(dims.get("d_o", dims.get("d_ext", dims.get("d", 1.0)))) * factor_sec
        r_vis = max(radio_real, escala_visual * 0.08)
        th = np.linspace(0.0, 2.0 * np.pi, 48)
        c1s = r_vis * np.cos(th)
        c2s = r_vis * np.sin(th)
    elif tipo == "perfil_i":
        h_r = float(dims["h"]) * factor_sec
        bf_r = float(dims["b_f"]) * factor_sec
        tw_r = float(dims["t_w"]) * factor_sec
        hw_r = float(dims["h_w"]) * factor_sec
        esc = max(1.0, (escala_visual * 0.16) / max(h_r, bf_r, 1e-9))
        hh = 0.5 * h_r * esc
        hbf = 0.5 * bf_r * esc
        htw = 0.5 * tw_r * esc
        yw = 0.5 * hw_r * esc
        c1s = np.array([-hbf, hbf, hbf, htw, htw, hbf, hbf, -hbf, -hbf, -htw, -htw, -hbf, -hbf], dtype=float)
        c2s = np.array([-hh, -hh, -yw, -yw, yw, yw, hh, hh, yw, yw, -yw, -yw, -hh], dtype=float)
    elif tipo == "perfil_t":
        bf_r = float(dims["b_f"]) * factor_sec
        tw_r = float(dims["t_w"]) * factor_sec
        y_sup_r = float(dims["y_sup"]) * factor_sec
        y_inf_r = float(dims["y_inf"]) * factor_sec
        y_un_r = float(dims["y_union"]) * factor_sec
        esc = max(1.0, (escala_visual * 0.16) / max(bf_r, y_sup_r - y_inf_r, 1e-9))
        hbf = 0.5 * bf_r * esc
        htw = 0.5 * tw_r * esc
        ys, yi, yu = y_sup_r * esc, y_inf_r * esc, y_un_r * esc
        c1s = np.array([-htw, htw, htw, hbf, hbf, -hbf, -hbf, -htw, -htw], dtype=float)
        c2s = np.array([yi, yi, yu, yu, ys, ys, yu, yu, yi], dtype=float)
    else:
        b1_real = float(dims.get("b1", 1.0)) * factor_sec
        b2_real = float(dims.get("b2", 1.0)) * factor_sec
        half_1 = max(0.5 * b1_real, escala_visual * 0.07)
        half_2 = max(0.5 * b2_real, escala_visual * 0.07)
        c1s = np.array([-half_1, half_1, half_1, -half_1, -half_1], dtype=float)
        c2s = np.array([-half_2, -half_2, half_2, half_2, -half_2], dtype=float)

    pts = origen_corte[:, None] + e_1[:, None] * c1s[None, :] + e_2[:, None] * c2s[None, :]
    return pts[0], pts[1], pts[2]


def crear_grafico_esquema_3d(
    resultado_3d: dict[str, Any],
    nodos_tramos: list[list[float]] | list[tuple[float, float, float]] | None = None,
    puntos_criticos: list[dict[str, Any]] | None = None,
) -> go.Figure:
    """Genera un esquema 3D interactivo de la barra/poste, sección de corte, punto H y cargas."""
    ent = resultado_3d["entradas"]
    base = resultado_3d["base_local"]
    sec = resultado_3d["seccion_calculada"]
    pt_h = resultado_3d["punto_h_resultado"]
    cargas = resultado_3d["cargas_desglose"]

    unidades = ent["unidades"]
    u_coord = ent["unidad_coordenadas"]
    u_f = ent["unidad_fuerza"]
    u_m = ent["unidad_momento"]
    factor_sec = 1e-3 if unidades == "MPa" else 1.0

    origen_corte = np.asarray(ent["origen_corte"], dtype=float)
    e_n = np.asarray(base["e_n"], dtype=float)
    e_1 = np.asarray(base["e_1"], dtype=float)
    e_2 = np.asarray(base["e_2"], dtype=float)

    tramos_geo = resultado_3d.get("tramos_geometria")
    if nodos_tramos is not None and len(nodos_tramos) >= 2:
        pts_pieza = [np.asarray(p, dtype=float) for p in nodos_tramos]
    elif tramos_geo and len(tramos_geo.get("nodos", [])) >= 2:
        pts_pieza = [np.asarray(p, dtype=float) for p in tramos_geo["nodos"]]
    else:
        pts_pieza = _inferir_tramos_pieza(origen_corte, e_n, cargas)

    coords_ref = list(pts_pieza) + [origen_corte]
    for cg in cargas:
        if cg.get("modo") != "momento":
            coords_ref.append(origen_corte + np.asarray(cg["r"], dtype=float))
    arr_ref = np.vstack(coords_ref)
    span_max = float(np.max(np.ptp(arr_ref, axis=0)))
    escala_vis = max(span_max, 1.0)

    fig = go.Figure()

    # 1. Tramos de la pieza estructural
    xs = [float(p[0]) for p in pts_pieza]
    ys = [float(p[1]) for p in pts_pieza]
    zs = [float(p[2]) for p in pts_pieza]
    etq_nodos = ["O"] + [
        chr(ord("A") + idx - 1) if idx <= 26 else f"N{idx}"
        for idx in range(1, len(pts_pieza))
    ]
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines+markers+text",
            name="Eje de la pieza",
            text=etq_nodos,
            textposition="top center",
            textfont=dict(color=_COLOR_TEXTO, size=10),
            line=dict(color=_COLOR_AZUL_ING, width=9),
            marker=dict(size=4, color=_COLOR_AZUL_ING),
            hovertemplate=f"x=%{{x:.2f}} {u_coord}<br>y=%{{y:.2f}} {u_coord}<br>z=%{{z:.2f}} {u_coord}<extra>Pieza</extra>",
        )
    )

    if tramos_geo and tramos_geo.get("segmentos"):
        mxs, mys, mzs, mtxt = [], [], [], []
        for seg in tramos_geo["segmentos"]:
            p0 = np.asarray(seg["inicio"], dtype=float)
            p1 = np.asarray(seg["fin"], dtype=float)
            mid = 0.5 * (p0 + p1)
            mxs.append(float(mid[0]))
            mys.append(float(mid[1]))
            mzs.append(float(mid[2]))
            mtxt.append(f"L={seg['longitud']:.2f} {u_coord}")
        fig.add_trace(
            go.Scatter3d(
                x=mxs,
                y=mys,
                z=mzs,
                mode="text",
                text=mtxt,
                textfont=dict(color=_COLOR_AMBAR, size=9),
                showlegend=False,
            )
        )

    # 2. Plano de corte en origen_corte
    cx, cy, cz = _contorno_plano_corte(origen_corte, e_1, e_2, sec, factor_sec, escala_vis)
    fig.add_trace(
        go.Scatter3d(
            x=cx.tolist(),
            y=cy.tolist(),
            z=cz.tolist(),
            mode="lines",
            name="Sección de corte",
            line=dict(color=_COLOR_AMBAR, width=5),
        )
    )

    # 3. Punto H evaluado (escalado ligeramente si queda muy pegado al eje para hacerlo visible)
    h_real = np.asarray(pt_h["coordenadas_globales"], dtype=float)
    despl_h = h_real - origen_corte
    norma_h = float(np.linalg.norm(despl_h))
    if norma_h > 1e-12 and norma_h < escala_vis * 0.08:
        h_vis = origen_corte + (despl_h / norma_h) * (escala_vis * 0.08)
    else:
        h_vis = h_real

    fig.add_trace(
        go.Scatter3d(
            x=[float(h_vis[0])],
            y=[float(h_vis[1])],
            z=[float(h_vis[2])],
            mode="markers+text",
            name=f"Punto {pt_h['etiqueta']}",
            text=[f"H ({pt_h['etiqueta']})"],
            textposition="top center",
            textfont=dict(color=_COLOR_ROJO, size=11),
            marker=dict(size=7, color=_COLOR_ROJO, symbol="diamond"),
            hovertemplate=(
                f"<b>{pt_h['etiqueta']}</b><br>"
                f"Coords reales: ({h_real[0]:.3f}, {h_real[1]:.3f}, {h_real[2]:.3f}) {u_coord}<br>"
                f"σ = {pt_h['sigma_total']:+.3f} {unidades}<br>"
                f"τ = {pt_h['tau_total']:+.3f} {unidades}<extra></extra>"
            ),
        )
    )

    # 4. Vectores de fuerza aplicados
    largo_flecha = escala_vis * 0.35
    primera_fuerza = True
    for cg in cargas:
        f_vec = np.asarray(cg["fuerza"], dtype=float)
        f_norm = float(np.linalg.norm(f_vec))
        p_ap = origen_corte + np.asarray(cg["r"], dtype=float)
        if cg.get("modo") == "momento" or f_norm <= 1e-12:
            if float(np.linalg.norm(cg.get("momento", [0, 0, 0]))) > 1e-12:
                m_vec = np.asarray(cg["momento"], dtype=float)
                fig.add_trace(
                    go.Scatter3d(
                        x=[float(origen_corte[0])],
                        y=[float(origen_corte[1])],
                        z=[float(origen_corte[2])],
                        mode="markers",
                        name=f"{cg['etiqueta']} ({u_m})",
                        marker=dict(size=6, color=_COLOR_VERDE, symbol="circle"),
                        hovertemplate=(
                            f"<b>{cg['etiqueta']}</b><br>"
                            f"M = ({m_vec[0]:+.2f}, {m_vec[1]:+.2f}, {m_vec[2]:+.2f}) {u_m}<extra></extra>"
                        ),
                    )
                )
            continue

        u_f_dir = f_vec / f_norm
        p_tip = p_ap + u_f_dir * largo_flecha
        fig.add_trace(
            go.Scatter3d(
                x=[float(p_ap[0]), float(p_tip[0])],
                y=[float(p_ap[1]), float(p_tip[1])],
                z=[float(p_ap[2]), float(p_tip[2])],
                mode="lines+markers",
                name="Fuerza F" if primera_fuerza else cg["etiqueta"],
                line=dict(color=_COLOR_VERDE, width=7),
                marker=dict(size=3, color=_COLOR_VERDE),
                hovertemplate=(
                    f"<b>{cg['etiqueta']}</b><br>"
                    f"F = ({f_vec[0]:+.3f}, {f_vec[1]:+.3f}, {f_vec[2]:+.3f}) {u_f}<br>"
                    f"|F| = {f_norm:.3f} {u_f}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Cone(
                x=[float(p_tip[0])],
                y=[float(p_tip[1])],
                z=[float(p_tip[2])],
                u=[float(u_f_dir[0])],
                v=[float(u_f_dir[1])],
                w=[float(u_f_dir[2])],
                sizemode="absolute",
                sizeref=escala_vis * 0.09,
                anchor="tip",
                showscale=False,
                colorscale=[[0.0, _COLOR_VERDE], [1.0, _COLOR_VERDE]],
                name=f"Punta {cg['etiqueta']}",
                showlegend=False,
            )
        )
        primera_fuerza = False

    if puntos_criticos:
        px_c, py_c, pz_c, ptxt_c, phov_c = [], [], [], [], []
        for cr in puntos_criticos[:5]:
            orig_c = np.asarray(cr["origen_corte"], dtype=float)
            p_g = np.asarray(cr["coordenadas_globales"], dtype=float)
            desp = p_g - orig_c
            norm_d = float(np.linalg.norm(desp))
            if norm_d > 1e-12 and norm_d < escala_vis * 0.08:
                p_vis = orig_c + (desp / norm_d) * (escala_vis * 0.08)
            else:
                p_vis = p_g
            px_c.append(float(p_vis[0]))
            py_c.append(float(p_vis[1]))
            pz_c.append(float(p_vis[2]))
            rk = cr.get("ranking", "")
            ptxt_c.append(f"#{rk}")
            fs_txt = f" · n={cr['factor_seguridad']:.2f}" if cr.get("factor_seguridad") else ""
            phov_c.append(
                f"<b>Crítico #{rk} ({cr.get('etiqueta', '')})</b><br>"
                f"Tramo: {cr.get('tramo_nombre', '')} (s={cr.get('s_local', 0.0):.2f} {u_coord})<br>"
                f"σ'_VM = {cr.get('sigma_vm', 0.0):.2f} {unidades}{fs_txt}"
            )
        fig.add_trace(
            go.Scatter3d(
                x=px_c,
                y=py_c,
                z=pz_c,
                mode="markers+text",
                text=ptxt_c,
                textposition="bottom center",
                textfont=dict(color=_COLOR_AMBAR, size=10),
                marker=dict(size=6, color=_COLOR_AMBAR, symbol="circle-open", line=dict(color=_COLOR_ROJO, width=2)),
                name="Críticos sugeridos",
                customdata=phov_c,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    axis_style = dict(
        backgroundcolor="#ffffff",
        gridcolor=_COLOR_REJILLA,
        showbackground=True,
        zerolinecolor="#94a3b8",
        title_font=dict(color=_COLOR_TEXTO, size=11),
        tickfont=dict(color=_COLOR_TEXTO, size=10),
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=_COLOR_TEXTO, size=12),
        title=dict(
            text=f"Esquema 3D · Corte en eje {ent['eje_corte']} ({u_coord})",
            font=dict(color=_COLOR_TEXTO, size=15),
        ),
        scene=dict(
            bgcolor="#ffffff",
            aspectmode="data",
            xaxis=dict(title=f"X ({u_coord})", **axis_style),
            yaxis=dict(title=f"Y ({u_coord})", **axis_style),
            zaxis=dict(title=f"Z ({u_coord})", **axis_style),
            camera=dict(eye=dict(x=1.45, y=1.35, z=1.15)),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(color=_COLOR_TEXTO, size=11),
            bgcolor="rgba(255,255,255,0.9)",
        ),
        margin=dict(l=15, r=15, t=50, b=65),
        height=440,
    )
    return fig


def crear_grafico_seccion_3d(
    resultado_3d: dict[str, Any],
    puntos_seleccionables: list[dict[str, Any]] | None = None,
) -> go.Figure:
    """Dibuja la sección transversal en plano local (e1, e2), cortante V, punto H y vector τ."""
    ent = resultado_3d["entradas"]
    base = resultado_3d["base_local"]
    sec = resultado_3d["seccion_calculada"]
    res = resultado_3d["resultantes_corte"]
    pt_h = resultado_3d["punto_h_resultado"]

    unidades = ent["unidades"]
    u_sec = ent["unidad_seccion"]
    u_f = ent["unidad_fuerza"]
    u_m = ent["unidad_momento"]

    tipo = sec["tipo"]
    dims = sec["dimensiones"]
    fig = go.Figure()

    if tipo in ("circular_maciza", "circular_hueca"):
        r_ext = 0.5 * float(dims.get("d_o", dims.get("d_ext", dims.get("d", 1.0))))
        th = np.linspace(0.0, 2.0 * np.pi, 180)
        fig.add_trace(
            go.Scatter(
                x=(r_ext * np.cos(th)).tolist(),
                y=(r_ext * np.sin(th)).tolist(),
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Contorno exterior",
            )
        )
        if tipo == "circular_hueca":
            r_int = 0.5 * float(dims.get("d_i", dims.get("d_int", r_ext)))
            fig.add_trace(
                go.Scatter(
                    x=(r_int * np.cos(th)).tolist(),
                    y=(r_int * np.sin(th)).tolist(),
                    mode="lines",
                    fill="toself",
                    fillcolor="#ffffff",
                    line=dict(color=_COLOR_AZUL_ING, width=2, dash="dash"),
                    name="Hueco interior",
                )
            )
        lim = r_ext * 1.45
    elif tipo == "perfil_i":
        hh = 0.5 * float(dims["h"])
        hbf = 0.5 * float(dims["b_f"])
        htw = 0.5 * float(dims["t_w"])
        yw = 0.5 * float(dims["h_w"])
        fig.add_trace(
            go.Scatter(
                x=[-hbf, hbf, hbf, htw, htw, hbf, hbf, -hbf, -hbf, -htw, -htw, -hbf, -hbf],
                y=[-hh, -hh, -yw, -yw, yw, yw, hh, hh, yw, yw, -yw, -yw, -hh],
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Perfil I",
            )
        )
        lim = max(hbf, hh) * 1.45
    elif tipo == "perfil_t":
        hbf = 0.5 * float(dims["b_f"])
        htw = 0.5 * float(dims["t_w"])
        y_sup = float(dims["y_sup"])
        y_inf = float(dims["y_inf"])
        y_union = float(dims["y_union"])
        fig.add_trace(
            go.Scatter(
                x=[-htw, htw, htw, hbf, hbf, -hbf, -hbf, -htw, -htw],
                y=[y_inf, y_inf, y_union, y_union, y_sup, y_sup, y_union, y_union, y_inf],
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Perfil T",
            )
        )
        lim = max(hbf, abs(y_sup), abs(y_inf)) * 1.45
    else:
        hb1 = 0.5 * float(dims["b1"])
        hb2 = 0.5 * float(dims["b2"])
        fig.add_trace(
            go.Scatter(
                x=[-hb1, hb1, hb1, -hb1, -hb1],
                y=[-hb2, -hb2, hb2, hb2, -hb2],
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Sección rectangular",
            )
        )
        lim = max(hb1, hb2) * 1.45

    # Ejes locales en el centroide
    fig.add_shape(
        type="line",
        x0=-lim * 0.9,
        y0=0.0,
        x1=lim * 0.9,
        y1=0.0,
        line=dict(color=_COLOR_GRIS_SUAVE, width=1.2, dash="dot"),
    )
    fig.add_shape(
        type="line",
        x0=0.0,
        y0=-lim * 0.9,
        x1=0.0,
        y1=lim * 0.9,
        line=dict(color=_COLOR_GRIS_SUAVE, width=1.2, dash="dot"),
    )

    # Vector cortante resultante V = (v_1, v_2) en el centroide
    v_vec = np.array([res["v_1"], res["v_2"]], dtype=float)
    v_norm = float(np.linalg.norm(v_vec))
    if v_norm > 1e-9:
        v_vis = (v_vec / v_norm) * (lim * 0.42)
        fig.add_annotation(
            x=float(v_vis[0]),
            y=float(v_vis[1]),
            ax=0.0,
            ay=0.0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.3,
            arrowwidth=2.5,
            arrowcolor=_COLOR_VERDE,
        )
        fig.add_trace(
            go.Scatter(
                x=[float(v_vis[0])],
                y=[float(v_vis[1])],
                mode="markers+text",
                text=[f"V ({v_norm:.2f} {u_f})"],
                textposition="top center",
                textfont=dict(color=_COLOR_VERDE, size=11),
                marker=dict(size=6, color=_COLOR_VERDE),
                name="Cortante V",
            )
        )

    # Punto H y vector cortante resultante tau_H
    hc1 = float(pt_h["c1"])
    hc2 = float(pt_h["c2"])
    tau_vec = np.asarray(pt_h["tau_vector_local"], dtype=float)
    tau_norm = float(np.linalg.norm(tau_vec))
    if tau_norm > 1e-9:
        t_vis = (tau_vec / tau_norm) * (lim * 0.35)
        fig.add_annotation(
            x=hc1 + float(t_vis[0]),
            y=hc2 + float(t_vis[1]),
            ax=hc1,
            ay=hc2,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2.5,
            arrowcolor=_COLOR_ROJO,
        )

    fig.add_trace(
        go.Scatter(
            x=[hc1],
            y=[hc2],
            mode="markers+text",
            text=[f"H ({pt_h['etiqueta']})"],
            textposition="bottom right" if hc1 >= 0 else "bottom left",
            textfont=dict(color=_COLOR_ROJO, size=11),
            marker=dict(size=11, color=_COLOR_ROJO, symbol="diamond"),
            name=f"Punto H (σ={pt_h['sigma_total']:+.2f}, τ={pt_h['tau_total']:+.2f} {unidades})",
            hovertemplate=(
                f"<b>{pt_h['etiqueta']}</b><br>"
                f"c1 = {hc1:+.3f} {u_sec}, c2 = {hc2:+.3f} {u_sec}<br>"
                f"σ = {pt_h['sigma_total']:+.3f} {unidades}<br>"
                f"τ_resultante = {pt_h['tau_total']:+.3f} {unidades}<extra></extra>"
            ),
        )
    )

    if puntos_seleccionables:
        fig.add_trace(
            go.Scatter(
                x=[float(p["c1"]) for p in puntos_seleccionables],
                y=[float(p["c2"]) for p in puntos_seleccionables],
                mode="markers",
                name="Puntos clicables",
                marker=dict(size=8, color="#64748b", opacity=0.6, symbol="circle"),
                customdata=[
                    [float(p["c1"]), float(p["c2"]), str(p.get("etiqueta", "")), p.get("posicion")]
                    for p in puntos_seleccionables
                ],
                hovertemplate="<b>%{customdata[2]}</b><br>c₁=%{x:+.2f}, c₂=%{y:+.2f}<br><i>Clic para inspeccionar</i><extra></extra>",
            )
        )

    nota_t = (
        f"<br>ȳ = {dims['y_bar']:.2f} {u_sec} · y_sup = {dims['y_sup']:+.2f}, y_inf = {dims['y_inf']:+.2f} {u_sec}"
        if tipo == "perfil_t"
        else ""
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.01,
        y=0.99,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        bgcolor="rgba(255,255,255,0.92)",
        bordercolor=_COLOR_REJILLA,
        borderwidth=1,
        font=dict(color=_COLOR_TEXTO, size=11),
        text=(
            f"Fa = {res['f_axial']:+.2f} {u_f} · T = {res['torque']:+.2f} {u_m}<br>"
            f"M({base['label_1']}) = {res['m_1']:+.2f} · M({base['label_2']}) = {res['m_2']:+.2f} {u_m}"
            f"{nota_t}"
        ),
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=_COLOR_TEXTO, size=12),
        title=dict(
            text=f"Sección transversal vista desde {base['label_n']}",
            font=dict(color=_COLOR_TEXTO, size=15),
        ),
        xaxis=dict(
            title=dict(text=f"Eje local e₁ = {base['label_1']} ({u_sec})", font=dict(color=_COLOR_TEXTO)),
            tickfont=dict(color=_COLOR_TEXTO),
            range=[-lim, lim],
            gridcolor=_COLOR_REJILLA,
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text=f"Eje local e₂ = {base['label_2']} ({u_sec})", font=dict(color=_COLOR_TEXTO)),
            tickfont=dict(color=_COLOR_TEXTO),
            range=[-lim, lim],
            scaleanchor="x",
            scaleratio=1,
            gridcolor=_COLOR_REJILLA,
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(color=_COLOR_TEXTO, size=11),
            bgcolor="rgba(255,255,255,0.9)",
        ),
        margin=dict(l=55, r=25, t=55, b=95),
        height=440,
    )
    return fig
