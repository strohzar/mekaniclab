"""Componentes visuales SVG y planos paramétricos acotados en vivo para MecánikLab."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.combinados_3d import construir_geometria_tramos_3d

_COLOR_AZUL = "#1e3a8a"
_COLOR_ROJO = "#dc2626"
_COLOR_VERDE = "#059669"
_COLOR_AMBAR = "#d97706"
_COLOR_TEXTO = "#0f172a"
_COLOR_REJILLA = "#e2e8f0"


TARJETAS_RECIPIENTES: list[dict[str, str]] = [
    {
        "id": "cilindro",
        "titulo": "Cilindro a Presión",
        "subtitulo": "Casco cilíndrico + axial y torsión (σθ, σr, σz, τθz)",
        "svg": """
<svg viewBox="0 0 180 105" width="165" height="92" xmlns="http://www.w3.org/2000/svg">
  <rect x="24" y="20" width="112" height="62" rx="4" fill="#eef2ff" stroke="#1e3a8a" stroke-width="2.2"/>
  <ellipse cx="24" cy="51" rx="10" ry="31" fill="#dbeafe" stroke="#1e3a8a" stroke-width="2.2"/>
  <ellipse cx="136" cy="51" rx="10" ry="31" fill="#f8fafc" stroke="#1e3a8a" stroke-width="2.2"/>
  <ellipse cx="136" cy="51" rx="6" ry="20" fill="#ffffff" stroke="#64748b" stroke-width="1.4" stroke-dasharray="3,2"/>
  <line x1="136" y1="51" x2="136" y2="31" stroke="#dc2626" stroke-width="1.6"/>
  <text x="148" y="42" font-size="10" font-weight="700" fill="#dc2626">ri</text>
  <line x1="146" y1="20" x2="156" y2="20" stroke="#0f172a" stroke-width="1.3"/>
  <line x1="146" y1="82" x2="156" y2="82" stroke="#0f172a" stroke-width="1.3"/>
  <line x1="151" y1="20" x2="151" y2="82" stroke="#0f172a" stroke-width="1.3"/>
  <text x="155" y="55" font-size="10" font-weight="700" fill="#0f172a">ro</text>
  <line x1="65" y1="51" x2="88" y2="51" stroke="#059669" stroke-width="2"/>
  <polygon points="88,47 96,51 88,55" fill="#059669"/>
  <text x="58" y="45" font-size="10" font-weight="700" fill="#059669">pi</text>
  <text x="72" y="98" font-size="10" font-weight="600" fill="#334155">Pared: t = ro - ri</text>
</svg>
""",
    },
    {
        "id": "esfera",
        "titulo": "Esfera a Presión",
        "subtitulo": "Recipiente esférico simétrico (σθ = σφ, σr)",
        "svg": """
<svg viewBox="0 0 180 105" width="165" height="92" xmlns="http://www.w3.org/2000/svg">
  <circle cx="82" cy="51" r="36" fill="#eef2ff" stroke="#1e3a8a" stroke-width="2.2"/>
  <circle cx="82" cy="51" r="24" fill="#ffffff" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3,2"/>
  <ellipse cx="82" cy="51" rx="36" ry="10" fill="none" stroke="#93c5fd" stroke-width="1.3"/>
  <line x1="82" y1="51" x2="101" y2="37" stroke="#dc2626" stroke-width="1.8"/>
  <text x="90" y="39" font-size="10" font-weight="700" fill="#dc2626">ri</text>
  <line x1="82" y1="51" x2="112" y2="70" stroke="#0f172a" stroke-width="1.6"/>
  <text x="115" y="74" font-size="10" font-weight="700" fill="#0f172a">ro</text>
  <line x1="82" y1="68" x2="82" y2="75" stroke="#059669" stroke-width="2"/>
  <text x="77" y="64" font-size="10" font-weight="700" fill="#059669">pi</text>
  <text x="128" y="34" font-size="10" font-weight="700" fill="#1e3a8a">t</text>
  <line x1="106" y1="51" x2="118" y2="51" stroke="#1e3a8a" stroke-width="2"/>
  <text x="58" y="100" font-size="10" font-weight="600" fill="#334155">σθ = σφ · Lamé r³</text>
</svg>
""",
    },
]


TARJETAS_SECCIONES: list[dict[str, str]] = [
    {
        "id": "circular_maciza",
        "titulo": "Circular Maciza",
        "subtitulo": "Cota: D",
        "svg": """
<svg viewBox="0 0 110 92" width="96" height="80" xmlns="http://www.w3.org/2000/svg">
  <circle cx="55" cy="42" r="26" fill="#dbeafe" stroke="#1e3a8a" stroke-width="2.2"/>
  <line x1="29" y1="42" x2="81" y2="42" stroke="#dc2626" stroke-width="1.6"/>
  <circle cx="55" cy="42" r="2.2" fill="#0f172a"/>
  <text x="51" y="84" font-size="11" font-weight="700" fill="#0f172a">D</text>
</svg>
""",
    },
    {
        "id": "circular_hueca",
        "titulo": "Circular Hueca",
        "subtitulo": "Cotas: D_ext, D_int",
        "svg": """
<svg viewBox="0 0 110 92" width="96" height="80" xmlns="http://www.w3.org/2000/svg">
  <circle cx="55" cy="42" r="26" fill="#dbeafe" stroke="#1e3a8a" stroke-width="2.2"/>
  <circle cx="55" cy="42" r="14" fill="#ffffff" stroke="#1e3a8a" stroke-width="1.8" stroke-dasharray="3,2"/>
  <line x1="41" y1="42" x2="69" y2="42" stroke="#dc2626" stroke-width="1.5"/>
  <text x="20" y="84" font-size="10" font-weight="700" fill="#0f172a">Do / Di</text>
</svg>
""",
    },
    {
        "id": "rectangular",
        "titulo": "Rectangular",
        "subtitulo": "Cotas: b, h",
        "svg": """
<svg viewBox="0 0 110 92" width="96" height="80" xmlns="http://www.w3.org/2000/svg">
  <rect x="33" y="14" width="44" height="56" fill="#dbeafe" stroke="#1e3a8a" stroke-width="2.2"/>
  <line x1="25" y1="42" x2="85" y2="42" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="3,2"/>
  <text x="51" y="84" font-size="10" font-weight="700" fill="#0f172a">b</text>
  <text x="83" y="45" font-size="10" font-weight="700" fill="#0f172a">h</text>
</svg>
""",
    },
    {
        "id": "perfil_i",
        "titulo": "Perfil I",
        "subtitulo": "Cotas: h, bf, tf, tw",
        "svg": """
<svg viewBox="0 0 110 92" width="96" height="80" xmlns="http://www.w3.org/2000/svg">
  <polygon points="28,14 82,14 82,25 61,25 61,59 82,59 82,70 28,70 28,59 49,59 49,25 28,25"
           fill="#dbeafe" stroke="#1e3a8a" stroke-width="2"/>
  <text x="48" y="84" font-size="10" font-weight="700" fill="#0f172a">bf · tw</text>
  <text x="86" y="45" font-size="10" font-weight="700" fill="#0f172a">h</text>
</svg>
""",
    },
    {
        "id": "perfil_t",
        "titulo": "Perfil T",
        "subtitulo": "Cotas: h, bf, tf, tw",
        "svg": """
<svg viewBox="0 0 110 92" width="96" height="80" xmlns="http://www.w3.org/2000/svg">
  <polygon points="26,16 84,16 84,28 61,28 61,70 49,70 49,28 26,28"
           fill="#dbeafe" stroke="#1e3a8a" stroke-width="2"/>
  <line x1="22" y1="36" x2="88" y2="36" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="3,2"/>
  <text x="48" y="84" font-size="10" font-weight="700" fill="#0f172a">bf · tw</text>
  <text x="86" y="45" font-size="10" font-weight="700" fill="#0f172a">h</text>
</svg>
""",
    },
]


TARJETAS_PLANTILLAS_3D: list[dict[str, str]] = [
    {
        "id": "barra_recta",
        "titulo": "Barra Recta",
        "subtitulo": "1 tramo recto empotrado (ej. eje o voladizo)",
        "svg": """
<svg viewBox="0 0 130 88" width="116" height="78" xmlns="http://www.w3.org/2000/svg">
  <rect x="14" y="34" width="10" height="32" fill="#334155"/>
  <line x1="24" y1="50" x2="106" y2="50" stroke="#1e3a8a" stroke-width="5" stroke-linecap="round"/>
  <circle cx="24" cy="50" r="4" fill="#dc2626"/>
  <circle cx="106" cy="50" r="4" fill="#059669"/>
  <text x="58" y="42" font-size="10" font-weight="700" fill="#0f172a">L₁</text>
  <text x="16" y="80" font-size="9" font-weight="600" fill="#334155">O</text>
  <text x="102" y="80" font-size="9" font-weight="600" fill="#334155">A</text>
</svg>
""",
    },
    {
        "id": "poste_l",
        "titulo": "Poste / Ménsula en L",
        "subtitulo": "2 tramos ortogonales (como Beer P8.73)",
        "svg": """
<svg viewBox="0 0 130 88" width="116" height="78" xmlns="http://www.w3.org/2000/svg">
  <rect x="24" y="68" width="30" height="8" fill="#334155"/>
  <polyline points="39,68 39,24 98,24" fill="none" stroke="#1e3a8a" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>
  <circle cx="39" cy="68" r="4" fill="#dc2626"/>
  <circle cx="39" cy="24" r="3.5" fill="#1e3a8a"/>
  <circle cx="98" cy="24" r="4" fill="#059669"/>
  <text x="23" y="49" font-size="10" font-weight="700" fill="#0f172a">L₁</text>
  <text x="66" y="16" font-size="10" font-weight="700" fill="#0f172a">L₂</text>
</svg>
""",
    },
    {
        "id": "mensula_z",
        "titulo": "Ménsula Espacial Z / 3D",
        "subtitulo": "3 tramos en los 3 ejes (X, Y, Z)",
        "svg": """
<svg viewBox="0 0 130 88" width="116" height="78" xmlns="http://www.w3.org/2000/svg">
  <rect x="18" y="64" width="24" height="8" fill="#334155"/>
  <polyline points="30,64 30,26 76,26 102,46" fill="none" stroke="#1e3a8a" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>
  <circle cx="30" cy="64" r="4" fill="#dc2626"/>
  <circle cx="30" cy="26" r="3.2" fill="#1e3a8a"/>
  <circle cx="76" cy="26" r="3.2" fill="#1e3a8a"/>
  <circle cx="102" cy="46" r="4" fill="#059669"/>
  <text x="15" y="47" font-size="9.5" font-weight="700" fill="#0f172a">L₁</text>
  <text x="51" y="18" font-size="9.5" font-weight="700" fill="#0f172a">L₂</text>
  <text x="93" y="34" font-size="9.5" font-weight="700" fill="#0f172a">L₃</text>
</svg>
""",
    },
    {
        "id": "libre",
        "titulo": "Libre por Tramos",
        "subtitulo": "N tramos conectados paso a paso",
        "svg": """
<svg viewBox="0 0 130 88" width="116" height="78" xmlns="http://www.w3.org/2000/svg">
  <polyline points="20,66 40,36 74,52 104,20" fill="none" stroke="#1e3a8a" stroke-width="4" stroke-dasharray="6,3" stroke-linecap="round"/>
  <circle cx="20" cy="66" r="4" fill="#dc2626"/>
  <circle cx="40" cy="36" r="3.5" fill="#1e3a8a"/>
  <circle cx="74" cy="52" r="3.5" fill="#1e3a8a"/>
  <circle cx="104" cy="20" r="4" fill="#059669"/>
  <text x="45" y="78" font-size="10" font-weight="700" fill="#334155">+ N tramos</text>
</svg>
""",
    },
]


def renderizar_selector_tarjetas_svg(
    tarjetas: list[dict[str, str]],
    valor_actual: str,
    key_prefix: str,
    on_select_cb: Any,
    columnas: int | None = None,
) -> None:
    """Renderiza una fila o grilla de tarjetas SVG clicables para elegir geometrías."""
    num_cols = columnas or len(tarjetas)
    cols = st.columns(num_cols, gap="small")
    for idx, item in enumerate(tarjetas):
        es_activa = item["id"] == valor_actual
        with cols[idx % num_cols]:
            with st.container(border=True):
                borde_ind = "#4a6b35" if es_activa else "#cbd5e1"
                borde_width = "2px" if es_activa else "1px"
                fondo_ind = "#ebf3e4" if es_activa else "#f8fafc"
                svg_limpio = " ".join(item["svg"].split())
                marca = "&#10003; " if es_activa else ""
                html_tarjeta = (
                    f'<div style="border:{borde_width} solid {borde_ind};border-top:4px solid {borde_ind};'
                    f'background:{fondo_ind};border-radius:8px;padding:8px 6px;text-align:center;'
                    f'min-height:150px;display:flex;flex-direction:column;justify-content:space-between;">'
                    f'<div style="font-size:0.86rem;font-weight:700;color:#0f172a;margin-bottom:2px;">'
                    f'{marca}{item["titulo"]}</div>'
                    f'<div style="display:flex;justify-content:center;align-items:center;margin:2px 0;">'
                    f'{svg_limpio}</div>'
                    f'<div style="font-size:0.74rem;color:#334155;margin-top:2px;line-height:1.25;">'
                    f'{item["subtitulo"]}</div>'
                    f'</div>'
                )
                st.markdown(html_tarjeta, unsafe_allow_html=True)
                st.button(
                    "✓ Seleccionada" if es_activa else "Elegir",
                    key=f"{key_prefix}_{item['id']}",
                    type="primary" if es_activa else "secondary",
                    width="stretch",
                    on_click=on_select_cb,
                    args=(item["id"],),
                )


def crear_esquema_recipiente_acotado(
    geometria: str,
    r_i: float,
    espesor: float,
    p_i: float,
    p_o: float,
    u_len: str,
    u_esf: str,
    r_crit: float | None = None,
    r_eval: float | None = None,
    carga_axial: float = 0.0,
    torque: float = 0.0,
) -> go.Figure:
    """Genera un plano técnico 2D acotado en vivo del recipiente con puntos clicables en el espesor."""
    ri = max(float(r_i), 1e-4)
    t = max(float(espesor), 1e-4)
    ro = ri + t
    th = np.linspace(0.0, 2.0 * np.pi, 181)

    fig = go.Figure()

    # Pared exterior e interior a escala real
    fig.add_trace(
        go.Scatter(
            x=(ro * np.cos(th)).tolist(),
            y=(ro * np.sin(th)).tolist(),
            mode="lines",
            fill="toself",
            fillcolor="rgba(30, 58, 138, 0.14)",
            line=dict(color=_COLOR_AZUL, width=2.4),
            name=f"Pared rₒ = {ro:.2f} {u_len}",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=(ri * np.cos(th)).tolist(),
            y=(ri * np.sin(th)).tolist(),
            mode="lines",
            fill="toself",
            fillcolor="rgba(14, 165, 233, 0.08)" if p_i > 0 else "#ffffff",
            line=dict(color=_COLOR_AZUL, width=2.0, dash="dash"),
            name=f"Cavidad rᵢ = {ri:.2f} {u_len}",
            hoverinfo="skip",
        )
    )

    # Cota visual para r_i (a -135 deg) y r_o (a +135 deg), textos desplazados al exterior
    ang_ri = -0.75 * np.pi
    fig.add_annotation(
        x=float(ri * np.cos(ang_ri)),
        y=float(ri * np.sin(ang_ri)),
        ax=0.0,
        ay=0.0,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowwidth=1.8,
        arrowcolor=_COLOR_ROJO,
    )
    fig.add_annotation(
        x=float(-1.14 * ro),
        y=float(-0.82 * ro),
        xanchor="right",
        text=f"rᵢ = {ri:.2f} {u_len}",
        showarrow=False,
        font=dict(color=_COLOR_ROJO, size=11),
        bgcolor="rgba(255,255,255,0.94)",
    )

    ang_ro = 0.75 * np.pi
    fig.add_annotation(
        x=float(ro * np.cos(ang_ro)),
        y=float(ro * np.sin(ang_ro)),
        ax=0.0,
        ay=0.0,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowwidth=1.8,
        arrowcolor=_COLOR_TEXTO,
    )
    fig.add_annotation(
        x=float(-1.14 * ro),
        y=float(0.82 * ro),
        xanchor="right",
        text=f"rₒ = {ro:.2f} {u_len}",
        showarrow=False,
        font=dict(color=_COLOR_TEXTO, size=11),
        bgcolor="rgba(255,255,255,0.94)",
    )

    # Cota del espesor t sobre eje +y
    fig.add_shape(
        type="line",
        x0=0.0,
        y0=ri,
        x1=0.0,
        y1=ro,
        line=dict(color=_COLOR_AMBAR, width=3.0),
    )
    fig.add_annotation(
        x=0.0,
        y=ro + 0.14 * ro,
        text=f"t = {t:.2f} {u_len} (rᵢ/t = {ri / t:.1f})",
        showarrow=False,
        font=dict(color=_COLOR_AMBAR, size=11),
        bgcolor="rgba(255,255,255,0.92)",
    )

    # Flechas radiales de presión p_i y p_o
    if p_i > 0:
        for ang_p in (0.25 * np.pi, -0.25 * np.pi, np.pi):
            r_start = max(0.32 * ri, ri - 0.35 * ro)
            fig.add_annotation(
                x=float(0.95 * ri * np.cos(ang_p)),
                y=float(0.95 * ri * np.sin(ang_p)),
                ax=float(r_start * np.cos(ang_p)),
                ay=float(r_start * np.sin(ang_p)),
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowwidth=2.0,
                arrowcolor=_COLOR_VERDE,
            )
        fig.add_annotation(
            x=0.0,
            y=-0.38 * ri,
            text=f"pᵢ = {p_i:.2f} {u_esf}",
            showarrow=False,
            font=dict(color=_COLOR_VERDE, size=11),
            bgcolor="rgba(255,255,255,0.92)",
        )

    if p_o > 0:
        for ang_p in (0.25 * np.pi, -0.25 * np.pi):
            fig.add_annotation(
                x=float(1.03 * ro * np.cos(ang_p)),
                y=float(1.03 * ro * np.sin(ang_p)),
                ax=float(1.38 * ro * np.cos(ang_p)),
                ay=float(1.38 * ro * np.sin(ang_p)),
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowwidth=2.0,
                arrowcolor=_COLOR_VERDE,
            )
        fig.add_annotation(
            x=1.22 * ro,
            y=0.52 * ro,
            text=f"pₒ = {p_o:.2f} {u_esf}",
            showarrow=False,
            font=dict(color=_COLOR_VERDE, size=11),
            bgcolor="rgba(255,255,255,0.9)",
        )

    # Puntos clicables a lo largo del espesor (+x, y = 0)
    radios_sel = np.linspace(ri, ro, 21)
    fig.add_trace(
        go.Scatter(
            x=radios_sel.tolist(),
            y=[0.0] * len(radios_sel),
            mode="markers",
            name="Espesor seleccionable (clic)",
            marker=dict(size=7, color="#64748b", opacity=0.65),
            customdata=[[float(rv)] for rv in radios_sel],
            hovertemplate=f"Clic para inspeccionar r = %{{x:.3f}} {u_len}<extra></extra>",
        )
    )

    if r_crit is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(r_crit)],
                y=[0.0],
                mode="markers+text",
                text=["Crítico"],
                textposition="top center",
                textfont=dict(color=_COLOR_ROJO, size=10),
                marker=dict(size=12, color=_COLOR_ROJO, symbol="diamond"),
                name=f"Crítico (r={r_crit:.2f} {u_len})",
            )
        )

    if r_eval is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(r_eval)],
                y=[0.0],
                mode="markers+text",
                text=["Inspección"],
                textposition="bottom center",
                textfont=dict(color=_COLOR_AMBAR, size=10),
                marker=dict(size=13, color=_COLOR_AMBAR, symbol="star", line=dict(color=_COLOR_TEXTO, width=1)),
                name=f"Inspección (r={r_eval:.2f} {u_len})",
            )
        )

    if geometria == "cilindro" and (abs(carga_axial) > 1e-9 or abs(torque) > 1e-9):
        u_ax = "kN" if u_esf == "MPa" else "kip"
        u_tq = "N·m" if u_esf == "MPa" else "kip·in"
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            text=f"F = {carga_axial:+.2f} {u_ax} · T = {torque:+.2f} {u_tq}",
            font=dict(color=_COLOR_TEXTO, size=11),
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=_COLOR_REJILLA,
            borderwidth=1,
        )

    lim = ro * 1.62
    titulo_geo = "Esfera" if geometria == "esfera" else "Cilindro"
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=_COLOR_TEXTO, size=12),
        title=dict(
            text=f"Plano técnico acotado · {titulo_geo} ({u_len})",
            font=dict(color=_COLOR_TEXTO, size=14),
        ),
        xaxis=dict(
            title=dict(text=f"Radio ({u_len})", font=dict(color=_COLOR_TEXTO)),
            tickfont=dict(color=_COLOR_TEXTO),
            range=[-lim, lim],
            constrain="domain",
            gridcolor=_COLOR_REJILLA,
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(color=_COLOR_TEXTO),
            range=[-lim, lim],
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
            gridcolor=_COLOR_REJILLA,
            zeroline=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(color=_COLOR_TEXTO, size=10),
            bgcolor="rgba(255,255,255,0.92)",
        ),
        margin=dict(l=40, r=20, t=48, b=85),
        height=390,
    )
    return fig


def crear_vista_previa_pieza_3d(
    tramos: list[Any],
    cargas: list[dict[str, Any]],
    u_coord: str,
    u_f: str,
    origen_base: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
    origen_corte: list[float] | None = None,
) -> go.Figure:
    """Genera vista previa 3D acotada en vivo mientras el usuario modela la pieza y sus cargas."""
    geo = construir_geometria_tramos_3d(tramos, origen_base=origen_base)
    nodos = geo["nodos"]
    segmentos = geo["segmentos"]

    xs = [float(p[0]) for p in nodos]
    ys = [float(p[1]) for p in nodos]
    zs = [float(p[2]) for p in nodos]
    etiquetas_nodos = ["O (Base)"] + [
        f"{chr(ord('A') + idx - 1)}" + (" (Fin)" if idx == len(nodos) - 1 else "")
        for idx in range(1, len(nodos))
    ]

    arr = np.asarray(nodos, dtype=float)
    span_max = float(np.max(np.ptp(arr, axis=0))) if len(arr) > 1 else 1.0
    escala = max(span_max, 1.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines+markers+text",
            name="Eje de la pieza",
            text=etiquetas_nodos,
            textposition="top center",
            textfont=dict(color=_COLOR_TEXTO, size=10),
            line=dict(color=_COLOR_AZUL, width=8),
            marker=dict(size=5, color=_COLOR_AZUL),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[xs[0]],
            y=[ys[0]],
            z=[zs[0]],
            mode="markers",
            name="Empotramiento (O)",
            marker=dict(size=8, color=_COLOR_ROJO, symbol="square"),
        )
    )

    # Etiquetas de longitud en el punto medio de cada tramo
    mx, my, mz, mtxt = [], [], [], []
    for seg in segmentos:
        p0 = np.asarray(seg["inicio"], dtype=float)
        p1 = np.asarray(seg["fin"], dtype=float)
        mid = 0.5 * (p0 + p1)
        mx.append(float(mid[0]))
        my.append(float(mid[1]))
        mz.append(float(mid[2]))
        mtxt.append(f"{seg['etiqueta']}: {seg['longitud']:.2f} {u_coord}")
    fig.add_trace(
        go.Scatter3d(
            x=mx,
            y=my,
            z=mz,
            mode="text",
            text=mtxt,
            textfont=dict(color=_COLOR_AMBAR, size=10),
            name="Longitudes de tramos",
            showlegend=False,
        )
    )

    if origen_corte is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[float(origen_corte[0])],
                y=[float(origen_corte[1])],
                z=[float(origen_corte[2])],
                mode="markers",
                name="Corte inspeccionado",
                marker=dict(size=7, color=_COLOR_AMBAR, symbol="diamond"),
            )
        )

    largo_flecha = escala * 0.34
    primera = True
    for idx, cg in enumerate(cargas, start=1):
        modo = str(cg.get("modo", "componentes")).lower()
        etq = str(cg.get("etiqueta") or f"F{idx}")
        nodo_idx = cg.get("nodo_idx")
        if isinstance(nodo_idx, int) and 0 <= nodo_idx < len(nodos):
            p_ap = np.asarray(nodos[nodo_idx], dtype=float)
        elif cg.get("punto_aplicacion") is not None:
            p_ap = np.asarray(cg["punto_aplicacion"], dtype=float)
        elif cg.get("en_extremo"):
            p_ap = np.asarray(nodos[-1], dtype=float)
        else:
            p_ap = np.asarray(nodos[-1], dtype=float)

        if modo == "momento":
            fig.add_trace(
                go.Scatter3d(
                    x=[float(p_ap[0])],
                    y=[float(p_ap[1])],
                    z=[float(p_ap[2])],
                    mode="markers+text",
                    text=[etq],
                    textfont=dict(color=_COLOR_VERDE, size=10),
                    marker=dict(size=6, color=_COLOR_VERDE, symbol="circle"),
                    name=etq,
                )
            )
            continue

        if modo == "direccion" and cg.get("punto_destino") is not None:
            p_dest = np.asarray(cg["punto_destino"], dtype=float)
            delta = p_dest - p_ap
            norm_d = float(np.linalg.norm(delta))
            if norm_d <= 1e-9:
                continue
            f_vec = float(cg.get("magnitud", 0.0)) * (delta / norm_d)
        else:
            f_vec = np.asarray(cg.get("componentes") or [0.0, 0.0, 0.0], dtype=float)

        f_norm = float(np.linalg.norm(f_vec))
        if f_norm <= 1e-12:
            continue
        u_dir = f_vec / f_norm
        p_tip = p_ap + u_dir * largo_flecha
        fig.add_trace(
            go.Scatter3d(
                x=[float(p_ap[0]), float(p_tip[0])],
                y=[float(p_ap[1]), float(p_tip[1])],
                z=[float(p_ap[2]), float(p_tip[2])],
                mode="lines+markers",
                name="Cargas" if primera else etq,
                line=dict(color=_COLOR_VERDE, width=7),
                marker=dict(size=3, color=_COLOR_VERDE),
                hovertemplate=f"<b>{etq}</b><br>|F| = {f_norm:.2f} {u_f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Cone(
                x=[float(p_tip[0])],
                y=[float(p_tip[1])],
                z=[float(p_tip[2])],
                u=[float(u_dir[0])],
                v=[float(u_dir[1])],
                w=[float(u_dir[2])],
                sizemode="absolute",
                sizeref=escala * 0.09,
                anchor="tip",
                showscale=False,
                colorscale=[[0.0, _COLOR_VERDE], [1.0, _COLOR_VERDE]],
                showlegend=False,
            )
        )
        primera = False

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
            text=f"Vista previa 3D acotada ({u_coord})",
            font=dict(color=_COLOR_TEXTO, size=14),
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
            font=dict(color=_COLOR_TEXTO, size=10),
            bgcolor="rgba(255,255,255,0.9)",
        ),
        margin=dict(l=15, r=15, t=48, b=65),
        height=400,
    )
    return fig
