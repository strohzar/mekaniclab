"""Gráficos técnicos interactivos en Plotly para el Círculo de Mohr 2D,
el elemento diferencial rotado y la envolvente de falla (Von Mises / Tresca).

Este módulo no realiza cálculos independientes de resistencia de materiales:
consume directamente el diccionario estructurado devuelto por
`core.mohr.calcular_mohr_2d`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.mohr import generar_puntos_circulo

_COLOR_AZUL_ING = "#1e3a8a"
_COLOR_ROJO = "#dc2626"
_COLOR_VERDE = "#059669"
_COLOR_AMBAR = "#d97706"
_COLOR_GRIS_SUAVE = "#94a3b8"
_COLOR_TEXTO = "#0f172a"
_COLOR_REJILLA = "#e2e8f0"


def _rango_simetrico_desde_limites(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    margen_rel: float = 0.25,
    min_semiancho: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Calcula rangos cuadrados centrados que garantizan visibilidad del origen y margen."""
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    semiancho_x = 0.5 * (max_x - min_x)
    semiancho_y = 0.5 * (max_y - min_y)
    semiancho = max(semiancho_x, semiancho_y, min_semiancho) * (1.0 + margen_rel)
    return [cx - semiancho, cx + semiancho], [cy - semiancho, cy + semiancho]


def _estilo_base_layout(fig: go.Figure, titulo: str) -> None:
    """Aplica estilo limpio de ingeniería independiente del tema oscuro/claro de Streamlit."""
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=titulo,
            font=dict(size=15, color=_COLOR_TEXTO),
            x=0.02,
            xanchor="left",
            y=0.97,
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=_COLOR_TEXTO, size=12),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(color=_COLOR_TEXTO, size=11),
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=_COLOR_REJILLA,
            borderwidth=1,
        ),
        margin=dict(l=60, r=30, t=58, b=115),
    )
    fig.update_xaxes(
        title_font=dict(color=_COLOR_TEXTO),
        tickfont=dict(color=_COLOR_TEXTO),
    )
    fig.update_yaxes(
        title_font=dict(color=_COLOR_TEXTO),
        tickfont=dict(color=_COLOR_TEXTO),
    )


def _agregar_etiqueta_circulo(
    fig: go.Figure,
    x: float,
    y: float,
    texto: str,
    color: str,
    ax: float,
    ay: float,
    xanchor: str = "center",
    yanchor: str = "middle",
) -> None:
    """Agrega una etiqueta con desplazamiento en píxeles y fondo semitransparente."""
    fig.add_annotation(
        x=x,
        y=y,
        text=texto,
        showarrow=True,
        arrowhead=0,
        arrowwidth=1,
        arrowcolor="rgba(148, 163, 184, 0.55)",
        ax=ax,
        ay=ay,
        xanchor=xanchor,
        yanchor=yanchor,
        font=dict(size=11, color=color),
        bgcolor="rgba(255,255,255,0.88)",
        borderpad=2,
    )


def _offset_etiqueta_punto(
    sigma: float,
    tau: float,
    sigma_prom: float,
    radio: float,
    es_rotado: bool = False,
) -> tuple[float, float, str]:
    """Calcula (ax, ay, xanchor) sin solapar polos (±τ_max) ni esfuerzos principales (σ1, σ2)."""
    tol = 0.18 * radio
    dx = sigma - sigma_prom

    # Cerca del eje horizontal (τ ≈ 0 -> coincide con σ1 o σ2, que van arriba)
    if abs(tau) < tol:
        ay = 20.0 if not es_rotado else 22.0
        if dx >= 0.0:
            return 10.0, ay, "left"
        return -10.0, ay, "right"

    # Cerca del eje vertical central (σ ≈ σ_prom -> coincide con ±τ_max, que van centrados arriba/abajo)
    if abs(dx) < tol:
        if (tau >= 0.0 and not es_rotado) or (tau < 0.0 and es_rotado):
            return 16.0, 4.0 if tau >= 0.0 else -4.0, "left"
        return -16.0, 4.0 if tau >= 0.0 else -4.0, "right"

    # Cuadrante general: desplazar radialmente hacia afuera (ay > 0 apunta abajo, igual que +τ)
    ang = float(np.arctan2(tau, dx))
    dist = 20.0 if not es_rotado else 22.0
    ax = dist * float(np.cos(ang))
    ay = dist * float(np.sin(ang))
    xanchor = "left" if ax >= 0.0 else "right"
    return ax, ay, xanchor


def crear_grafico_circulo_mohr(resultado: dict[str, Any]) -> go.Figure:
    """Construye el Círculo de Mohr 2D con convención de ingeniería (τ positivo hacia abajo)."""
    ent = resultado["entradas"]
    cir = resultado["circulo"]
    pri = resultado["principales"]
    rot = resultado["plano_rotado"]

    u = ent["unidades"]
    sx = float(ent["sigma_x"])
    sy = float(ent["sigma_y"])
    txy = float(ent["tau_xy"])
    theta_deg = float(ent["theta_deg"])

    sigma_prom = float(cir["sigma_prom"])
    radio = float(cir["radio"])
    es_hidrostatico = bool(cir["es_hidrostatico"])

    s1 = float(pri["sigma_1"])
    s2 = float(pri["sigma_2"])
    tau_max_plano = float(pri["tau_max_plano"])
    tau_max_abs = float(pri["tau_max_abs"])

    sxp = float(rot["sigma_x_prima"])
    syp = float(rot["sigma_y_prima"])
    txyp = float(rot["tau_xy_prima"])

    fig = go.Figure()

    # Límites considerando el origen (0, 0) y los círculos 3D si aplican.
    min_sigma = min(0.0, s2, sigma_prom - radio)
    max_sigma = max(0.0, s1, sigma_prom + radio)
    max_tau = max(radio, tau_max_abs, 0.0)
    min_semiancho = max(abs(sigma_prom) * 0.6, 10.0) if es_hidrostatico else 5.0
    x_range, y_range_pos = _rango_simetrico_desde_limites(
        min_sigma,
        max_sigma,
        -max_tau,
        max_tau,
        margen_rel=0.25,
        min_semiancho=min_semiancho,
    )

    # Ejes de referencia σ = 0 y τ = 0
    fig.add_hline(y=0.0, line=dict(color="#64748b", width=1.2))
    fig.add_vline(x=0.0, line=dict(color="#64748b", width=1.2))

    # Círculos 3D auxiliares cuando σ1 y σ2 tienen el mismo signo (τ_max_abs > τ_max_plano)
    if tau_max_abs > tau_max_plano + 1e-9:
        pares_3d = [
            (s1, 0.0, "Círculo 3D (σ₁, σ₃=0)"),
            (s2, 0.0, "Círculo 3D (σ₂, σ₃=0)"),
        ]
        for idx, (sa, sb, nombre) in enumerate(pares_3d):
            centro_aux = 0.5 * (sa + sb)
            radio_aux = 0.5 * abs(sa - sb)
            if radio_aux > 1e-12:
                xs_aux, ys_aux = generar_puntos_circulo(centro_aux, radio_aux, num_puntos=241)
                fig.add_trace(
                    go.Scatter(
                        x=xs_aux,
                        y=ys_aux,
                        mode="lines",
                        name="Círculos 3D (σ₃ = 0)" if idx == 0 else nombre,
                        showlegend=(idx == 0),
                        line=dict(color=_COLOR_GRIS_SUAVE, width=1.6, dash="dot"),
                        hovertemplate=f"{nombre}<br>σ: %{{x:.2f}} {u}<br>τ: %{{y:.2f}} {u}<extra></extra>",
                    )
                )

    if es_hidrostatico:
        fig.add_trace(
            go.Scatter(
                x=[sigma_prom],
                y=[0.0],
                mode="markers+text",
                name=f"Estado hidrostático ({sigma_prom:.2f} {u})",
                marker=dict(size=13, color=_COLOR_AZUL_ING, symbol="diamond"),
                text=[f"  σ₁ = σ₂ = {sigma_prom:.2f} {u}<br>  (R = 0)"],
                textposition="top right",
                hovertemplate=f"Estado hidrostático<br>σ: %{{x:.2f}} {u}<br>τ: 0.00 {u}<extra></extra>",
            )
        )
    else:
        # Circunferencia principal de Mohr
        xs_c, ys_c = generar_puntos_circulo(sigma_prom, radio, num_puntos=361)
        fig.add_trace(
            go.Scatter(
                x=xs_c,
                y=ys_c,
                mode="lines",
                name="Círculo de Mohr (plano)",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.06)",
                line=dict(color=_COLOR_AZUL_ING, width=2.8),
                hovertemplate=f"σ: %{{x:.2f}} {u}<br>τ: %{{y:.2f}} {u}<extra></extra>",
            )
        )

        # Diámetro del estado original X - Y
        etq_x = f"X ({sx:.1f}, {txy:.1f})"
        etq_y = f"Y ({sy:.1f}, {-txy:.1f})"
        fig.add_trace(
            go.Scatter(
                x=[sx, sy],
                y=[txy, -txy],
                mode="lines+markers",
                name="Estado original (X–Y)",
                line=dict(color=_COLOR_ROJO, width=2.2),
                marker=dict(size=9, color=_COLOR_ROJO),
                text=[etq_x, etq_y],
                hovertemplate=f"%{{text}}<br>σ: %{{x:.2f}} {u}<br>τ: %{{y:.2f}} {u}<extra></extra>",
            )
        )
        ax_x, ay_x, anc_x = _offset_etiqueta_punto(sx, txy, sigma_prom, radio, es_rotado=False)
        ax_y, ay_y, anc_y = _offset_etiqueta_punto(sy, -txy, sigma_prom, radio, es_rotado=False)
        _agregar_etiqueta_circulo(fig, sx, txy, etq_x, _COLOR_ROJO, ax_x, ay_x, xanchor=anc_x)
        _agregar_etiqueta_circulo(fig, sy, -txy, etq_y, _COLOR_ROJO, ax_y, ay_y, xanchor=anc_y)

        # Radio destacado C -> X
        fig.add_trace(
            go.Scatter(
                x=[sigma_prom, sx],
                y=[0.0, txy],
                mode="lines",
                name=f"Radio R = {radio:.2f} {u}",
                line=dict(color="#1d4ed8", width=1.8, dash="dashdot"),
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            x=0.5 * (sigma_prom + sx),
            y=0.5 * txy,
            text=f"R = {radio:.2f}",
            showarrow=False,
            font=dict(size=11, color="#1d4ed8"),
            bgcolor="rgba(255,255,255,0.85)",
        )

        # Plano rotado X' - Y' y arco de ángulo 2θ si θ != 0
        if abs(theta_deg) > 1e-6:
            etq_xp = f"X' ({sxp:.1f}, {txyp:.1f})"
            etq_yp = f"Y' ({syp:.1f}, {-txyp:.1f})"
            fig.add_trace(
                go.Scatter(
                    x=[sxp, syp],
                    y=[txyp, -txyp],
                    mode="lines+markers",
                    name=f"Plano rotado (θ = {theta_deg:+.1f}°)",
                    line=dict(color=_COLOR_VERDE, width=2.2, dash="dash"),
                    marker=dict(size=9, color=_COLOR_VERDE, symbol="square"),
                    text=[etq_xp, etq_yp],
                    hovertemplate=f"%{{text}}<br>σ: %{{x:.2f}} {u}<br>τ: %{{y:.2f}} {u}<extra></extra>",
                )
            )
            ax_xp, ay_xp, anc_xp = _offset_etiqueta_punto(sxp, txyp, sigma_prom, radio, es_rotado=True)
            ax_yp, ay_yp, anc_yp = _offset_etiqueta_punto(syp, -txyp, sigma_prom, radio, es_rotado=True)
            # Si X' o Y' coincide muy de cerca con X o Y (ej. θ = ±90° o 180°), separar verticalmente
            if np.hypot(sxp - sx, txyp - txy) < 0.15 * radio:
                ay_xp = -ay_x if abs(ay_x) > 8.0 else ay_x + 22.0
            if np.hypot(syp - sy, -txyp + txy) < 0.15 * radio:
                ay_yp = -ay_y if abs(ay_y) > 8.0 else ay_y - 22.0
            _agregar_etiqueta_circulo(fig, sxp, txyp, etq_xp, _COLOR_VERDE, ax_xp, ay_xp, xanchor=anc_xp)
            _agregar_etiqueta_circulo(fig, syp, -txyp, etq_yp, _COLOR_VERDE, ax_yp, ay_yp, xanchor=anc_yp)

            # En ejes con τ positivo hacia abajo, una rotación antihoraria 2θ disminuye φ = atan2(τ, σ-σ_prom)
            phi_x = float(np.arctan2(txy, sx - sigma_prom))
            dos_theta_rad = 2.0 * float(np.radians(theta_deg))
            ang_arco = np.linspace(phi_x, phi_x - dos_theta_rad, 45)
            r_arco = 0.32 * radio
            fig.add_trace(
                go.Scatter(
                    x=sigma_prom + r_arco * np.cos(ang_arco),
                    y=r_arco * np.sin(ang_arco),
                    mode="lines",
                    name=f"Ángulo 2θ = {2.0 * theta_deg:+.1f}°",
                    line=dict(color=_COLOR_VERDE, width=2.0),
                    hoverinfo="skip",
                )
            )
            ang_medio = phi_x - 0.5 * dos_theta_rad
            fig.add_annotation(
                x=sigma_prom + 0.44 * radio * float(np.cos(ang_medio)),
                y=0.44 * radio * float(np.sin(ang_medio)),
                text=f"2θ = {2.0 * theta_deg:+.1f}°",
                showarrow=False,
                font=dict(size=11, color=_COLOR_VERDE),
                bgcolor="rgba(255,255,255,0.85)",
            )

        # Centro C, esfuerzos principales σ1, σ2 y cortantes máximos en el plano
        fig.add_trace(
            go.Scatter(
                x=[sigma_prom],
                y=[0.0],
                mode="markers",
                name=f"Centro C ({sigma_prom:.2f}, 0)",
                marker=dict(size=8, color=_COLOR_AZUL_ING, symbol="circle"),
                hovertemplate=f"Centro C<br>σ_prom: %{{x:.2f}} {u}<extra></extra>",
            )
        )
        _agregar_etiqueta_circulo(fig, sigma_prom, 0.0, f"C ({sigma_prom:.1f}, 0)", _COLOR_AZUL_ING, 0.0, -18.0)

        fig.add_trace(
            go.Scatter(
                x=[s1, s2],
                y=[0.0, 0.0],
                mode="markers",
                name="Esfuerzos principales (σ₁, σ₂)",
                marker=dict(size=11, color="#0f172a", symbol="diamond"),
                text=[f"σ₁ = {s1:.2f}", f"σ₂ = {s2:.2f}"],
                hovertemplate=f"%{{text}} {u}<br>τ = 0<extra></extra>",
            )
        )
        _agregar_etiqueta_circulo(fig, s1, 0.0, f"σ₁ = {s1:.2f}", "#0f172a", 10.0, -18.0, xanchor="left")
        _agregar_etiqueta_circulo(fig, s2, 0.0, f"σ₂ = {s2:.2f}", "#0f172a", -10.0, -18.0, xanchor="right")

        fig.add_trace(
            go.Scatter(
                x=[sigma_prom, sigma_prom],
                y=[radio, -radio],
                mode="markers",
                name="Cortante máx. en plano (±τ_max)",
                marker=dict(size=9, color=_COLOR_AMBAR, symbol="triangle-up"),
                text=[f"+τ_max = {radio:.2f}", f"-τ_max = {-radio:.2f}"],
                hovertemplate=f"%{{text}} {u}<extra></extra>",
            )
        )
        _agregar_etiqueta_circulo(fig, sigma_prom, radio, f"+τ_max = {radio:.2f}", _COLOR_AMBAR, 0.0, 18.0)
        _agregar_etiqueta_circulo(fig, sigma_prom, -radio, f"-τ_max = {-radio:.2f}", _COLOR_AMBAR, 0.0, -18.0)

    _estilo_base_layout(
        fig,
        f"Círculo de Mohr 2D ({u}) — Convención de ingeniería (τ positivo hacia abajo)",
    )
    fig.update_xaxes(
        title_text=f"Esfuerzo normal σ ({u})  [+ Tracción →]",
        range=x_range,
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_yaxes(
        title_text=f"Esfuerzo cortante τ ({u})  [↓ + Sentido antihorario]",
        range=[y_range_pos[1], y_range_pos[0]],  # Eje invertido: +τ hacia abajo
        scaleanchor="x",
        scaleratio=1,
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_layout(
        height=620,
        margin=dict(l=60, r=30, t=58, b=135),
        legend=dict(y=-0.20),
    )
    return fig


def _agregar_flecha(
    fig: go.Figure,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str,
    ancho: float = 2.5,
) -> None:
    """Agrega una flecha vectorial con cabeza triangular mediante anotación Plotly."""
    fig.add_annotation(
        x=x1,
        y=y1,
        ax=x0,
        ay=y0,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1.2,
        arrowwidth=ancho,
        arrowcolor=color,
    )


def crear_grafico_elemento_diferencial(resultado: dict[str, Any]) -> go.Figure:
    """Dibuja el elemento diferencial 2D rotado `theta_deg` con sus esfuerzos actuales."""
    ent = resultado["entradas"]
    rot = resultado["plano_rotado"]

    u = ent["unidades"]
    theta_deg = float(ent["theta_deg"])
    sxp = float(rot["sigma_x_prima"])
    syp = float(rot["sigma_y_prima"])
    txyp = float(rot["tau_xy_prima"])

    theta_rad = float(np.radians(theta_deg))
    ex = np.array([np.cos(theta_rad), np.sin(theta_rad)])
    ey = np.array([-np.sin(theta_rad), np.cos(theta_rad)])

    fig = go.Figure()

    # Ejes fijos de referencia (x, y)
    eje_len = 1.95
    fig.add_trace(
        go.Scatter(
            x=[-eje_len, eje_len, None, 0.0, 0.0],
            y=[0.0, 0.0, None, -eje_len, eje_len],
            mode="lines",
            name="Ejes fijos (x, y)",
            line=dict(color="#cbd5e1", width=1.4, dash="dot"),
            hoverinfo="skip",
        )
    )
    fig.add_annotation(x=eje_len, y=-0.12, text="x", showarrow=False, font=dict(color="#64748b", size=12))
    fig.add_annotation(x=0.12, y=eje_len, text="y", showarrow=False, font=dict(color="#64748b", size=12))

    # Ejes rotados (x', y')
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.75 * ex[0], None, 0.0, 1.75 * ey[0]],
            y=[0.0, 1.75 * ex[1], None, 0.0, 1.75 * ey[1]],
            mode="lines",
            name=f"Ejes rotados (x', y') θ={theta_deg:+.1f}°",
            line=dict(color=_COLOR_VERDE, width=1.3, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.add_annotation(
        x=1.88 * ex[0],
        y=1.88 * ex[1],
        text="x'",
        showarrow=False,
        font=dict(color=_COLOR_VERDE, size=12),
    )
    fig.add_annotation(
        x=1.88 * ey[0],
        y=1.88 * ey[1],
        text="y'",
        showarrow=False,
        font=dict(color=_COLOR_VERDE, size=12),
    )

    # Arco de rotación θ
    if abs(theta_deg) > 1e-6:
        t_arc = np.linspace(0.0, theta_rad, 30)
        fig.add_trace(
            go.Scatter(
                x=0.45 * np.cos(t_arc),
                y=0.45 * np.sin(t_arc),
                mode="lines",
                showlegend=False,
                line=dict(color=_COLOR_VERDE, width=1.8),
                hoverinfo="skip",
            )
        )

    # Cuadrado del elemento diferencial (semilado = 0.72)
    h = 0.72
    esquinas = np.array(
        [
            h * ex + h * ey,
            -h * ex + h * ey,
            -h * ex - h * ey,
            h * ex - h * ey,
            h * ex + h * ey,
        ]
    )
    fig.add_trace(
        go.Scatter(
            x=esquinas[:, 0],
            y=esquinas[:, 1],
            mode="lines",
            name="Elemento diferencial",
            fill="toself",
            fillcolor="rgba(30, 58, 138, 0.08)",
            line=dict(color=_COLOR_AZUL_ING, width=2.4),
            hoverinfo="skip",
        )
    )

    tol_esf = 1e-6
    largo_flecha = 0.58

    # Esfuerzos normales en caras +x' y -x'
    if abs(sxp) > tol_esf:
        color_sx = "#1d4ed8" if sxp > 0 else _COLOR_ROJO
        sentido = 1.0 if sxp > 0 else -1.0
        for signo_cara in (1.0, -1.0):
            base = signo_cara * h * ex
            if sentido > 0:
                p0 = base + 0.06 * signo_cara * ex
                p1 = base + (0.06 + largo_flecha) * signo_cara * ex
            else:
                p0 = base + (0.06 + largo_flecha) * signo_cara * ex
                p1 = base + 0.06 * signo_cara * ex
            _agregar_flecha(fig, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), color_sx)
        pos_lbl = (h + largo_flecha + 0.34) * ex
        fig.add_annotation(
            x=float(pos_lbl[0]),
            y=float(pos_lbl[1]),
            text=f"σx' = {sxp:.2f} {u}",
            showarrow=False,
            font=dict(color=color_sx, size=11),
            bgcolor="rgba(255,255,255,0.85)",
        )

    # Esfuerzos normales en caras +y' y -y'
    if abs(syp) > tol_esf:
        color_sy = "#1d4ed8" if syp > 0 else _COLOR_ROJO
        sentido = 1.0 if syp > 0 else -1.0
        for signo_cara in (1.0, -1.0):
            base = signo_cara * h * ey
            if sentido > 0:
                p0 = base + 0.06 * signo_cara * ey
                p1 = base + (0.06 + largo_flecha) * signo_cara * ey
            else:
                p0 = base + (0.06 + largo_flecha) * signo_cara * ey
                p1 = base + 0.06 * signo_cara * ey
            _agregar_flecha(fig, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), color_sy)
        pos_lbl = (h + largo_flecha + 0.34) * ey
        fig.add_annotation(
            x=float(pos_lbl[0]),
            y=float(pos_lbl[1]),
            text=f"σy' = {syp:.2f} {u}",
            showarrow=False,
            font=dict(color=color_sy, size=11),
            bgcolor="rgba(255,255,255,0.85)",
        )

    # Esfuerzos cortantes en las 4 caras respetando equilibrio de momentos
    if abs(txyp) > tol_esf:
        s_tau = 1.0 if txyp > 0 else -1.0
        offset = h + 0.14
        medio_tau = 0.42
        pares_tau = [
            (offset * ex - s_tau * medio_tau * ey, offset * ex + s_tau * medio_tau * ey),
            (-offset * ex + s_tau * medio_tau * ey, -offset * ex - s_tau * medio_tau * ey),
            (offset * ey - s_tau * medio_tau * ex, offset * ey + s_tau * medio_tau * ex),
            (-offset * ey + s_tau * medio_tau * ex, -offset * ey - s_tau * medio_tau * ex),
        ]
        for p0, p1 in pares_tau:
            _agregar_flecha(fig, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), _COLOR_AMBAR, ancho=2.2)

        pos_tau = (h + 0.32) * ex + (h + 0.30) * ey
        fig.add_annotation(
            x=float(pos_tau[0]),
            y=float(pos_tau[1]),
            text=f"τx'y' = {txyp:.2f} {u}",
            showarrow=False,
            font=dict(color=_COLOR_AMBAR, size=11),
            bgcolor="rgba(255,255,255,0.88)",
        )

    _estilo_base_layout(fig, f"Elemento diferencial rotado (θ = {theta_deg:+.1f}°)")
    fig.update_xaxes(range=[-2.3, 2.3], visible=False)
    fig.update_yaxes(range=[-2.3, 2.3], scaleanchor="x", scaleratio=1, visible=False)
    fig.update_layout(
        height=450,
        margin=dict(l=15, r=15, t=52, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
    )
    return fig


def crear_esquema_elemento_plano_editable(
    sigma_x: float,
    sigma_y: float,
    tau_xy: float,
    unidad: str = "MPa",
    theta_deg: float = 0.0,
) -> go.Figure:
    """Dibuja la vista previa en vivo del elemento diferencial 2D sin rotar para el editor."""
    sx = float(sigma_x)
    sy = float(sigma_y)
    txy = float(tau_xy)
    theta = float(theta_deg)
    tol_esf = 1e-6

    fig = go.Figure()

    # Ejes de referencia (x, y)
    eje_len = 1.92
    fig.add_trace(
        go.Scatter(
            x=[-eje_len, eje_len, None, 0.0, 0.0],
            y=[0.0, 0.0, None, -eje_len, eje_len],
            mode="lines",
            name="Ejes (x, y)",
            line=dict(color="#cbd5e1", width=1.4, dash="dot"),
            hoverinfo="skip",
        )
    )
    fig.add_annotation(x=eje_len, y=-0.12, text="x", showarrow=False, font=dict(color="#64748b", size=12))
    fig.add_annotation(x=0.12, y=eje_len, text="y", showarrow=False, font=dict(color="#64748b", size=12))

    # Cuadrado del elemento diferencial (semilado = 0.72)
    h = 0.72
    fig.add_trace(
        go.Scatter(
            x=[h, -h, -h, h, h],
            y=[h, h, -h, -h, h],
            mode="lines",
            name="Elemento diferencial",
            fill="toself",
            fillcolor="rgba(82, 104, 66, 0.12)",
            line=dict(color="#3a4d30", width=2.6),
            hoverinfo="skip",
        )
    )

    # Plano de corte / eje x' si theta != 0
    if abs(theta) > 1e-6:
        t_rad = float(np.radians(theta))
        nx, ny = float(np.cos(t_rad)), float(np.sin(t_rad))
        fig.add_trace(
            go.Scatter(
                x=[-1.15 * ny, 1.15 * ny],
                y=[1.15 * nx, -1.15 * nx],
                mode="lines",
                name=f"Plano θ = {theta:+.1f}°",
                line=dict(color=_COLOR_VERDE, width=1.8, dash="dash"),
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            x=1.22 * nx,
            y=1.22 * ny,
            text=f"θ={theta:+.1f}°",
            showarrow=False,
            font=dict(color=_COLOR_VERDE, size=10),
            bgcolor="rgba(255,255,255,0.88)",
        )

    largo_flecha = 0.56
    # Esfuerzo normal sigma_x en caras +x y -x
    if abs(sx) > tol_esf:
        color_sx = "#1d4ed8" if sx > 0 else _COLOR_ROJO
        tipo_sx = "Tracción" if sx > 0 else "Compresión"
        for signo_cara in (1.0, -1.0):
            x_base = signo_cara * h
            if sx > 0:
                x0, x1 = x_base + 0.06 * signo_cara, x_base + (0.06 + largo_flecha) * signo_cara
            else:
                x0, x1 = x_base + (0.06 + largo_flecha) * signo_cara, x_base + 0.06 * signo_cara
            _agregar_flecha(fig, x0, 0.0, x1, 0.0, color_sx, ancho=2.6)
        fig.add_annotation(
            x=h + largo_flecha + 0.36,
            y=0.0,
            text=f"σx = {sx:+.2f} {unidad}<br>({tipo_sx})",
            showarrow=False,
            font=dict(color=color_sx, size=11),
            bgcolor="rgba(255,255,255,0.92)",
        )

    # Esfuerzo normal sigma_y en caras +y y -y
    if abs(sy) > tol_esf:
        color_sy = "#1d4ed8" if sy > 0 else _COLOR_ROJO
        tipo_sy = "Tracción" if sy > 0 else "Compresión"
        for signo_cara in (1.0, -1.0):
            y_base = signo_cara * h
            if sy > 0:
                y0, y1 = y_base + 0.06 * signo_cara, y_base + (0.06 + largo_flecha) * signo_cara
            else:
                y0, y1 = y_base + (0.06 + largo_flecha) * signo_cara, y_base + 0.06 * signo_cara
            _agregar_flecha(fig, 0.0, y0, 0.0, y1, color_sy, ancho=2.6)
        fig.add_annotation(
            x=0.0,
            y=h + largo_flecha + 0.32,
            text=f"σy = {sy:+.2f} {unidad} ({tipo_sy})",
            showarrow=False,
            font=dict(color=color_sy, size=11),
            bgcolor="rgba(255,255,255,0.92)",
        )

    # Esfuerzo cortante tau_xy en las 4 caras
    if abs(txy) > tol_esf:
        s_tau = 1.0 if txy > 0 else -1.0
        offset = h + 0.14
        medio_tau = 0.42
        pares_tau = [
            ((offset, -s_tau * medio_tau), (offset, s_tau * medio_tau)),
            ((-offset, s_tau * medio_tau), (-offset, -s_tau * medio_tau)),
            ((-s_tau * medio_tau, offset), (s_tau * medio_tau, offset)),
            ((s_tau * medio_tau, -offset), (-s_tau * medio_tau, -offset)),
        ]
        for (x0, y0), (x1, y1) in pares_tau:
            _agregar_flecha(fig, x0, y0, x1, y1, _COLOR_AMBAR, ancho=2.3)
        fig.add_annotation(
            x=h + 0.38,
            y=h + 0.34,
            text=f"τxy = {txy:+.2f} {unidad}",
            showarrow=False,
            font=dict(color=_COLOR_AMBAR, size=11),
            bgcolor="rgba(255,255,255,0.92)",
        )

    if abs(sx) <= tol_esf and abs(sy) <= tol_esf and abs(txy) <= tol_esf:
        fig.add_annotation(
            x=0.0,
            y=0.0,
            text="Sin esfuerzos aplicados",
            showarrow=False,
            font=dict(color="#475569", size=12),
            bgcolor="rgba(255,255,255,0.90)",
        )

    _estilo_base_layout(fig, f"Elemento diferencial en esfuerzo plano ({unidad})")
    fig.update_xaxes(range=[-2.35, 2.35], constrain="domain", visible=False)
    fig.update_yaxes(range=[-2.2, 2.25], scaleanchor="x", scaleratio=1, constrain="domain", visible=False)
    fig.update_layout(
        height=390,
        margin=dict(l=15, r=15, t=48, b=70),
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5),
    )
    return fig


def crear_grafico_envolvente_falla(resultado: dict[str, Any]) -> go.Figure | None:
    """Construye las envolventes 2D (Von Mises, Tresca, Mohr-Coulomb y Mohr Modificado) en (σ₁, σ₂)."""
    falla = resultado.get("falla")
    if falla is None:
        return None

    ent = resultado["entradas"]
    pri = resultado["principales"]
    u = ent["unidades"]
    sy_mat = falla.get("sy")
    syc_mat = falla.get("syc")
    sut_mat = falla.get("sut")
    suc_mat = falla.get("suc")

    s1 = float(pri["sigma_1"])
    s2 = float(pri["sigma_2"])

    fig = go.Figure()
    fig.add_hline(y=0.0, line=dict(color="#cbd5e1", width=1.1))
    fig.add_vline(x=0.0, line=dict(color="#cbd5e1", width=1.1))

    limites_ref: list[float] = [abs(s1), abs(s2), 10.0]

    if sy_mat is not None:
        sy_val = float(sy_mat)
        limites_ref.append(sy_val)
        ang = np.linspace(0.0, 2.0 * np.pi, 361)
        vm_s1 = sy_val * (np.cos(ang) + (1.0 / np.sqrt(3.0)) * np.sin(ang))
        vm_s2 = sy_val * (np.cos(ang) - (1.0 / np.sqrt(3.0)) * np.sin(ang))

        tresca_s1 = [sy_val, sy_val, 0.0, -sy_val, -sy_val, 0.0, sy_val]
        tresca_s2 = [0.0, sy_val, sy_val, 0.0, -sy_val, -sy_val, 0.0]

        fig.add_trace(
            go.Scatter(
                x=vm_s1,
                y=vm_s2,
                mode="lines",
                name="Elipse de Von Mises",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.07)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                hovertemplate=f"Límite Von Mises<br>σ₁: %{{x:.2f}} {u}<br>σ₂: %{{y:.2f}} {u}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=tresca_s1,
                y=tresca_s2,
                mode="lines",
                name="Hexágono de Tresca",
                line=dict(color="#b91c1c", width=2.2, dash="dash"),
                hovertemplate=f"Límite Tresca<br>σ₁: %{{x:.2f}} {u}<br>σ₂: %{{y:.2f}} {u}<extra></extra>",
            )
        )

        if syc_mat is not None and abs(float(syc_mat) - sy_val) > 1e-6:
            syc_val = float(syc_mat)
            limites_ref.append(syc_val)
            mcd_s1 = [sy_val, sy_val, 0.0, -syc_val, -syc_val, 0.0, sy_val]
            mcd_s2 = [0.0, sy_val, sy_val, 0.0, -syc_val, -syc_val, 0.0]
            fig.add_trace(
                go.Scatter(
                    x=mcd_s1,
                    y=mcd_s2,
                    mode="lines",
                    name="Mohr-Coulomb Dúctil",
                    line=dict(color="#0f766e", width=2.0, dash="dot"),
                    hovertemplate=f"Límite MC Dúctil<br>σ₁: %{{x:.2f}} {u}<br>σ₂: %{{y:.2f}} {u}<extra></extra>",
                )
            )

    if sut_mat is not None and suc_mat is not None:
        sut_val = float(sut_mat)
        suc_val = float(suc_mat)
        limites_ref.extend([sut_val, suc_val])

        mcf_s1 = [sut_val, sut_val, 0.0, -suc_val, -suc_val, 0.0, sut_val]
        mcf_s2 = [0.0, sut_val, sut_val, 0.0, -suc_val, -suc_val, 0.0]
        mm_s1 = [sut_val, sut_val, 0.0, -sut_val, -suc_val, -suc_val, 0.0, sut_val, sut_val]
        mm_s2 = [0.0, sut_val, sut_val, sut_val, 0.0, -suc_val, -suc_val, -sut_val, 0.0]

        fig.add_trace(
            go.Scatter(
                x=mm_s1,
                y=mm_s2,
                mode="lines",
                name="Mohr Modificado (Frágil)",
                fill="toself" if sy_mat is None else None,
                fillcolor="rgba(5, 150, 105, 0.07)" if sy_mat is None else None,
                line=dict(color=_COLOR_VERDE, width=2.4),
                hovertemplate=f"Límite Mohr Modificado<br>σ₁: %{{x:.2f}} {u}<br>σ₂: %{{y:.2f}} {u}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=mcf_s1,
                y=mcf_s2,
                mode="lines",
                name="Mohr-Coulomb Frágil",
                line=dict(color=_COLOR_AMBAR, width=2.1, dash="dashdot"),
                hovertemplate=f"Límite MC Frágil<br>σ₁: %{{x:.2f}} {u}<br>σ₂: %{{y:.2f}} {u}<extra></extra>",
            )
        )

    # Color del punto de operación según el conjunto de criterios activos
    estados_activos = [
        c for c in (
            falla.get("von_mises"),
            falla.get("tresca"),
            falla.get("mohr_coulomb_ductil"),
            falla.get("mohr_coulomb_fragil"),
            falla.get("mohr_modificado"),
        )
        if c is not None
    ]
    todos_seguros = all(bool(c["es_seguro"]) for c in estados_activos)
    alguno_seguro = any(bool(c["es_seguro"]) for c in estados_activos)
    if todos_seguros:
        color_punto = _COLOR_VERDE
        etiqueta_estado = "SEGURO (criterios activos)"
    elif alguno_seguro:
        color_punto = _COLOR_AMBAR
        etiqueta_estado = "ZONA CRÍTICA (discrepancia entre criterios)"
    else:
        color_punto = _COLOR_ROJO
        etiqueta_estado = "FALLA ESTÁTICA"

    fig.add_trace(
        go.Scatter(
            x=[0.0, s1],
            y=[0.0, s2],
            mode="lines",
            name="Línea de carga radial",
            line=dict(color=color_punto, width=1.8, dash="dot"),
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[s1],
            y=[s2],
            mode="markers+text",
            name=etiqueta_estado,
            marker=dict(size=12, color=color_punto, line=dict(color="white", width=1.5)),
            text=[f"  ({s1:.1f}, {s2:.1f})"],
            textposition="top right",
            hovertemplate=f"Estado actual: {etiqueta_estado}<br>σ₁: %{{x:.2f}} {u}<br>σ₂: %{{y:.2f}} {u}<extra></extra>",
        )
    )

    lim_max = max(limites_ref) * 1.18
    rango_x, rango_y = _rango_simetrico_desde_limites(-lim_max, lim_max, -lim_max, lim_max, margen_rel=0.08)

    if sy_mat is not None and sut_mat is None:
        titulo_env = f"Envolventes de falla en esfuerzo plano (Sy = {float(sy_mat):.1f} {u})"
    elif sy_mat is None and sut_mat is not None:
        titulo_env = f"Envolventes frágiles en esfuerzo plano (Sut = {float(sut_mat):.1f}, Suc = {float(suc_mat):.1f} {u})"
    else:
        titulo_env = f"Envolventes de falla en esfuerzo plano (Sy = {float(sy_mat):.1f}, Sut = {float(sut_mat):.1f} {u})"

    _estilo_base_layout(fig, titulo_env)
    fig.update_xaxes(title_text=f"σ₁ ({u})", range=rango_x, gridcolor=_COLOR_REJILLA, zeroline=False)
    fig.update_yaxes(
        title_text=f"σ₂ ({u})",
        range=rango_y,
        scaleanchor="x",
        scaleratio=1,
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_layout(
        height=540,
        margin=dict(l=60, r=30, t=58, b=115),
        legend=dict(y=-0.18),
    )
    return fig


def crear_grafico_distribucion_cilindro(resultado_cilindro: dict[str, Any]) -> go.Figure:
    """Grafica la distribución radial de esfuerzos a través del espesor del cilindro."""
    ent = resultado_cilindro["entradas"]
    cla = resultado_cilindro["clasificacion"]
    dist = resultado_cilindro["distribucion"]
    crit = resultado_cilindro["punto_critico"]

    u = ent["unidades"]
    u_len = ent["unidad_longitud"]
    geometria = ent.get("geometria", "cilindro")
    radios = dist["r"]
    r_crit = float(crit["r"])

    fig = go.Figure()
    fig.add_hline(y=0.0, line=dict(color="#94a3b8", width=1.1))

    nombre_theta = "σ_θ = σ_φ (tangencial / meridiano)" if geometria == "esfera" else "σ_θ (tangencial / aro)"
    fig.add_trace(
        go.Scatter(
            x=radios,
            y=dist["sigma_theta"],
            mode="lines",
            name=nombre_theta,
            line=dict(color=_COLOR_AZUL_ING, width=2.8),
            hovertemplate=f"r: %{{x:.2f}} {u_len}<br>σ_θ: %{{y:.2f}} {u}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=radios,
            y=dist["sigma_r"],
            mode="lines",
            name="σ_r (radial)",
            line=dict(color=_COLOR_ROJO, width=2.5),
            hovertemplate=f"r: %{{x:.2f}} {u_len}<br>σ_r: %{{y:.2f}} {u}<extra></extra>",
        )
    )
    if geometria != "esfera":
        fig.add_trace(
            go.Scatter(
                x=radios,
                y=dist["sigma_z"],
                mode="lines",
                name="σ_z (axial)",
                line=dict(color=_COLOR_VERDE, width=2.2, dash="dash"),
                hovertemplate=f"r: %{{x:.2f}} {u_len}<br>σ_z: %{{y:.2f}} {u}<extra></extra>",
            )
        )

    tau_vals = dist["tau_theta_z"]
    if any(abs(v) > 1e-9 for v in tau_vals):
        fig.add_trace(
            go.Scatter(
                x=radios,
                y=tau_vals,
                mode="lines",
                name="τ_θz (torsión)",
                line=dict(color=_COLOR_AMBAR, width=2.2, dash="dot"),
                hovertemplate=f"r: %{{x:.2f}} {u_len}<br>τ_θz: %{{y:.2f}} {u}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=radios,
            y=dist["sigma_vm_3d"],
            mode="lines",
            name="σ'_VM (3D equivalente)",
            line=dict(color=_COLOR_TEXTO, width=2.4, dash="dashdot"),
            hovertemplate=f"r: %{{x:.2f}} {u_len}<br>σ'_VM: %{{y:.2f}} {u}<extra></extra>",
        )
    )

    fig.add_vline(
        x=r_crit,
        line=dict(color=_COLOR_ROJO, width=1.8, dash="dot"),
        annotation_text=f"Punto crítico (r = {r_crit:.2f} {u_len})",
        annotation_position="top right" if abs(r_crit - float(ent["r_i"])) < 1e-6 else "top left",
        annotation_font=dict(color=_COLOR_ROJO, size=11),
    )

    etiqueta_teoria = "Lamé (pared gruesa)" if cla["teoria_aplicada"] == "pared_gruesa" else "Pared delgada"
    etiqueta_geom = "Esfera" if geometria == "esfera" else "Cilindro"
    _estilo_base_layout(
        fig,
        f"Distribución radial ({etiqueta_geom}) — {etiqueta_teoria} ({u})",
    )
    fig.update_xaxes(
        title_text=f"Radio r ({u_len})  [rᵢ = {ent['r_i']:.2f} → rₒ = {ent['r_o']:.2f}]",
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_yaxes(
        title_text=f"Esfuerzo ({u})",
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_layout(
        height=500,
        margin=dict(l=60, r=30, t=58, b=125),
        legend=dict(y=-0.20),
    )
    return fig


def crear_grafico_dcl_viga(
    longitud: float,
    apoyos: list[dict[str, Any]],
    cargas: list[dict[str, Any]],
    reacciones: dict[str, Any] | None = None,
    unidades: str = "MPa",
    x_crit: float | None = None,
    poleas: list[dict[str, Any]] | None = None,
) -> go.Figure:
    """Dibuja el Diagrama de Cuerpo Libre (DCL) interactivo de la viga o eje."""
    u_len = "m" if unidades == "MPa" else "ft"
    u_sec = "mm" if unidades == "MPa" else "in"
    u_f = "kN" if unidades == "MPa" else "kip"
    u_dist = "kN/m" if unidades == "MPa" else "kip/ft"
    u_m = "kN·m" if unidades == "MPa" else "kip·ft"
    largo = max(float(longitud), 0.1)

    fig = go.Figure()

    # Barra estructural de 0 a L
    fig.add_trace(
        go.Scatter(
            x=[0.0, largo],
            y=[0.0, 0.0],
            mode="lines",
            name="Viga / Eje",
            line=dict(color=_COLOR_AZUL_ING, width=10),
            hoverinfo="skip",
        )
    )

    # Poleas y engranes montados sobre el eje
    if poleas:
        max_d = max((float(p.get("diametro", 1.0)) for p in poleas), default=1.0)
        for idx_p, pol in enumerate(poleas):
            xp = float(pol.get("x", 0.0))
            diam = float(pol.get("diametro", 1.0))
            etq_p = str(pol.get("etiqueta") or f"Polea {idx_p + 1}")
            modo_p = str(pol.get("modo", "correa"))
            alto_rel = 0.24 + 0.22 * (diam / max(max_d, 1e-6))
            w_disk = max(0.014 * largo, 0.025)
            color_p = "#3a4d30" if modo_p == "correa" else "#6b4f2b"
            fig.add_trace(
                go.Scatter(
                    x=[xp - w_disk, xp + w_disk, xp + w_disk, xp - w_disk, xp - w_disk],
                    y=[-alto_rel, -alto_rel, alto_rel, alto_rel, -alto_rel],
                    mode="lines",
                    name="Polea / Engrane",
                    showlegend=(idx_p == 0),
                    fill="toself",
                    fillcolor="rgba(82, 104, 66, 0.26)" if modo_p == "correa" else "rgba(180, 120, 40, 0.24)",
                    line=dict(color=color_p, width=2.2),
                    hovertemplate=(
                        f"{etq_p} ({modo_p}) en x={xp:.2f} {u_len}<br>"
                        f"Ø={diam:g} {u_sec}<extra></extra>"
                    ),
                )
            )
            fig.add_annotation(
                x=xp,
                y=alto_rel + 0.14 if idx_p % 2 == 0 else -(alto_rel + 0.16),
                text=f"{etq_p} (Ø{diam:g} {u_sec})",
                showarrow=False,
                font=dict(color=color_p, size=10),
                bgcolor="rgba(255,255,255,0.88)",
            )

    # Apoyos
    for idx, ap in enumerate(apoyos):
        tipo_ap = str(ap.get("tipo", "")).lower()
        xa = float(ap.get("x", 0.0))
        if tipo_ap == "empotrado":
            fig.add_trace(
                go.Scatter(
                    x=[xa, xa],
                    y=[-0.45, 0.45],
                    mode="lines",
                    name="Apoyo empotrado" if idx == 0 else "Empotrado",
                    showlegend=(idx == 0),
                    line=dict(color="#334155", width=6),
                    hovertemplate=f"Empotramiento en x={xa:.2f} {u_len}<extra></extra>",
                )
            )
        else:
            simbolo = "triangle-up" if tipo_ap == "pasador" else "circle"
            etiqueta_ap = "Pasador (articulado)" if tipo_ap == "pasador" else "Rodillo"
            fig.add_trace(
                go.Scatter(
                    x=[xa],
                    y=[-0.16],
                    mode="markers",
                    name=etiqueta_ap,
                    marker=dict(size=16, color="#475569", symbol=simbolo),
                    hovertemplate=f"{etiqueta_ap} en x={xa:.2f} {u_len}<extra></extra>",
                )
            )

    # Cargas externas
    for cg in cargas:
        tipo = str(cg.get("tipo", "")).lower()
        if tipo == "puntual":
            xp = float(cg.get("x", cg.get("x_inicio", 0.0)))
            val = float(cg.get("valor", 0.0))
            if val <= 0:
                y0, y1 = 0.85, 0.08
                pos_txt = 0.96
            else:
                y0, y1 = -0.85, -0.08
                pos_txt = -0.96
            _agregar_flecha(fig, xp, y0, xp, y1, _COLOR_ROJO, ancho=2.8)
            fig.add_annotation(
                x=xp,
                y=pos_txt,
                text=f"P = {val:+.2f} {u_f}",
                showarrow=False,
                font=dict(color=_COLOR_ROJO, size=11),
                bgcolor="rgba(255,255,255,0.88)",
            )
        elif tipo == "distribuida":
            a = float(cg.get("x_inicio", 0.0))
            b = float(cg.get("x_fin", largo))
            w1 = float(cg.get("valor", 0.0))
            w2 = float(cg.get("valor_fin", w1) if cg.get("valor_fin") is not None else w1)
            if b > a:
                h_max = max(abs(w1), abs(w2), 1e-6)
                s1 = -w1 / h_max * 0.60  # Carga negativa (↓) se dibuja por encima de la barra
                s2 = -w2 / h_max * 0.60
                base1 = 0.08 if s1 >= 0 else -0.08
                base2 = 0.08 if s2 >= 0 else -0.08
                fig.add_trace(
                    go.Scatter(
                        x=[a, a, b, b, a],
                        y=[base1, base1 + s1, base2 + s2, base2, base1],
                        mode="lines",
                        name="Carga distribuida",
                        fill="toself",
                        fillcolor="rgba(220, 38, 38, 0.14)",
                        line=dict(color=_COLOR_ROJO, width=1.8),
                        hovertemplate=f"w: {w1:.2f} → {w2:.2f} {u_dist}<extra></extra>",
                    )
                )
                for xf in np.linspace(a, b, 5):
                    w_loc = w1 + (w2 - w1) * ((xf - a) / (b - a))
                    if abs(w_loc) > 1e-9:
                        if w_loc < 0:
                            _agregar_flecha(fig, float(xf), 0.68, float(xf), 0.10, _COLOR_ROJO, ancho=1.7)
                        else:
                            _agregar_flecha(fig, float(xf), -0.68, float(xf), -0.10, _COLOR_ROJO, ancho=1.7)
                fig.add_annotation(
                    x=0.5 * (a + b),
                    y=0.82 if (w1 + w2) <= 0 else -0.82,
                    text=f"w = {w1:g}" + (f"→{w2:g}" if abs(w2 - w1) > 1e-6 else "") + f" {u_dist}",
                    showarrow=False,
                    font=dict(color=_COLOR_ROJO, size=11),
                    bgcolor="rgba(255,255,255,0.88)",
                )
        elif tipo == "momento":
            xm = float(cg.get("x", cg.get("x_inicio", 0.0)))
            val = float(cg.get("valor", 0.0))
            fig.add_trace(
                go.Scatter(
                    x=[xm],
                    y=[0.0],
                    mode="markers+text",
                    name="Momento concentrado",
                    marker=dict(size=12, color=_COLOR_AMBAR, symbol="circle-open", line=dict(width=3, color=_COLOR_AMBAR)),
                    text=[f"M={val:+.2f} {u_m}"],
                    textposition="top center",
                    textfont=dict(color=_COLOR_AMBAR, size=11),
                    hovertemplate=f"Momento en x={xm:.2f} {u_len}: {val:+.2f} {u_m}<extra></extra>",
                )
            )
        elif tipo == "axial":
            xa = float(cg.get("x", cg.get("x_inicio", 0.0)))
            val = float(cg.get("valor", 0.0))
            dx = 0.09 * largo if val >= 0 else -0.09 * largo
            _agregar_flecha(fig, xa, 0.0, xa + dx, 0.0, "#7c3aed", ancho=2.6)
            fig.add_annotation(
                x=xa + 0.5 * dx,
                y=0.22,
                text=f"Fₓ={val:+.2f} {u_f}",
                showarrow=False,
                font=dict(color="#7c3aed", size=11),
                bgcolor="rgba(255,255,255,0.88)",
            )
        elif tipo == "torque":
            xt = float(cg.get("x", cg.get("x_inicio", 0.0)))
            val = float(cg.get("valor", 0.0))
            fig.add_trace(
                go.Scatter(
                    x=[xt],
                    y=[0.0],
                    mode="markers+text",
                    name="Torque aplicado",
                    marker=dict(size=13, color="#0284c7", symbol="bowtie"),
                    text=[f"T={val:+.2f} {u_m}"],
                    textposition="bottom center",
                    textfont=dict(color="#0284c7", size=11),
                    hovertemplate=f"Torque en x={xt:.2f} {u_len}: {val:+.2f} {u_m}<extra></extra>",
                )
            )

    # Reacciones calculadas (flechas verdes hacia arriba o abajo)
    if reacciones is not None:
        for ap_r in reacciones.get("reacciones_apoyos", []):
            xr = float(ap_r["x"])
            ry = float(ap_r["ry"])
            if abs(ry) > 1e-6:
                if ry >= 0:
                    _agregar_flecha(fig, xr, -0.78, xr, -0.22, _COLOR_VERDE, ancho=2.5)
                    y_txt = -0.92
                else:
                    _agregar_flecha(fig, xr, 0.78, xr, 0.22, _COLOR_VERDE, ancho=2.5)
                    y_txt = 0.92
                fig.add_annotation(
                    x=xr,
                    y=y_txt,
                    text=f"R={ry:+.2f} {u_f}",
                    showarrow=False,
                    font=dict(color=_COLOR_VERDE, size=11),
                    bgcolor="rgba(255,255,255,0.88)",
                )
            m_reac = float(ap_r.get("m", 0.0))
            if abs(m_reac) > 1e-6:
                fig.add_annotation(
                    x=xr,
                    y=0.55,
                    text=f"M_reac={m_reac:+.2f} {u_m}",
                    showarrow=False,
                    font=dict(color=_COLOR_VERDE, size=11),
                    bgcolor="rgba(255,255,255,0.88)",
                )

    if x_crit is not None:
        fig.add_vline(
            x=float(x_crit),
            line=dict(color=_COLOR_ROJO, width=1.6, dash="dot"),
            annotation_text=f"x_crit = {float(x_crit):.3f} {u_len}",
            annotation_position="top right" if float(x_crit) < 0.8 * largo else "top left",
            annotation_font=dict(color=_COLOR_ROJO, size=11),
        )

    _estilo_base_layout(fig, f"Diagrama de Cuerpo Libre (L = {largo:.2f} {u_len})")
    fig.update_xaxes(
        title_text=f"Posición x ({u_len})",
        range=[-0.12 * largo, 1.12 * largo],
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_yaxes(range=[-1.25, 1.25], visible=False)
    fig.update_layout(
        height=340,
        margin=dict(l=45, r=30, t=55, b=95),
        legend=dict(y=-0.24),
    )
    return fig


def crear_grafico_diagramas_v_m(resultado_viga: dict[str, Any]) -> go.Figure:
    """Construye los diagramas apilados de Cortante V(x) y Momento Flector M(x)."""
    ent = resultado_viga["entradas"]
    diag = resultado_viga["diagramas"]
    ext = resultado_viga["extremos_diagramas"]
    crit = resultado_viga["punto_critico"]

    u_len = ent["unidad_longitud_viga"]
    u_f = ent["unidad_fuerza"]
    u_m = ent["unidad_momento"]
    xs = diag["x"]
    vs = diag["v"]
    ms = diag["m"]
    x_crit = float(crit["x"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            f"Fuerza Cortante V(x) [{u_f}]  (|V|_max = {ext['v_max_abs']:.2f} {u_f})",
            f"Momento Flector M(x) [{u_m}]  (|M|_max = {ext['m_max_abs']:.2f} {u_m})",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=vs,
            mode="lines",
            name=f"V(x) [{u_f}]",
            fill="tozeroy",
            fillcolor="rgba(30, 58, 138, 0.14)",
            line=dict(color=_COLOR_AZUL_ING, width=2.5),
            hovertemplate=f"x: %{{x:.3f}} {u_len}<br>V: %{{y:.2f}} {u_f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ms,
            mode="lines",
            name=f"M(x) [{u_m}]",
            fill="tozeroy",
            fillcolor="rgba(5, 150, 105, 0.14)",
            line=dict(color=_COLOR_VERDE, width=2.5),
            hovertemplate=f"x: %{{x:.3f}} {u_len}<br>M: %{{y:.2f}} {u_m}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    for fila in (1, 2):
        fig.add_hline(y=0.0, line=dict(color="#94a3b8", width=1.1), row=fila, col=1)
        fig.add_vline(
            x=x_crit,
            line=dict(color=_COLOR_ROJO, width=1.6, dash="dot"),
            row=fila,
            col=1,
        )

    _estilo_base_layout(fig, "Diagramas de Cortante V(x) y Momento Flector M(x)")
    fig.update_annotations(font=dict(color=_COLOR_TEXTO, size=13))
    fig.update_xaxes(
        title_text=f"Posición x ({u_len})",
        gridcolor=_COLOR_REJILLA,
        title_font=dict(color=_COLOR_TEXTO),
        tickfont=dict(color=_COLOR_TEXTO),
        row=2,
        col=1,
    )
    fig.update_xaxes(gridcolor=_COLOR_REJILLA, tickfont=dict(color=_COLOR_TEXTO), row=1, col=1)
    fig.update_yaxes(
        title_text=f"V ({u_f})",
        gridcolor=_COLOR_REJILLA,
        title_font=dict(color=_COLOR_TEXTO),
        tickfont=dict(color=_COLOR_TEXTO),
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text=f"M ({u_m})",
        gridcolor=_COLOR_REJILLA,
        title_font=dict(color=_COLOR_TEXTO),
        tickfont=dict(color=_COLOR_TEXTO),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=560,
        margin=dict(l=60, r=30, t=70, b=95),
        legend=dict(y=-0.16),
    )
    return fig


def crear_grafico_seccion_viga(resultado_viga: dict[str, Any]) -> go.Figure:
    """Dibuja la sección transversal de la viga/eje centrada en el eje neutro (y = 0) con el punto crítico."""
    ent = resultado_viga["entradas"]
    sec = resultado_viga["seccion_calculada"]
    crit = resultado_viga["punto_critico"]

    u = ent["unidades"]
    u_sec = ent["unidad_longitud_seccion"]
    tipo = sec["tipo"]
    dims = sec["dimensiones"]
    y_crit = float(crit["y"])

    fig = go.Figure()

    if tipo == "rectangular":
        hb = 0.5 * float(dims["b"])
        hh = 0.5 * float(dims["h"])
        fig.add_trace(
            go.Scatter(
                x=[-hb, hb, hb, -hb, -hb],
                y=[-hh, -hh, hh, hh, -hh],
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Sección rectangular",
            )
        )
        max_dim = max(hb, hh)
    elif tipo in ("circular_maciza", "circular_hueca"):
        ro = float(dims.get("r", dims.get("r_o", 1.0)))
        th = np.linspace(0.0, 2.0 * np.pi, 180)
        fig.add_trace(
            go.Scatter(
                x=(ro * np.cos(th)).tolist(),
                y=(ro * np.sin(th)).tolist(),
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Contorno exterior",
            )
        )
        if tipo == "circular_hueca":
            ri = float(dims["r_i"])
            fig.add_trace(
                go.Scatter(
                    x=(ri * np.cos(th)).tolist(),
                    y=(ri * np.sin(th)).tolist(),
                    mode="lines",
                    fill="toself",
                    fillcolor="#ffffff",
                    line=dict(color=_COLOR_AZUL_ING, width=2.0, dash="dash"),
                    name="Hueco interior",
                )
            )
        max_dim = ro
    elif tipo == "perfil_i":
        hh = 0.5 * float(dims["h"])
        hbf = 0.5 * float(dims["b_f"])
        htw = 0.5 * float(dims["t_w"])
        yw = 0.5 * float(dims["h_w"])
        xs = [-hbf, hbf, hbf, htw, htw, hbf, hbf, -hbf, -hbf, -htw, -htw, -hbf, -hbf]
        ys = [-hh, -hh, -yw, -yw, yw, yw, hh, hh, yw, yw, -yw, -yw, -hh]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Perfil I",
            )
        )
        max_dim = max(hbf, hh)
    else:  # perfil_t
        hbf = 0.5 * float(dims["b_f"])
        htw = 0.5 * float(dims["t_w"])
        y_sup = float(sec["y_sup"])
        y_inf = float(sec["y_inf"])
        y_union = float(dims["y_union"])
        xs = [-htw, htw, htw, hbf, hbf, -hbf, -hbf, -htw, -htw]
        ys = [y_inf, y_inf, y_union, y_union, y_sup, y_sup, y_union, y_union, y_inf]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                fill="toself",
                fillcolor="rgba(30, 58, 138, 0.10)",
                line=dict(color=_COLOR_AZUL_ING, width=2.5),
                name="Perfil T",
            )
        )
        max_dim = max(hbf, abs(y_sup), abs(y_inf))

    lim = max(max_dim * 1.45, 1.0)
    fig.add_hline(y=0.0, line=dict(color=_COLOR_GRIS_SUAVE, width=1.4, dash="dash"))
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[y_crit],
            mode="markers+text",
            text=[f"  Crítico ({crit['etiqueta_y']})"],
            textposition="top right" if y_crit >= 0 else "bottom right",
            textfont=dict(color=_COLOR_ROJO, size=11),
            marker=dict(size=11, color=_COLOR_ROJO, symbol="diamond"),
            name=f"Punto crítico (σx={crit['sigma_x']:.2f}, τxy={crit['tau_xy']:.2f} {u})",
        )
    )

    nota_sec = (
        f"A = {sec['area']:.1f} {u_sec}² · I = {sec['inercia']:.1f} {u_sec}⁴<br>"
        f"ȳ = {sec['y_bar']:.2f} {u_sec} · y_sup = {sec['y_sup']:+.2f}, y_inf = {sec['y_inf']:+.2f} {u_sec}"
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
        font=dict(color=_COLOR_TEXTO, size=10),
        text=nota_sec,
    )

    _estilo_base_layout(fig, f"Sección transversal ({tipo}) centrada en E.N. (y = 0)")
    fig.update_xaxes(title_text=f"z ({u_sec})", range=[-lim, lim], gridcolor=_COLOR_REJILLA, zeroline=False)
    fig.update_yaxes(
        title_text=f"y desde E.N. ({u_sec})",
        range=[-lim, lim],
        scaleanchor="x",
        scaleratio=1,
        gridcolor=_COLOR_REJILLA,
        zeroline=False,
    )
    fig.update_layout(
        height=430,
        margin=dict(l=55, r=25, t=55, b=95),
        legend=dict(y=-0.20),
    )
    return fig


def crear_grafico_concentrador_chaflan(kt: float = 1.8) -> go.Figure:
    """Dibuja un eje escalonado con chaflán/filete de hombro, líneas de flujo y pico Kt·σ_nom."""
    fig = go.Figure()

    # Geometría normalizada: parte ancha (x in [-2.6, -0.35], |y|<=1.0), chaflán/filete ([-0.35, 0.0]), parte angosta ([0.0, 2.5], |y|<=0.55)
    t_arc = np.linspace(0.0, 0.5 * np.pi, 16)
    r_vis = 0.25
    x_fillet_sup = -0.25 + r_vis * np.sin(t_arc)
    y_fillet_sup = 0.55 + r_vis * (1.0 - np.cos(t_arc))

    xs_contorno = (
        [-2.6, -0.25, -0.25]
        + [float(v) for v in x_fillet_sup]
        + [2.4, 2.4]
        + [float(v) for v in reversed(x_fillet_sup)]
        + [-0.25, -0.25, -2.6, -2.6]
    )
    ys_contorno = (
        [1.0, 1.0, 0.80]
        + [float(v) for v in y_fillet_sup]
        + [0.55, -0.55]
        + [-float(v) for v in reversed(y_fillet_sup)]
        + [-0.80, -1.0, -1.0, 1.0]
    )

    fig.add_trace(
        go.Scatter(
            x=xs_contorno,
            y=ys_contorno,
            mode="lines",
            fill="toself",
            fillcolor="rgba(148, 163, 184, 0.16)",
            line=dict(color=_COLOR_TEXTO, width=2.4),
            name="Eje escalonado con chaflán (r)",
            hoverinfo="skip",
        )
    )

    # Líneas de flujo de esfuerzos (aprietan al rodear el chaflán/filete)
    xs_flujo = np.linspace(-2.5, 2.3, 90)
    y_starts = [-0.88, -0.68, -0.46, -0.23, 0.0, 0.23, 0.46, 0.68, 0.88]
    for idx_f, y0 in enumerate(y_starts):
        # Transición suave sigmoide desde D (|y|<=1.0) hacia d (|y|<=0.55) centrada antes de x=0
        trans = 0.5 * (1.0 + np.tanh(4.2 * (xs_flujo + 0.12)))
        y_end = y0 * 0.50
        y_curve = y0 * (1.0 - trans) + y_end * trans
        fig.add_trace(
            go.Scatter(
                x=xs_flujo,
                y=y_curve,
                mode="lines",
                line=dict(color="#2563eb", width=1.5),
                name="Flujo de esfuerzos" if idx_f == 0 else "flujo",
                showlegend=(idx_f == 0),
                hoverinfo="skip",
            )
        )

    # Flechas de tracción aplicada en extremos
    _agregar_flecha(fig, -2.65, 0.0, -3.15, 0.0, _COLOR_AZUL_ING, ancho=2.6)
    _agregar_flecha(fig, 2.45, 0.0, 2.95, 0.0, _COLOR_AZUL_ING, ancho=2.6)
    fig.add_annotation(x=-2.9, y=0.22, text="F", showarrow=False, font=dict(color=_COLOR_AZUL_ING, size=12))
    fig.add_annotation(x=2.7, y=0.22, text="F", showarrow=False, font=dict(color=_COLOR_AZUL_ING, size=12))

    # Zonas críticas rojas justo en el radio del chaflán
    fig.add_trace(
        go.Scatter(
            x=[-0.08, -0.08],
            y=[0.57, -0.57],
            mode="markers",
            marker=dict(size=12, color=_COLOR_ROJO, symbol="circle-open", line=dict(width=3, color=_COLOR_ROJO)),
            name=f"Pico de esfuerzos σ_max = {kt:.1f} · σ_nom",
        )
    )

    # Perfil comparativo en la sección angosta (x_base = 1.1): uniforme vs. concentrado
    y_prof = np.linspace(-0.52, 0.52, 41)
    x_base_p = 1.05
    x_nom = np.full_like(y_prof, x_base_p + 0.42)
    # En la garganta cerca del chaflán el esfuerzo sube hacia los bordes
    factor_borde = 1.0 + (kt - 1.0) * (np.abs(y_prof) / 0.52) ** 3
    x_pico = x_base_p + 0.42 * factor_borde
    fig.add_trace(
        go.Scatter(
            x=x_nom,
            y=y_prof,
            mode="lines",
            line=dict(color="#64748b", width=1.8, dash="dash"),
            name="σ_nom uniforme",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_pico,
            y=y_prof,
            mode="lines",
            line=dict(color=_COLOR_ROJO, width=2.4),
            name="Perfil real junto al chaflán",
        )
    )

    # Cotas y explicaciones clave
    fig.add_annotation(x=-1.65, y=1.18, text="Zona ancha (D)", showarrow=False, font=dict(color=_COLOR_TEXTO, size=11))
    fig.add_annotation(x=1.45, y=0.72, text="Zona angosta (d)", showarrow=False, font=dict(color=_COLOR_TEXTO, size=11))
    fig.add_annotation(
        x=-0.08,
        y=0.60,
        ax=-0.55,
        ay=1.22,
        text=f"Chaflán / radio r<br><b>σ_max = {kt:.1f} × σ_nom</b>",
        showarrow=True,
        arrowhead=2,
        arrowcolor=_COLOR_ROJO,
        font=dict(color=_COLOR_ROJO, size=11),
        bgcolor="rgba(255,255,255,0.92)",
    )
    fig.add_annotation(
        x=1.82,
        y=-0.78,
        text="Si r es muy pequeño → Kt sube<br>Si r es más amplio → Kt baja",
        showarrow=False,
        font=dict(color="#334155", size=10),
        bgcolor="rgba(255,255,255,0.90)",
    )

    _estilo_base_layout(fig, f"Concentrador de esfuerzos en eje con chaflán / filete (Kt = {kt:.1f})")
    fig.update_xaxes(range=[-3.4, 3.25], constrain="domain", visible=False)
    fig.update_yaxes(range=[-1.45, 1.55], scaleanchor="x", scaleratio=1, constrain="domain", visible=False)
    fig.update_layout(
        height=390,
        margin=dict(l=15, r=15, t=48, b=82),
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
    )
    return fig
