"""Módulo determinista de vigas, ejes y esfuerzos combinados con ecuaciones de singularidad.

Convención de signos (Beer & Johnston / Hibbeler / Shigley):
- Eje x a lo largo de la viga [0, L]; eje y positivo hacia arriba.
- Cargas puntuales y distribuidas positivas apuntan hacia arriba (+y); negativas hacia abajo (-y).
- Momento concentrado aplicado positivo es antihorario (CCW), produciendo salto -M0<x-a>^0 en M(x).
- Cortante interno V(x): suma de fuerzas hacia arriba a la izquierda del corte.
- Momento flector interno M(x): positivo produce compresión en fibra superior (+y) y tracción en -y.
- Fuerza axial interna N(x): positiva en tracción; carga axial externa positiva apunta hacia +x.

Unidades consistentes:
- `unidades == "MPa"`: longitud de viga en `m`, dimensiones de sección en `mm`, fuerzas en `kN`,
  distribuidas en `kN/m`, momentos/torques en `kN·m`, esfuerzos en `MPa`.
- `unidades == "ksi"`: longitud de viga en `ft`, dimensiones de sección en `in`, fuerzas en `kip`,
  distribuidas en `kip/ft`, momentos/torques en `kip·ft`, esfuerzos en `ksi`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.mohr import UNIDADES_VALIDAS, _validar_numero_finito, calcular_mohr_2d

SECCIONES_VALIDAS: tuple[str, ...] = (
    "rectangular",
    "circular_maciza",
    "circular_hueca",
    "perfil_i",
    "perfil_t",
)
TIPOS_APOYO_VALIDOS: frozenset[str] = frozenset({"pasador", "rodillo", "empotrado"})
TIPOS_CARGA_VALIDOS: frozenset[str] = frozenset(
    {"puntual", "distribuida", "momento", "axial", "torque"}
)
_TOL: float = 1e-9
_EPS_DISCONT: float = 1e-7


def _macaulay(x: np.ndarray, a: float, n: int) -> np.ndarray:
    """Evalúa la función de singularidad de Macaulay <x - a>^n."""
    if n == 0:
        return np.where(x >= a, 1.0, 0.0)
    return np.where(x >= a, (x - a) ** n, 0.0)


def calcular_propiedades_seccion(seccion: dict[str, Any]) -> dict[str, Any]:
    """Calcula área, inercia, J polar y puntos candidatos `y` de la sección transversal."""
    if not isinstance(seccion, dict):
        raise ValueError("'seccion' debe ser un diccionario.")
    tipo = str(seccion.get("tipo", "")).strip().lower()
    if tipo not in SECCIONES_VALIDAS:
        raise ValueError(f"Tipo de sección inválido '{tipo}'. Permitidos: {SECCIONES_VALIDAS}.")

    advertencias: list[str] = []
    candidatos_y: list[dict[str, Any]] = []

    if tipo == "rectangular":
        b = _validar_numero_finito(seccion.get("b"), "seccion.b")  # type: ignore[arg-type]
        h = _validar_numero_finito(seccion.get("h"), "seccion.h")  # type: ignore[arg-type]
        if b <= 0.0 or h <= 0.0:
            raise ValueError("Las dimensiones 'b' y 'h' de la sección rectangular deben ser > 0.")
        area = b * h
        inercia = b * (h**3) / 12.0
        c = 0.5 * h
        q_neutro = b * (h**2) / 8.0
        j_polar = None
        dimensiones = {"b": float(b), "h": float(h)}
        candidatos_y = [
            {"etiqueta": "Fibra superior (+c)", "categoria": "fibra_extrema", "y": c, "q": 0.0, "t": b, "modo_torsion": "rect_largo"},
            {"etiqueta": "Eje neutro (y = 0)", "categoria": "eje_neutro", "y": 0.0, "q": q_neutro, "t": b, "modo_torsion": "rect_largo"},
            {"etiqueta": "Fibra inferior (-c)", "categoria": "fibra_extrema", "y": -c, "q": 0.0, "t": b, "modo_torsion": "rect_largo"},
        ]

    elif tipo == "circular_maciza":
        d = _validar_numero_finito(seccion.get("d"), "seccion.d")  # type: ignore[arg-type]
        if d <= 0.0:
            raise ValueError("El diámetro 'd' debe ser > 0.")
        r = 0.5 * d
        area = float(0.25 * np.pi * (d**2))
        inercia = float((np.pi * (d**4)) / 64.0)
        j_polar = float((np.pi * (d**4)) / 32.0)
        c = r
        q_neutro = (2.0 / 3.0) * (r**3)
        dimensiones = {"d": float(d), "r": float(r)}
        candidatos_y = [
            {"etiqueta": "Fibra superior (+r)", "categoria": "fibra_extrema", "y": c, "q": 0.0, "t": d, "modo_torsion": "circular_superficie"},
            {"etiqueta": "Eje neutro lateral (y = 0)", "categoria": "eje_neutro", "y": 0.0, "q": q_neutro, "t": d, "modo_torsion": "circular_superficie"},
            {"etiqueta": "Fibra inferior (-r)", "categoria": "fibra_extrema", "y": -c, "q": 0.0, "t": d, "modo_torsion": "circular_superficie"},
        ]

    elif tipo == "circular_hueca":
        d_o = _validar_numero_finito(seccion.get("d_o"), "seccion.d_o")  # type: ignore[arg-type]
        d_i = _validar_numero_finito(seccion.get("d_i"), "seccion.d_i")  # type: ignore[arg-type]
        if d_i <= 0.0 or d_o <= d_i:
            raise ValueError("En sección circular hueca debe cumplirse 0 < d_i < d_o.")
        ro = 0.5 * d_o
        ri = 0.5 * d_i
        area = float(0.25 * np.pi * (d_o**2 - d_i**2))
        inercia = float((np.pi / 64.0) * (d_o**4 - d_i**4))
        j_polar = float((np.pi / 32.0) * (d_o**4 - d_i**4))
        c = ro
        q_neutro = (2.0 / 3.0) * (ro**3 - ri**3)
        t_neutro = d_o - d_i
        dimensiones = {"d_o": float(d_o), "d_i": float(d_i), "r_o": float(ro), "r_i": float(ri)}
        candidatos_y = [
            {"etiqueta": "Fibra superior (+r_o)", "categoria": "fibra_extrema", "y": c, "q": 0.0, "t": t_neutro, "modo_torsion": "circular_superficie"},
            {"etiqueta": "Eje neutro lateral (y = 0)", "categoria": "eje_neutro", "y": 0.0, "q": q_neutro, "t": t_neutro, "modo_torsion": "circular_superficie"},
            {"etiqueta": "Fibra inferior (-r_o)", "categoria": "fibra_extrema", "y": -c, "q": 0.0, "t": t_neutro, "modo_torsion": "circular_superficie"},
        ]

    elif tipo == "perfil_i":
        h = _validar_numero_finito(seccion.get("h"), "seccion.h")  # type: ignore[arg-type]
        b_f = _validar_numero_finito(seccion.get("b_f"), "seccion.b_f")  # type: ignore[arg-type]
        t_f = _validar_numero_finito(seccion.get("t_f"), "seccion.t_f")  # type: ignore[arg-type]
        t_w = _validar_numero_finito(seccion.get("t_w"), "seccion.t_w")  # type: ignore[arg-type]
        if min(h, b_f, t_f, t_w) <= 0.0:
            raise ValueError("Todas las dimensiones del perfil I deben ser > 0.")
        if h <= 2.0 * t_f:
            raise ValueError("En perfil I debe cumplirse h > 2 * t_f.")
        if b_f <= t_w:
            raise ValueError("En perfil I debe cumplirse b_f > t_w.")

        h_w = h - 2.0 * t_f
        y_w = 0.5 * h_w
        c = 0.5 * h
        y_bar = c
        y_sup = c
        y_inf = -c
        area = 2.0 * b_f * t_f + h_w * t_w
        inercia = (b_f * (h**3) - (b_f - t_w) * (h_w**3)) / 12.0
        j_polar = None
        q_union = b_f * t_f * (0.5 * (h - t_f))
        q_neutro = q_union + t_w * (h_w**2) / 8.0
        dimensiones = {
            "h": float(h),
            "b_f": float(b_f),
            "t_f": float(t_f),
            "t_w": float(t_w),
            "h_w": float(h_w),
        }
        candidatos_y = [
            {"etiqueta": "Fibra superior (+h/2)", "categoria": "fibra_extrema", "y": c, "q": 0.0, "t": b_f, "modo_torsion": "ninguno"},
            {"etiqueta": "Unión alma-patín sup. (+y_w)", "categoria": "union_alma_patin", "y": y_w, "q": q_union, "t": t_w, "modo_torsion": "ninguno"},
            {"etiqueta": "Eje neutro (y = 0)", "categoria": "eje_neutro", "y": 0.0, "q": q_neutro, "t": t_w, "modo_torsion": "ninguno"},
            {"etiqueta": "Unión alma-patín inf. (-y_w)", "categoria": "union_alma_patin", "y": -y_w, "q": q_union, "t": t_w, "modo_torsion": "ninguno"},
            {"etiqueta": "Fibra inferior (-h/2)", "categoria": "fibra_extrema", "y": -c, "q": 0.0, "t": b_f, "modo_torsion": "ninguno"},
        ]

    else:  # perfil_t (patín superior y alma inferior)
        h = _validar_numero_finito(seccion.get("h"), "seccion.h")  # type: ignore[arg-type]
        b_f = _validar_numero_finito(seccion.get("b_f"), "seccion.b_f")  # type: ignore[arg-type]
        t_f = _validar_numero_finito(seccion.get("t_f"), "seccion.t_f")  # type: ignore[arg-type]
        t_w = _validar_numero_finito(seccion.get("t_w"), "seccion.t_w")  # type: ignore[arg-type]
        if min(h, b_f, t_f, t_w) <= 0.0:
            raise ValueError("Todas las dimensiones del perfil T deben ser > 0.")
        if h <= t_f:
            raise ValueError("En perfil T debe cumplirse h > t_f.")
        if b_f <= t_w:
            raise ValueError("En perfil T debe cumplirse b_f > t_w.")

        h_w = h - t_f
        a_w = t_w * h_w
        y_w_base = 0.5 * h_w
        a_f = b_f * t_f
        y_f_base = h - 0.5 * t_f

        area = a_w + a_f
        y_bar = (a_w * y_w_base + a_f * y_f_base) / area
        y_sup = h - y_bar
        y_inf = -y_bar
        c = max(y_sup, abs(y_inf))

        inercia = (
            t_w * (h_w**3) / 12.0
            + a_w * ((y_bar - y_w_base) ** 2)
            + b_f * (t_f**3) / 12.0
            + a_f * ((y_f_base - y_bar) ** 2)
        )
        j_polar = None
        y_union = h_w - y_bar
        q_union = a_f * (y_f_base - y_bar)
        if y_bar <= h_w:
            q_neutro = 0.5 * t_w * (y_bar**2)
            t_neutro = t_w
        else:
            q_neutro = 0.5 * b_f * ((h - y_bar) ** 2)
            t_neutro = b_f

        dimensiones = {
            "h": float(h),
            "b_f": float(b_f),
            "t_f": float(t_f),
            "t_w": float(t_w),
            "h_w": float(h_w),
            "y_union": float(y_union),
            "q_union": float(q_union),
            "q_neutro": float(q_neutro),
        }
        candidatos_y = [
            {"etiqueta": "Fibra superior (+y_sup)", "categoria": "fibra_superior", "y": float(y_sup), "q": 0.0, "t": float(b_f), "modo_torsion": "ninguno"},
            {"etiqueta": "Unión alma-patín (y_union)", "categoria": "union_alma_patin", "y": float(y_union), "q": float(q_union), "t": float(t_w), "modo_torsion": "ninguno"},
            {"etiqueta": "Eje neutro (y = 0)", "categoria": "eje_neutro", "y": 0.0, "q": float(q_neutro), "t": float(t_neutro), "modo_torsion": "ninguno"},
            {"etiqueta": "Fibra inferior (y_inf)", "categoria": "fibra_inferior", "y": float(y_inf), "q": 0.0, "t": float(t_w), "modo_torsion": "ninguno"},
        ]

    if tipo in ("rectangular", "circular_maciza", "circular_hueca"):
        y_bar = c
        y_sup = c
        y_inf = -c

    return {
        "tipo": tipo,
        "dimensiones": dimensiones,
        "area": float(area),
        "inercia": float(inercia),
        "j_polar": j_polar,
        "c": float(c),
        "y_bar": float(y_bar),
        "y_sup": float(y_sup),
        "y_inf": float(y_inf),
        "candidatos_y": candidatos_y,
        "advertencias": advertencias,
    }


def _normalizar_apoyos_y_cargas(
    longitud: float,
    apoyos: list[dict[str, Any]],
    cargas: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Valida posiciones [0, L] y normaliza apoyos y cargas."""
    if not apoyos:
        raise ValueError("Debes definir al menos un apoyo estáticamente determinado.")

    apoyos_norm: list[dict[str, Any]] = []
    for ap in apoyos:
        tipo = str(ap.get("tipo", "")).strip().lower()
        if tipo not in TIPOS_APOYO_VALIDOS:
            raise ValueError(f"Tipo de apoyo inválido '{tipo}'. Permitidos: {sorted(TIPOS_APOYO_VALIDOS)}.")
        x = _validar_numero_finito(ap.get("x"), "apoyo.x")  # type: ignore[arg-type]
        if x < -_TOL or x > longitud + _TOL:
            raise ValueError(f"La posición del apoyo ({x:g}) debe estar dentro de [0, {longitud:g}].")
        x = min(max(x, 0.0), longitud)
        apoyos_norm.append({"tipo": tipo, "x": float(x)})

    apoyos_norm.sort(key=lambda item: item["x"])

    cargas_norm: list[dict[str, Any]] = []
    for cg in cargas:
        tipo = str(cg.get("tipo", "")).strip().lower()
        if tipo not in TIPOS_CARGA_VALIDOS:
            raise ValueError(f"Tipo de carga inválido '{tipo}'. Permitidos: {sorted(TIPOS_CARGA_VALIDOS)}.")

        if tipo == "distribuida":
            x_ini = _validar_numero_finito(cg.get("x_inicio"), "carga.x_inicio")  # type: ignore[arg-type]
            x_fin = _validar_numero_finito(cg.get("x_fin"), "carga.x_fin")  # type: ignore[arg-type]
            w_ini = _validar_numero_finito(cg.get("valor"), "carga.valor")  # type: ignore[arg-type]
            w_fin_raw = cg.get("valor_fin")
            w_fin = w_ini if w_fin_raw is None else _validar_numero_finito(w_fin_raw, "carga.valor_fin")
            if x_ini < -_TOL or x_fin > longitud + _TOL or x_fin <= x_ini + _TOL:
                raise ValueError(
                    f"Carga distribuida inválida: debe cumplirse 0 <= x_inicio ({x_ini:g}) < x_fin ({x_fin:g}) <= L ({longitud:g})."
                )
            x_ini = min(max(x_ini, 0.0), longitud)
            x_fin = min(max(x_fin, 0.0), longitud)
            cargas_norm.append(
                {
                    "tipo": tipo,
                    "x_inicio": float(x_ini),
                    "x_fin": float(x_fin),
                    "valor": float(w_ini),
                    "valor_fin": float(w_fin),
                }
            )
        else:
            x_raw = cg.get("x", cg.get("x_inicio"))
            x_pos = _validar_numero_finito(x_raw, f"carga.{tipo}.x")  # type: ignore[arg-type]
            val = _validar_numero_finito(cg.get("valor"), f"carga.{tipo}.valor")  # type: ignore[arg-type]
            if x_pos < -_TOL or x_pos > longitud + _TOL:
                raise ValueError(
                    f"La carga '{tipo}' en x={x_pos:g} está fuera del tramo [0, {longitud:g}]."
                )
            x_pos = min(max(x_pos, 0.0), longitud)
            cargas_norm.append(
                {
                    "tipo": tipo,
                    "x": float(x_pos),
                    "valor": float(val),
                }
            )

    return apoyos_norm, cargas_norm


def _calcular_reacciones(
    longitud: float,
    apoyos: list[dict[str, Any]],
    cargas: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resuelve reacciones estáticamente determinadas para voladizo o 2 apoyos verticales."""
    empotrados = [a for a in apoyos if a["tipo"] == "empotrado"]

    suma_fy = 0.0
    suma_m_origen = 0.0  # momento CCW respecto a x = 0: Fuerza_y * x + M_concentrado
    suma_fx = 0.0
    suma_tx = 0.0

    for cg in cargas:
        tipo = cg["tipo"]
        if tipo == "puntual":
            fy = cg["valor"]
            suma_fy += fy
            suma_m_origen += fy * cg["x"]
        elif tipo == "distribuida":
            a = cg["x_inicio"]
            b = cg["x_fin"]
            w1 = cg["valor"]
            w2 = cg["valor_fin"]
            largo = b - a
            # Descomposición en rectángulo (w1) + triángulo (w2 - w1)
            f_rect = w1 * largo
            x_rect = 0.5 * (a + b)
            f_tri = 0.5 * (w2 - w1) * largo
            x_tri = a + (2.0 / 3.0) * largo
            suma_fy += f_rect + f_tri
            suma_m_origen += f_rect * x_rect + f_tri * x_tri
        elif tipo == "momento":
            suma_m_origen += cg["valor"]
        elif tipo == "axial":
            suma_fx += cg["valor"]
        elif tipo == "torque":
            suma_tx += cg["valor"]

    if empotrados:
        if len(apoyos) != 1:
            raise ValueError(
                "Configuración hiperestática o inválida: un apoyo empotrado no debe combinarse con otros apoyos."
            )
        x_emp = empotrados[0]["x"]
        if not (abs(x_emp) <= _TOL or abs(x_emp - longitud) <= _TOL):
            raise ValueError(
                "El apoyo empotrado debe ubicarse en un extremo de la viga (x = 0 o x = L)."
            )
        ry = -suma_fy
        # Equilibrio de momentos respecto a x_emp: M_reac + ry * 0 + sum(fy*(x - x_emp)) + sum(M_ext) = 0
        m_reac = -(suma_m_origen - suma_fy * x_emp)
        rx = -suma_fx
        t_reac = -suma_tx
        return {
            "esquema": "voladizo",
            "reacciones_apoyos": [
                {
                    "tipo": "empotrado",
                    "x": float(x_emp),
                    "ry": float(ry),
                    "rx": float(rx),
                    "m": float(m_reac),
                    "t": float(t_reac),
                }
            ],
            "x_restriccion_axial": float(x_emp),
            "rx": float(rx),
            "t_reac": float(t_reac),
        }

    if len(apoyos) != 2:
        raise ValueError(
            "Solo se soportan configuraciones estáticamente determinadas: 1 apoyo empotrado o 2 apoyos verticales (pasador/rodillo)."
        )

    x1 = apoyos[0]["x"]
    x2 = apoyos[1]["x"]
    if abs(x2 - x1) <= _TOL:
        raise ValueError("Los dos apoyos verticales no pueden estar en la misma posición x.")

    # Equilibrio de momentos respecto a x1: R2 * (x2 - x1) + sum(M_ext) + sum(fy*(x - x1)) = 0
    r2 = -(suma_m_origen - suma_fy * x1) / (x2 - x1)
    r1 = -(suma_fy + r2)

    pasadores = [a for a in apoyos if a["tipo"] == "pasador"]
    x_axial = pasadores[0]["x"] if pasadores else x1
    rx = -suma_fx
    t_reac = -suma_tx

    reacciones_apoyos: list[dict[str, Any]] = []
    for idx, ap in enumerate(apoyos):
        ry_ap = r1 if idx == 0 else r2
        es_rest_axial = abs(ap["x"] - x_axial) <= _TOL and (idx == 0 or not pasadores or ap["tipo"] == "pasador")
        reacciones_apoyos.append(
            {
                "tipo": ap["tipo"],
                "x": float(ap["x"]),
                "ry": float(ry_ap),
                "rx": float(rx) if es_rest_axial else 0.0,
                "m": 0.0,
                "t": float(t_reac) if es_rest_axial else 0.0,
            }
        )

    return {
        "esquema": "dos_apoyos",
        "reacciones_apoyos": reacciones_apoyos,
        "x_restriccion_axial": float(x_axial),
        "rx": float(rx),
        "t_reac": float(t_reac),
    }


def _evaluar_singularidad(
    x: np.ndarray,
    reacciones: dict[str, Any],
    cargas: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa V(x), M(x), N(x) y T(x) mediante funciones de singularidad de Macaulay."""
    v = np.zeros_like(x, dtype=float)
    m = np.zeros_like(x, dtype=float)
    n_ax = np.zeros_like(x, dtype=float)
    t_tor = np.zeros_like(x, dtype=float)

    # Contribución de reacciones en apoyos
    for ap in reacciones["reacciones_apoyos"]:
        xa = ap["x"]
        ry = ap["ry"]
        m_ap = ap["m"]
        rx = ap["rx"]
        t_ap = ap["t"]
        if abs(ry) > _TOL:
            v += ry * _macaulay(x, xa, 0)
            m += ry * _macaulay(x, xa, 1)
        if abs(m_ap) > _TOL:
            m -= m_ap * _macaulay(x, xa, 0)
        if abs(rx) > _TOL:
            n_ax -= rx * _macaulay(x, xa, 0)
        if abs(t_ap) > _TOL:
            t_tor -= t_ap * _macaulay(x, xa, 0)

    # Contribución de cargas externas
    for cg in cargas:
        tipo = cg["tipo"]
        if tipo == "puntual":
            a = cg["x"]
            val = cg["valor"]
            v += val * _macaulay(x, a, 0)
            m += val * _macaulay(x, a, 1)
        elif tipo == "momento":
            a = cg["x"]
            val = cg["valor"]
            m -= val * _macaulay(x, a, 0)
        elif tipo == "distribuida":
            a = cg["x_inicio"]
            b = cg["x_fin"]
            w1 = cg["valor"]
            w2 = cg["valor_fin"]
            pend = (w2 - w1) / (b - a)
            # Inicia en a: w1<x-a>^0 + pend<x-a>^1; cierra en b: -w2<x-b>^0 - pend<x-b>^1
            v += w1 * _macaulay(x, a, 1) - w2 * _macaulay(x, b, 1)
            m += 0.5 * w1 * _macaulay(x, a, 2) - 0.5 * w2 * _macaulay(x, b, 2)
            if abs(pend) > _TOL:
                v += 0.5 * pend * _macaulay(x, a, 2) - 0.5 * pend * _macaulay(x, b, 2)
                m += (pend / 6.0) * _macaulay(x, a, 3) - (pend / 6.0) * _macaulay(x, b, 3)
        elif tipo == "axial":
            n_ax -= cg["valor"] * _macaulay(x, cg["x"], 0)
        elif tipo == "torque":
            t_tor -= cg["valor"] * _macaulay(x, cg["x"], 0)

    return v, m, n_ax, t_tor


def _fmt_termino_macaulay(coef: float, a: float, orden: int, es_primero: bool) -> str:
    """Formatea un término algebraico de Macaulay para LaTeX."""
    signo = "" if es_primero else (" + " if coef >= 0 else " - ")
    if es_primero and coef < 0:
        signo = "-"
    mag = abs(coef)
    base = r"\langle x \rangle" if abs(a) <= _TOL else rf"\langle x - {a:g} \rangle"
    return f"{signo}{mag:g}{base}^{{{orden}}}"


def _construir_latex_singularidad(
    reacciones: dict[str, Any],
    cargas: list[dict[str, Any]],
) -> dict[str, str]:
    """Construye ecuaciones simbólicas en LaTeX para V(x), M(x), N(x) y T(x)."""
    terminos_v: list[tuple[float, float, int]] = []
    terminos_m: list[tuple[float, float, int]] = []
    terminos_n: list[tuple[float, float, int]] = []
    terminos_t: list[tuple[float, float, int]] = []

    for ap in reacciones["reacciones_apoyos"]:
        xa = ap["x"]
        if abs(ap["ry"]) > _TOL:
            terminos_v.append((ap["ry"], xa, 0))
            terminos_m.append((ap["ry"], xa, 1))
        if abs(ap["m"]) > _TOL:
            terminos_m.append((-ap["m"], xa, 0))
        if abs(ap["rx"]) > _TOL:
            terminos_n.append((-ap["rx"], xa, 0))
        if abs(ap["t"]) > _TOL:
            terminos_t.append((-ap["t"], xa, 0))

    for cg in cargas:
        tipo = cg["tipo"]
        if tipo == "puntual" and abs(cg["valor"]) > _TOL:
            terminos_v.append((cg["valor"], cg["x"], 0))
            terminos_m.append((cg["valor"], cg["x"], 1))
        elif tipo == "momento" and abs(cg["valor"]) > _TOL:
            terminos_m.append((-cg["valor"], cg["x"], 0))
        elif tipo == "distribuida":
            a, b = cg["x_inicio"], cg["x_fin"]
            w1, w2 = cg["valor"], cg["valor_fin"]
            pend = (w2 - w1) / (b - a)
            if abs(w1) > _TOL:
                terminos_v.append((w1, a, 1))
                terminos_m.append((0.5 * w1, a, 2))
            if abs(pend) > _TOL:
                terminos_v.append((0.5 * pend, a, 2))
                terminos_m.append((pend / 6.0, a, 3))
            if abs(w2) > _TOL:
                terminos_v.append((-w2, b, 1))
                terminos_m.append((-0.5 * w2, b, 2))
            if abs(pend) > _TOL:
                terminos_v.append((-0.5 * pend, b, 2))
                terminos_m.append((-pend / 6.0, b, 3))
        elif tipo == "axial" and abs(cg["valor"]) > _TOL:
            terminos_n.append((-cg["valor"], cg["x"], 0))
        elif tipo == "torque" and abs(cg["valor"]) > _TOL:
            terminos_t.append((-cg["valor"], cg["x"], 0))

    def _unir(simbolo: str, lista: list[tuple[float, float, int]]) -> str:
        if not lista:
            return rf"{simbolo}(x) = 0"
        cuerpo = "".join(
            _fmt_termino_macaulay(c, a, ord_n, idx == 0)
            for idx, (c, a, ord_n) in enumerate(lista)
        )
        return rf"{simbolo}(x) = {cuerpo}"

    return {
        "V": _unir("V", terminos_v),
        "M": _unir("M", terminos_m),
        "N": _unir("N", terminos_n),
        "T": _unir("T", terminos_t),
    }


def _generar_x_candidatos(
    longitud: float,
    apoyos: list[dict[str, Any]],
    cargas: list[dict[str, Any]],
    reacciones: dict[str, Any],
    num_puntos: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera malla de trazado (con discontinuidades) y posiciones candidatas críticas."""
    eventos = {0.0, longitud}
    for ap in apoyos:
        eventos.add(ap["x"])
    for cg in cargas:
        if cg["tipo"] == "distribuida":
            eventos.add(cg["x_inicio"])
            eventos.add(cg["x_fin"])
        else:
            eventos.add(cg["x"])

    # Malla de trazado incluyendo puntos justo antes y después de cada evento
    pts_trazado = set(np.linspace(0.0, longitud, int(num_puntos)).tolist())
    pts_criticos = set(np.linspace(0.0, longitud, max(101, int(num_puntos))).tolist())
    for ev in eventos:
        pts_trazado.add(ev)
        if ev > _EPS_DISCONT:
            pts_trazado.add(ev - _EPS_DISCONT)
            pts_criticos.add(ev - _EPS_DISCONT)
        if ev < longitud - _EPS_DISCONT:
            pts_trazado.add(ev + _EPS_DISCONT)
            pts_criticos.add(ev + _EPS_DISCONT)

    # Detectar y refinar ceros de V(x) (máximos/mínimos locales de M(x))
    x_ordenado = np.array(sorted(pts_criticos), dtype=float)
    v_eval, _, _, _ = _evaluar_singularidad(x_ordenado, reacciones, cargas)
    for i in range(len(x_ordenado) - 1):
        v_izq, v_der = float(v_eval[i]), float(v_eval[i + 1])
        if v_izq * v_der < 0.0 and (x_ordenado[i + 1] - x_ordenado[i]) > 1e-5:
            lo, hi = float(x_ordenado[i]), float(x_ordenado[i + 1])
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                v_mid = float(_evaluar_singularidad(np.array([mid]), reacciones, cargas)[0][0])
                if v_izq * v_mid <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    v_izq = v_mid
            x_raiz = 0.5 * (lo + hi)
            pts_criticos.add(x_raiz)
            pts_trazado.add(x_raiz)

    x_grid = np.array(sorted(pts_trazado), dtype=float)
    x_cands = np.array(sorted(pts_criticos), dtype=float)
    return x_grid, x_cands


def _evaluar_esfuerzos_en_punto(
    x_val: float,
    v_val: float,
    m_val: float,
    n_val: float,
    t_val: float,
    props_sec: dict[str, Any],
    cand_y: dict[str, Any],
    factores: dict[str, float],
) -> dict[str, Any]:
    """Evalúa (sigma_x, sigma_y=0, tau_xy, sigma_vm, sigma_tresca) en (x_val, y)."""
    y = float(cand_y["y"])
    q = float(cand_y["q"])
    t_ancho = float(cand_y["t"])
    area = float(props_sec["area"])
    inercia = float(props_sec["inercia"])

    sigma_axial = (n_val * factores["f_axial"]) / area
    sigma_flex = -(m_val * factores["f_momento"] * y) / inercia
    sigma_x = sigma_axial + sigma_flex

    tau_cort = (v_val * factores["f_cortante"] * q) / (inercia * t_ancho)
    tau_tors = 0.0
    modo_tors = cand_y["modo_torsion"]

    if abs(t_val) > _TOL:
        if modo_tors == "circular_superficie":
            ro = props_sec["c"]
            j_pol = float(props_sec["j_polar"])
            tau_tors = (t_val * factores["f_torque"] * ro) / j_pol
        elif modo_tors == "rect_largo":
            b_dim = props_sec["dimensiones"]["b"]
            h_dim = props_sec["dimensiones"]["h"]
            a_largo = max(b_dim, h_dim)
            b_corto = min(b_dim, h_dim)
            tau_tors = (t_val * factores["f_torque"] * (3.0 + 1.8 * (b_corto / a_largo))) / (
                a_largo * (b_corto**2)
            )

    if modo_tors == "circular_superficie":
        # En el punto crítico del borde lateral los cortantes por V y T pueden alinearse aditivamente
        mag_total = abs(tau_cort) + abs(tau_tors)
        signo_dom = 1.0 if (tau_tors if abs(tau_tors) >= abs(tau_cort) else tau_cort) >= 0.0 else -1.0
        tau_xy = signo_dom * mag_total
    else:
        tau_xy = tau_cort + tau_tors

    sigma_vm = float(np.sqrt(sigma_x**2 + 3.0 * (tau_xy**2)))
    sigma_tresca = float(np.sqrt(sigma_x**2 + 4.0 * (tau_xy**2)))

    return {
        "x": float(x_val),
        "y": float(y),
        "etiqueta_y": cand_y["etiqueta"],
        "categoria_y": cand_y["categoria"],
        "v": float(v_val),
        "m": float(m_val),
        "n": float(n_val),
        "t": float(t_val),
        "sigma_axial": float(sigma_axial),
        "sigma_flexion": float(sigma_flex),
        "sigma_x": float(sigma_x),
        "sigma_y": 0.0,
        "tau_cortante": float(tau_cort),
        "tau_torsion": float(tau_tors),
        "tau_xy": float(tau_xy),
        "sigma_vm": sigma_vm,
        "sigma_tresca": sigma_tresca,
    }


def convertir_poleas_a_cargas(
    poleas: list[dict[str, Any]],
    longitud: float,
    unidades: str = "MPa",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convierte poleas de correa y engranes en cargas puntuales + torques equivalentes."""
    if unidades not in UNIDADES_VALIDAS:
        raise ValueError(f"Unidades inválidas '{unidades}'. Permitidos: {UNIDADES_VALIDAS}.")
    largo = _validar_numero_finito(longitud, "longitud")
    if largo <= 0.0:
        raise ValueError("La longitud de la viga debe ser > 0.")

    factor_r = 1e-3 if unidades == "MPa" else (1.0 / 12.0)
    cargas_eq: list[dict[str, Any]] = []
    resumen_poleas: list[dict[str, Any]] = []

    for idx, pol in enumerate(poleas, start=1):
        if not isinstance(pol, dict):
            raise ValueError(f"La polea #{idx} debe ser un diccionario.")
        etiqueta = str(pol.get("etiqueta") or f"Polea {idx}").strip() or f"Polea {idx}"
        modo = str(pol.get("modo") or "correa").strip().lower()
        if modo not in ("correa", "engrane"):
            raise ValueError(f"Modo inválido '{modo}' en '{etiqueta}'. Permitidos: ('correa', 'engrane').")

        x_pos = _validar_numero_finito(pol.get("x"), f"{etiqueta}.x")  # type: ignore[arg-type]
        if x_pos < -_TOL or x_pos > largo + _TOL:
            raise ValueError(f"'{etiqueta}' en x={x_pos:g} está fuera del rango [0, {largo:g}].")
        x_pos = float(min(max(x_pos, 0.0), largo))

        diametro = _validar_numero_finito(pol.get("diametro"), f"{etiqueta}.diametro")  # type: ignore[arg-type]
        if diametro <= 0.0:
            raise ValueError(f"El diámetro de '{etiqueta}' debe ser estrictamente positivo (> 0).")

        direccion = str(pol.get("direccion_fuerza") or "-y").strip().lower()
        if direccion not in ("-y", "+y"):
            raise ValueError(f"Dirección inválida '{direccion}' en '{etiqueta}'. Use '-y' o '+y'.")
        signo_f = -1.0 if direccion == "-y" else 1.0

        sentido_raw = pol.get("sentido_torque", 1)
        sentido_torque = 1.0 if float(sentido_raw) >= 0.0 else -1.0
        r_len = 0.5 * diametro * factor_r

        f_r: float | None = None
        if modo == "correa":
            t1 = _validar_numero_finito(pol.get("t1"), f"{etiqueta}.t1")  # type: ignore[arg-type]
            t2 = _validar_numero_finito(pol.get("t2"), f"{etiqueta}.t2")  # type: ignore[arg-type]
            if t1 < 0.0 or t2 < 0.0:
                raise ValueError(f"Las tensiones de correa T1 y T2 en '{etiqueta}' deben ser >= 0.")
            f_mag = t1 + t2
            f_y = signo_f * f_mag
            torque = sentido_torque * (t1 - t2) * r_len
        else:
            ft = _validar_numero_finito(pol.get("fuerza_tangencial"), f"{etiqueta}.fuerza_tangencial")  # type: ignore[arg-type]
            phi_deg = _validar_numero_finito(pol.get("angulo_presion_deg", 20.0), f"{etiqueta}.angulo_presion_deg")  # type: ignore[arg-type]
            if ft < 0.0:
                raise ValueError(f"La fuerza tangencial Ft en '{etiqueta}' debe ser >= 0.")
            if phi_deg < 0.0 or phi_deg > 45.0:
                raise ValueError(f"El ángulo de presión φ en '{etiqueta}' debe estar en [0°, 45°].")
            f_r = float(ft * np.tan(np.radians(phi_deg)))
            f_mag = float(np.hypot(ft, f_r))
            f_y = signo_f * f_mag
            torque = sentido_torque * ft * r_len

        if abs(f_y) > 1e-12:
            cargas_eq.append({"tipo": "puntual", "x": x_pos, "valor": float(f_y)})
        if abs(torque) > 1e-12:
            cargas_eq.append({"tipo": "torque", "x": x_pos, "valor": float(torque)})

        resumen_item: dict[str, Any] = {
            "etiqueta": etiqueta,
            "modo": modo,
            "x": x_pos,
            "diametro": float(diametro),
            "direccion_fuerza": direccion,
            "sentido_torque": int(sentido_torque),
            "f_y": float(f_y),
            "torque": float(torque),
        }
        if f_r is not None:
            resumen_item["f_r"] = f_r
        resumen_poleas.append(resumen_item)

    return cargas_eq, resumen_poleas


def calcular_viga_singularidad(
    longitud: float,
    apoyos: list[dict[str, Any]],
    cargas: list[dict[str, Any]],
    seccion: dict[str, Any],
    sy: float | None = None,
    unidades: str = "MPa",
    num_puntos: int = 241,
    *,
    poleas: list[dict[str, Any]] | None = None,
    syc: float | None = None,
    sut: float | None = None,
    suc: float | None = None,
    tipo_material: str = "ductil",
    kt: float = 1.0,
    kts: float = 1.0,
) -> dict[str, Any]:
    """Resuelve viga/eje con Macaulay, busca el punto crítico y converge a Mohr 2D."""
    if unidades not in UNIDADES_VALIDAS:
        raise ValueError(f"Unidades inválidas '{unidades}'. Permitidos: {UNIDADES_VALIDAS}.")
    largo = _validar_numero_finito(longitud, "longitud")
    if largo <= 0.0:
        raise ValueError("La longitud de la viga debe ser estrictamente positiva (> 0).")
    if int(num_puntos) < 21:
        raise ValueError("'num_puntos' debe ser al menos 21.")

    limite_fluencia: float | None = None
    if sy is not None:
        limite_fluencia = _validar_numero_finito(sy, "sy")
        if limite_fluencia <= 0.0:
            raise ValueError("El límite de fluencia 'sy' debe ser estrictamente positivo (> 0).")

    cargas_eq_poleas: list[dict[str, Any]] = []
    resumen_poleas: list[dict[str, Any]] = []
    if poleas:
        cargas_eq_poleas, resumen_poleas = convertir_poleas_a_cargas(poleas, largo, unidades=unidades)
    cargas_totales = list(cargas) + cargas_eq_poleas

    props_sec = calcular_propiedades_seccion(seccion)
    apoyos_norm, cargas_norm = _normalizar_apoyos_y_cargas(largo, apoyos, cargas_totales)
    reacciones = _calcular_reacciones(largo, apoyos_norm, cargas_norm)

    if unidades == "MPa":
        u_long_viga = "m"
        u_long_sec = "mm"
        u_fuerza = "kN"
        u_dist = "kN/m"
        u_mom = "kN·m"
        factores = {"f_axial": 1e3, "f_momento": 1e6, "f_cortante": 1e3, "f_torque": 1e6}
    else:
        u_long_viga = "ft"
        u_long_sec = "in"
        u_fuerza = "kip"
        u_dist = "kip/ft"
        u_mom = "kip·ft"
        factores = {"f_axial": 1.0, "f_momento": 12.0, "f_cortante": 1.0, "f_torque": 12.0}

    x_grid, x_cands = _generar_x_candidatos(largo, apoyos_norm, cargas_norm, reacciones, num_puntos)
    v_grid, m_grid, n_grid, t_grid = _evaluar_singularidad(x_grid, reacciones, cargas_norm)
    v_cands, m_cands, n_cands, t_cands = _evaluar_singularidad(x_cands, reacciones, cargas_norm)

    advertencias = list(props_sec["advertencias"])
    hay_torsion = any(abs(float(val)) > _TOL for val in t_cands)
    if hay_torsion and props_sec["tipo"] == "rectangular":
        advertencias.append(
            "Torsión en sección rectangular estimada con la aproximación de Saint-Venant "
            "(el cortante torsional máximo ocurre en el punto medio del lado largo)."
        )
    elif hay_torsion and props_sec["tipo"] in ("perfil_i", "perfil_t"):
        advertencias.append(
            "La torsión no uniforme en perfiles abiertos (I / T, alabeo) no está modelada en este módulo."
        )

    mejor_por_categoria: dict[str, dict[str, Any]] = {}
    punto_critico: dict[str, Any] | None = None

    for idx_x, x_val in enumerate(x_cands):
        v_v = float(v_cands[idx_x])
        m_v = float(m_cands[idx_x])
        n_v = float(n_cands[idx_x])
        t_v = float(t_cands[idx_x])

        for cand_y in props_sec["candidatos_y"]:
            ev = _evaluar_esfuerzos_en_punto(x_val, v_v, m_v, n_v, t_v, props_sec, cand_y, factores)
            cat = ev["categoria_y"]
            if cat not in mejor_por_categoria or ev["sigma_vm"] > mejor_por_categoria[cat]["sigma_vm"] + _TOL:
                mejor_por_categoria[cat] = ev
            if punto_critico is None or ev["sigma_vm"] > punto_critico["sigma_vm"] + _TOL:
                punto_critico = ev

    assert punto_critico is not None  # Garantizado por longitud > 0 y >=1 candidato_y

    mohr_2d = calcular_mohr_2d(
        sigma_x=punto_critico["sigma_x"],
        sigma_y=0.0,
        tau_xy=punto_critico["tau_xy"],
        theta_deg=0.0,
        sy=limite_fluencia,
        unidades=unidades,
        kt=kt,
        kts=kts,
        syc=syc,
        sut=sut,
        suc=suc,
        tipo_material=tipo_material,
    )

    idx_vmax = int(np.argmax(np.abs(v_grid)))
    idx_mmax = int(np.argmax(np.abs(m_grid)))
    idx_nmax = int(np.argmax(np.abs(n_grid)))
    idx_tmax = int(np.argmax(np.abs(t_grid)))

    return {
        "entradas": {
            "longitud": float(largo),
            "apoyos": apoyos_norm,
            "cargas": cargas_norm,
            "poleas": resumen_poleas,
            "seccion": seccion,
            "sy": limite_fluencia,
            "syc": syc,
            "sut": sut,
            "suc": suc,
            "tipo_material": tipo_material,
            "kt": float(mohr_2d["entradas"]["kt"]),
            "kts": float(mohr_2d["entradas"]["kts"]),
            "unidades": unidades,
            "unidad_longitud_viga": u_long_viga,
            "unidad_longitud_seccion": u_long_sec,
            "unidad_fuerza": u_fuerza,
            "unidad_distribuida": u_dist,
            "unidad_momento": u_mom,
        },
        "seccion_calculada": {
            "tipo": props_sec["tipo"],
            "dimensiones": props_sec["dimensiones"],
            "area": props_sec["area"],
            "inercia": props_sec["inercia"],
            "j_polar": props_sec["j_polar"],
            "c": props_sec["c"],
            "y_bar": props_sec["y_bar"],
            "y_sup": props_sec["y_sup"],
            "y_inf": props_sec["y_inf"],
        },
        "reacciones": reacciones,
        "ecuaciones_latex": _construir_latex_singularidad(reacciones, cargas_norm),
        "extremos_diagramas": {
            "v_max_abs": float(abs(v_grid[idx_vmax])),
            "v_max_valor": float(v_grid[idx_vmax]),
            "x_v_max": float(x_grid[idx_vmax]),
            "m_max_abs": float(abs(m_grid[idx_mmax])),
            "m_max_valor": float(m_grid[idx_mmax]),
            "x_m_max": float(x_grid[idx_mmax]),
            "n_max_abs": float(abs(n_grid[idx_nmax])),
            "t_max_abs": float(abs(t_grid[idx_tmax])),
        },
        "diagramas": {
            "x": [float(val) for val in x_grid],
            "v": [float(val) for val in v_grid],
            "m": [float(val) for val in m_grid],
            "n": [float(val) for val in n_grid],
            "t": [float(val) for val in t_grid],
        },
        "punto_critico": punto_critico,
        "candidatos_resumen": list(mejor_por_categoria.values()),
        "poleas": resumen_poleas,
        "advertencias": advertencias,
        "mohr_2d": mohr_2d,
    }
