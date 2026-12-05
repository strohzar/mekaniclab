"""Módulo determinista de esfuerzos combinados en 3D para postes acodados, ménsulas y ejes.

Unidades consistentes soportadas:
- `unidades == "MPa"`: coordenadas globales y brazos r en `m`, fuerzas en `kN`,
  momentos/torques en `kN·m`, dimensiones de sección y coordenadas locales (c1, c2) en `mm`,
  esfuerzos resultantes en `MPa`.
- `unidades == "ksi"`: coordenadas globales, brazos r, dimensiones de sección y (c1, c2) en `in`,
  fuerzas en `kip`, momentos/torques en `kip·in`, esfuerzos resultantes en `ksi`.

Todo cálculo se ejecuta 100% en NumPy y converge hacia `core.mohr.calcular_mohr_2d`.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from core.mohr import UNIDADES_VALIDAS, _validar_numero_finito, calcular_mohr_2d

EJES_CORTE_VALIDOS: tuple[str, ...] = ("+x", "+y", "+z", "-x", "-y", "-z")
SECCIONES_3D_VALIDAS: tuple[str, ...] = (
    "circular_maciza",
    "circular_hueca",
    "rectangular",
    "perfil_i",
    "perfil_t",
)
_TOL: float = 1e-9

_BASES_LOCALES: dict[str, dict[str, Any]] = {
    "+y": {
        "e_n": (0.0, 1.0, 0.0),
        "e_1": (0.0, 0.0, 1.0),
        "e_2": (1.0, 0.0, 0.0),
        "label_n": "+y",
        "label_1": "+z",
        "label_2": "+x",
    },
    "+x": {
        "e_n": (1.0, 0.0, 0.0),
        "e_1": (0.0, 1.0, 0.0),
        "e_2": (0.0, 0.0, 1.0),
        "label_n": "+x",
        "label_1": "+y",
        "label_2": "+z",
    },
    "+z": {
        "e_n": (0.0, 0.0, 1.0),
        "e_1": (1.0, 0.0, 0.0),
        "e_2": (0.0, 1.0, 0.0),
        "label_n": "+z",
        "label_1": "+x",
        "label_2": "+y",
    },
    "-y": {
        "e_n": (0.0, -1.0, 0.0),
        "e_1": (1.0, 0.0, 0.0),
        "e_2": (0.0, 0.0, 1.0),
        "label_n": "-y",
        "label_1": "+x",
        "label_2": "+z",
    },
    "-x": {
        "e_n": (-1.0, 0.0, 0.0),
        "e_1": (0.0, 0.0, 1.0),
        "e_2": (0.0, 1.0, 0.0),
        "label_n": "-x",
        "label_1": "+z",
        "label_2": "+y",
    },
    "-z": {
        "e_n": (0.0, 0.0, -1.0),
        "e_1": (0.0, 1.0, 0.0),
        "e_2": (1.0, 0.0, 0.0),
        "label_n": "-z",
        "label_1": "+y",
        "label_2": "+x",
    },
}


def _validar_vec3(vec: Any, nombre: str) -> np.ndarray:
    """Valida que un argumento sea un vector 3D finito de números reales."""
    if not isinstance(vec, (list, tuple, np.ndarray)) or len(vec) != 3:
        raise ValueError(f"'{nombre}' debe ser una secuencia de exactamente 3 números [x, y, z].")
    return np.array(
        [_validar_numero_finito(vec[i], f"{nombre}[{i}]") for i in range(3)],
        dtype=float,
    )


def obtener_base_local(eje_corte: str) -> dict[str, Any]:
    """Devuelve una base ortonormal dextrógira (e_1 × e_2 = e_n) para el eje de corte."""
    clave = str(eje_corte).strip().lower()
    if clave not in _BASES_LOCALES:
        raise ValueError(f"Eje de corte inválido '{eje_corte}'. Permitidos: {EJES_CORTE_VALIDOS}.")
    datos = _BASES_LOCALES[clave]
    return {
        "eje_corte": clave,
        "e_n": np.array(datos["e_n"], dtype=float),
        "e_1": np.array(datos["e_1"], dtype=float),
        "e_2": np.array(datos["e_2"], dtype=float),
        "label_n": datos["label_n"],
        "label_1": datos["label_1"],
        "label_2": datos["label_2"],
    }


def obtener_base_desde_vector(e_n_vec: Any) -> dict[str, Any]:
    """Construye una base ortonormal dextrógira (e_1 × e_2 = e_n) desde un vector 3D arbitrario."""
    vec = _validar_vec3(e_n_vec, "e_n_vec")
    norma = float(np.linalg.norm(vec))
    if norma <= _TOL:
        raise ValueError("El vector normal del tramo no puede tener norma nula.")
    e_n = vec / norma

    for clave, datos in _BASES_LOCALES.items():
        if float(np.dot(e_n, np.asarray(datos["e_n"], dtype=float))) > 1.0 - 1e-9:
            return obtener_base_local(clave)

    ref = (
        np.array([0.0, 1.0, 0.0], dtype=float)
        if abs(float(np.dot(e_n, np.array([0.0, 1.0, 0.0])))) <= 0.99
        else np.array([0.0, 0.0, 1.0], dtype=float)
    )
    e_1 = np.cross(ref, e_n)
    e_1 = e_1 / float(np.linalg.norm(e_1))
    e_2 = np.cross(e_n, e_1)
    e_2 = e_2 / float(np.linalg.norm(e_2))
    return {
        "eje_corte": "oblicuo",
        "e_n": e_n,
        "e_1": e_1,
        "e_2": e_2,
        "label_n": "n̂",
        "label_1": "e₁",
        "label_2": "e₂",
    }


def construir_geometria_tramos_3d(
    tramos: list[Any],
    origen_base: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """Construye una polilínea 3D conectada desde nodos [[x,y,z], ...] o tramos [{'dx','dy','dz'} / {'inicio','fin'}]."""
    if not isinstance(tramos, list) or len(tramos) == 0:
        raise ValueError("'tramos' debe ser una lista no vacía de nodos 3D o diccionarios de tramo.")

    nodos: list[list[float]] = []
    segmentos: list[dict[str, Any]] = []
    longitud_total = 0.0

    es_lista_nodos = all(isinstance(item, (list, tuple, np.ndarray)) for item in tramos)
    if es_lista_nodos:
        if len(tramos) < 2:
            raise ValueError("La lista de nodos en 'tramos' debe contener al menos 2 nodos [x, y, z].")
        pts = [_validar_vec3(item, f"tramos[{idx}]") for idx, item in enumerate(tramos, start=1)]
        nodos = [[float(v) for v in p] for p in pts]
        for idx in range(len(pts) - 1):
            p_ini = pts[idx]
            p_fin = pts[idx + 1]
            delta = p_fin - p_ini
            largo = float(np.linalg.norm(delta))
            if largo <= _TOL:
                raise ValueError(f"El tramo #{idx + 1} tiene longitud nula.")
            u_eje = delta / largo
            longitud_total += largo
            segmentos.append(
                {
                    "etiqueta": f"Tramo {idx + 1}",
                    "inicio": [float(v) for v in p_ini],
                    "fin": [float(v) for v in p_fin],
                    "delta": [float(v) for v in delta],
                    "longitud": largo,
                    "eje_unitario": [float(v) for v in u_eje],
                }
            )
    else:
        cursor = _validar_vec3(origen_base, "origen_base")
        for idx, item in enumerate(tramos, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"El elemento tramos[{idx}] debe ser un diccionario o coordenada [x, y, z].")
            etiqueta = str(item.get("etiqueta") or f"Tramo {idx}")
            if "inicio" in item and "fin" in item:
                p_ini = _validar_vec3(item["inicio"], f"tramos[{idx}].inicio")
                p_fin = _validar_vec3(item["fin"], f"tramos[{idx}].fin")
                if not nodos:
                    nodos.append([float(v) for v in p_ini])
            elif any(k in item for k in ("dx", "dy", "dz")):
                dx = _validar_numero_finito(item.get("dx", 0.0), f"tramos[{idx}].dx")
                dy = _validar_numero_finito(item.get("dy", 0.0), f"tramos[{idx}].dy")
                dz = _validar_numero_finito(item.get("dz", 0.0), f"tramos[{idx}].dz")
                p_ini = cursor.copy()
                p_fin = p_ini + np.array([dx, dy, dz], dtype=float)
                if not nodos:
                    nodos.append([float(v) for v in p_ini])
            else:
                raise ValueError(
                    f"En '{etiqueta}', indica ('dx', 'dy', 'dz') o ('inicio', 'fin')."
                )

            delta = p_fin - p_ini
            largo = float(np.linalg.norm(delta))
            if largo <= _TOL:
                raise ValueError(f"El tramo '{etiqueta}' tiene longitud nula.")
            u_eje = delta / largo
            longitud_total += largo
            cursor = p_fin.copy()
            if float(np.linalg.norm(p_fin - np.asarray(nodos[-1], dtype=float))) > _TOL:
                nodos.append([float(v) for v in p_fin])
            segmentos.append(
                {
                    "etiqueta": etiqueta,
                    "inicio": [float(v) for v in p_ini],
                    "fin": [float(v) for v in p_fin],
                    "delta": [float(v) for v in delta],
                    "longitud": largo,
                    "eje_unitario": [float(v) for v in u_eje],
                }
            )

    return {
        "nodos": nodos,
        "segmentos": segmentos,
        "longitud_total": float(longitud_total),
        "extremo_final": list(nodos[-1]),
    }


def _propiedades_seccion_3d(seccion: dict[str, Any]) -> dict[str, Any]:
    """Valida la sección de corte 3D y calcula A, I_1, I_2, J y parámetros de corte."""
    if not isinstance(seccion, dict):
        raise ValueError("'seccion' debe ser un diccionario.")
    tipo = str(seccion.get("tipo", "")).strip().lower()
    if tipo not in SECCIONES_3D_VALIDAS:
        raise ValueError(f"Tipo de sección 3D inválido '{tipo}'. Permitidos: {SECCIONES_3D_VALIDAS}.")

    if tipo == "circular_maciza":
        d = _validar_numero_finito(seccion.get("d"), "seccion.d")  # type: ignore[arg-type]
        if d <= 0.0:
            raise ValueError("El diámetro 'd' debe ser estrictamente positivo (> 0).")
        r = 0.5 * d
        area = float(0.25 * np.pi * (d**2))
        inercia = float((np.pi * (d**4)) / 64.0)
        j_polar = float((np.pi * (d**4)) / 32.0)
        return {
            "tipo": tipo,
            "dimensiones": {"d": float(d), "r": float(r)},
            "area": area,
            "i_1": inercia,
            "i_2": inercia,
            "j_polar": j_polar,
            "r_ext": float(r),
            "r_int": 0.0,
            "k_cortante": 4.0 / (3.0 * area),
        }

    if tipo == "circular_hueca":
        d_o = _validar_numero_finito(seccion.get("d_o", seccion.get("d_ext")), "seccion.d_o")  # type: ignore[arg-type]
        d_i = _validar_numero_finito(seccion.get("d_i", seccion.get("d_int")), "seccion.d_i")  # type: ignore[arg-type]
        if d_i <= 0.0 or d_o <= d_i:
            raise ValueError("En sección circular hueca debe cumplirse 0 < d_i < d_o.")
        ro = 0.5 * d_o
        ri = 0.5 * d_i
        area = float(0.25 * np.pi * (d_o**2 - d_i**2))
        inercia = float((np.pi / 64.0) * (d_o**4 - d_i**4))
        j_polar = float((np.pi / 32.0) * (d_o**4 - d_i**4))
        q_neutro = (2.0 / 3.0) * (ro**3 - ri**3)
        t_neutro = d_o - d_i
        return {
            "tipo": tipo,
            "dimensiones": {"d_o": float(d_o), "d_i": float(d_i), "r_o": float(ro), "r_i": float(ri)},
            "area": area,
            "i_1": inercia,
            "i_2": inercia,
            "j_polar": j_polar,
            "r_ext": float(ro),
            "r_int": float(ri),
            "k_cortante": float(q_neutro / (inercia * t_neutro)),
        }

    if tipo == "rectangular":
        # rectangular: b1 paralelo a e_1, b2 paralelo a e_2
        b1_raw = seccion.get("b1", seccion.get("b"))
        b2_raw = seccion.get("b2", seccion.get("h"))
        b1 = _validar_numero_finito(b1_raw, "seccion.b1")  # type: ignore[arg-type]
        b2 = _validar_numero_finito(b2_raw, "seccion.b2")  # type: ignore[arg-type]
        if b1 <= 0.0 or b2 <= 0.0:
            raise ValueError("Las dimensiones 'b1' y 'b2' de la sección rectangular deben ser > 0.")

        area = float(b1 * b2)
        i_1 = float(b1 * (b2**3) / 12.0)  # Inercia respecto a e_1 (usa c_2)
        i_2 = float(b2 * (b1**3) / 12.0)  # Inercia respecto a e_2 (usa c_1)
        return {
            "tipo": tipo,
            "dimensiones": {"b1": float(b1), "b2": float(b2)},
            "area": area,
            "i_1": i_1,
            "i_2": i_2,
            "j_polar": None,
            "b1": float(b1),
            "b2": float(b2),
        }

    if tipo == "perfil_i":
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

        h_w = float(h - 2.0 * t_f)
        area = float(2.0 * b_f * t_f + h_w * t_w)
        i_1 = float((b_f * (h**3) - (b_f - t_w) * (h_w**3)) / 12.0)
        i_2 = float((2.0 * t_f * (b_f**3) + h_w * (t_w**3)) / 12.0)
        j_abierto = float((2.0 * b_f * (t_f**3) + h_w * (t_w**3)) / 3.0)
        return {
            "tipo": tipo,
            "dimensiones": {
                "h": float(h),
                "b_f": float(b_f),
                "t_f": float(t_f),
                "t_w": float(t_w),
                "h_w": h_w,
            },
            "area": area,
            "i_1": i_1,
            "i_2": i_2,
            "j_polar": j_abierto,
            "h": float(h),
            "b_f": float(b_f),
            "t_f": float(t_f),
            "t_w": float(t_w),
            "h_w": h_w,
            "y_sup": float(0.5 * h),
            "y_inf": float(-0.5 * h),
        }

    # perfil_t: patín superior (+e_2) y alma inferior (-e_2)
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

    h_w = float(h - t_f)
    a_w = float(t_w * h_w)
    y_w = float(0.5 * h_w)
    a_f = float(b_f * t_f)
    y_f = float(h - 0.5 * t_f)

    area = float(a_w + a_f)
    y_bar = float((a_w * y_w + a_f * y_f) / area)
    y_sup = float(h - y_bar)
    y_inf = float(-y_bar)
    y_union = float(h_w - y_bar)

    i_1 = float(
        t_w * (h_w**3) / 12.0
        + a_w * ((y_bar - y_w) ** 2)
        + b_f * (t_f**3) / 12.0
        + a_f * ((y_f - y_bar) ** 2)
    )
    i_2 = float((t_f * (b_f**3) + h_w * (t_w**3)) / 12.0)
    j_abierto = float((b_f * (t_f**3) + h_w * (t_w**3)) / 3.0)
    return {
        "tipo": tipo,
        "dimensiones": {
            "h": float(h),
            "b_f": float(b_f),
            "t_f": float(t_f),
            "t_w": float(t_w),
            "h_w": h_w,
            "y_bar": y_bar,
            "y_sup": y_sup,
            "y_inf": y_inf,
            "y_union": y_union,
        },
        "area": area,
        "i_1": i_1,
        "i_2": i_2,
        "j_polar": j_abierto,
        "h": float(h),
        "b_f": float(b_f),
        "t_f": float(t_f),
        "t_w": float(t_w),
        "h_w": h_w,
        "y_bar": y_bar,
        "y_sup": y_sup,
        "y_inf": y_inf,
        "y_union": y_union,
    }


def _resolver_cargas_3d(
    cargas: list[dict[str, Any]],
    origen_corte: np.ndarray,
    extremo_tramos: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Descompone fuerzas/momentos en 3D y calcula resultante F y M = sum(r × F) en el corte."""
    if not isinstance(cargas, list) or len(cargas) == 0:
        raise ValueError("Debes proporcionar al menos una carga en 'cargas'.")

    f_total = np.zeros(3, dtype=float)
    m_total = np.zeros(3, dtype=float)
    desglose: list[dict[str, Any]] = []

    for idx, cg in enumerate(cargas, start=1):
        if not isinstance(cg, dict):
            raise ValueError(f"La carga #{idx} debe ser un diccionario.")
        modo = str(cg.get("modo", "componentes")).strip().lower()
        etiqueta = str(cg.get("etiqueta") or f"Carga {idx}")

        if modo == "momento":
            m_vec = _validar_vec3(cg.get("componentes"), f"cargas[{idx}].componentes")
            m_total += m_vec
            desglose.append(
                {
                    "etiqueta": etiqueta,
                    "modo": "momento",
                    "fuerza": [0.0, 0.0, 0.0],
                    "r": [0.0, 0.0, 0.0],
                    "momento": [float(v) for v in m_vec],
                }
            )
            continue

        if modo == "direccion":
            magnitud = _validar_numero_finito(cg.get("magnitud"), f"cargas[{idx}].magnitud")  # type: ignore[arg-type]
            if cg.get("punto_aplicacion") is not None:
                punto_d = _validar_vec3(cg.get("punto_aplicacion"), f"cargas[{idx}].punto_aplicacion")
            elif cg.get("en_extremo") and extremo_tramos is not None:
                punto_d = extremo_tramos.copy()
            else:
                punto_d = _validar_vec3(cg.get("punto_aplicacion"), f"cargas[{idx}].punto_aplicacion")
            punto_e = _validar_vec3(cg.get("punto_destino"), f"cargas[{idx}].punto_destino")
            delta = punto_e - punto_d
            norma = float(np.linalg.norm(delta))
            if norma <= _TOL:
                raise ValueError(
                    f"En '{etiqueta}', el punto de aplicación D y destino E no pueden coincidir."
                )
            u_dir = delta / norma
            f_vec = magnitud * u_dir
            r_vec = (
                _validar_vec3(cg["r"], f"cargas[{idx}].r")
                if cg.get("r") is not None
                else (punto_d - origen_corte)
            )
        elif modo == "componentes":
            f_vec = _validar_vec3(cg.get("componentes"), f"cargas[{idx}].componentes")
            if cg.get("r") is not None:
                r_vec = _validar_vec3(cg["r"], f"cargas[{idx}].r")
            elif cg.get("punto_aplicacion") is not None:
                punto_d = _validar_vec3(cg["punto_aplicacion"], f"cargas[{idx}].punto_aplicacion")
                r_vec = punto_d - origen_corte
            elif cg.get("en_extremo") and extremo_tramos is not None:
                r_vec = extremo_tramos - origen_corte
            else:
                raise ValueError(
                    f"En '{etiqueta}', indica 'punto_aplicacion' o el brazo relativo 'r'."
                )
            u_dir = None
        else:
            raise ValueError(
                f"Modo de carga inválido '{modo}' en '{etiqueta}'. Permitidos: 'componentes', 'direccion', 'momento'."
            )

        m_vec = np.cross(r_vec, f_vec)
        f_total += f_vec
        m_total += m_vec
        item_desglose: dict[str, Any] = {
            "etiqueta": etiqueta,
            "modo": modo,
            "fuerza": [float(v) for v in f_vec],
            "r": [float(v) for v in r_vec],
            "momento": [float(v) for v in m_vec],
        }
        if u_dir is not None:
            item_desglose["vector_unitario"] = [float(v) for v in u_dir]
        desglose.append(item_desglose)

    return f_total, m_total, desglose


def _resolver_punto_h(
    punto_h: dict[str, Any],
    props_sec: dict[str, Any],
) -> tuple[float, float, float | None, str]:
    """Determina coordenadas locales (c1, c2) del punto H sobre la sección."""
    if not isinstance(punto_h, dict):
        raise ValueError("'punto_h' debe ser un diccionario.")
    tipo = props_sec["tipo"]

    if tipo in ("circular_maciza", "circular_hueca"):
        r_ext = float(props_sec["r_ext"])
        r_int = float(props_sec["r_int"])
        pos_circ = str(punto_h.get("posicion", "")).strip().lower()
        presets_circ_ang = {
            "borde_e1_pos": (0.0, "Borde +e1"),
            "borde_e2_pos": (90.0, "Borde +e2"),
            "borde_e1_neg": (180.0, "Borde -e1"),
            "borde_e2_neg": (-90.0, "Borde -e2"),
        }
        if pos_circ in presets_circ_ang:
            ang_deg, etiq_def = presets_circ_ang[pos_circ]
            ang_rad = float(np.radians(ang_deg))
            c1 = r_ext * float(np.cos(ang_rad))
            c2 = r_ext * float(np.sin(ang_rad))
            etiqueta = str(punto_h.get("etiqueta") or etiq_def)
            return float(c1), float(c2), float(ang_deg), etiqueta
        if pos_circ == "centroide":
            if r_int > 0.0:
                raise ValueError("El centroide (0, 0) no pertenece al material en una sección circular hueca.")
            return 0.0, 0.0, 0.0, str(punto_h.get("etiqueta") or "Centroide (0, 0)")

        if "angulo_deg" in punto_h and punto_h["angulo_deg"] is not None:
            ang_deg = _validar_numero_finito(punto_h["angulo_deg"], "punto_h.angulo_deg")
            ang_rad = float(np.radians(ang_deg))
            c1 = r_ext * float(np.cos(ang_rad))
            c2 = r_ext * float(np.sin(ang_rad))
            etiqueta = str(punto_h.get("etiqueta") or f"Borde α = {ang_deg:g}°")
            return float(c1), float(c2), float(ang_deg), etiqueta

        if "c1" in punto_h and "c2" in punto_h:
            c1 = _validar_numero_finito(punto_h["c1"], "punto_h.c1")
            c2 = _validar_numero_finito(punto_h["c2"], "punto_h.c2")
            rad_h = float(np.hypot(c1, c2))
            if rad_h > r_ext + 1e-6 or (r_int > 0.0 and rad_h < r_int - 1e-6):
                raise ValueError(
                    f"El punto H ({c1:g}, {c2:g}) queda fuera de la sección circular."
                )
            ang_deg = float(np.degrees(np.arctan2(c2, c1))) if rad_h > _TOL else 0.0
            etiqueta = str(punto_h.get("etiqueta") or f"Punto ({c1:g}, {c2:g})")
            return float(c1), float(c2), ang_deg, etiqueta

        raise ValueError("En secciones circulares debes indicar 'angulo_deg' o ('c1', 'c2') en 'punto_h'.")

    if tipo == "rectangular":
        b1 = float(props_sec["b1"])
        b2 = float(props_sec["b2"])
        pos = str(punto_h.get("posicion", "")).strip().lower()
        presets_rect = {
            "centro_borde_e1_pos": (0.5 * b1, 0.0, "Centro borde +e1"),
            "centro_borde_e1_neg": (-0.5 * b1, 0.0, "Centro borde -e1"),
            "centro_borde_e2_pos": (0.0, 0.5 * b2, "Centro borde +e2"),
            "centro_borde_e2_neg": (0.0, -0.5 * b2, "Centro borde -e2"),
            "esquina_pos_pos": (0.5 * b1, 0.5 * b2, "Esquina (+e1, +e2)"),
            "esquina_neg_pos": (-0.5 * b1, 0.5 * b2, "Esquina (-e1, +e2)"),
            "esquina_neg_neg": (-0.5 * b1, -0.5 * b2, "Esquina (-e1, -e2)"),
            "esquina_pos_neg": (0.5 * b1, -0.5 * b2, "Esquina (+e1, -e2)"),
            "centroide": (0.0, 0.0, "Centroide (0, 0)"),
        }
        if pos in presets_rect:
            c1, c2, etiq_def = presets_rect[pos]
            return float(c1), float(c2), None, str(punto_h.get("etiqueta") or etiq_def)

        if "c1" in punto_h and "c2" in punto_h:
            c1 = _validar_numero_finito(punto_h["c1"], "punto_h.c1")
            c2 = _validar_numero_finito(punto_h["c2"], "punto_h.c2")
            if abs(c1) > 0.5 * b1 + 1e-6 or abs(c2) > 0.5 * b2 + 1e-6:
                raise ValueError(
                    f"El punto H ({c1:g}, {c2:g}) supera los límites del rectángulo ±{0.5 * b1:g} × ±{0.5 * b2:g}."
                )
            return float(c1), float(c2), None, str(punto_h.get("etiqueta") or f"Punto ({c1:g}, {c2:g})")

        raise ValueError("En sección rectangular indica 'posicion' o ('c1', 'c2') en 'punto_h'.")

    if tipo == "perfil_i":
        h = float(props_sec["h"])
        b_f = float(props_sec["b_f"])
        t_w = float(props_sec["t_w"])
        h_w = float(props_sec["h_w"])
        pos = str(punto_h.get("posicion", "")).strip().lower()
        presets_i = {
            "fibra_sup_centro": (0.0, 0.5 * h, "Fibra sup. centro (+h/2)"),
            "fibra_inf_centro": (0.0, -0.5 * h, "Fibra inf. centro (-h/2)"),
            "borde_patin_sup_pos": (0.5 * b_f, 0.5 * h, "Borde patín sup. (+bf/2, +h/2)"),
            "borde_patin_sup_neg": (-0.5 * b_f, 0.5 * h, "Borde patín sup. (-bf/2, +h/2)"),
            "borde_patin_inf_pos": (0.5 * b_f, -0.5 * h, "Borde patín inf. (+bf/2, -h/2)"),
            "borde_patin_inf_neg": (-0.5 * b_f, -0.5 * h, "Borde patín inf. (-bf/2, -h/2)"),
            "union_alma_patin_sup": (0.0, 0.5 * h_w, "Unión alma-patín sup. (+hw/2)"),
            "union_alma_patin_inf": (0.0, -0.5 * h_w, "Unión alma-patín inf. (-hw/2)"),
            "eje_neutro": (0.0, 0.0, "Eje neutro (0, 0)"),
            "centroide": (0.0, 0.0, "Centroide (0, 0)"),
        }
        if pos in presets_i:
            c1, c2, etiq_def = presets_i[pos]
            return float(c1), float(c2), None, str(punto_h.get("etiqueta") or etiq_def)

        if "c1" in punto_h and "c2" in punto_h:
            c1 = _validar_numero_finito(punto_h["c1"], "punto_h.c1")
            c2 = _validar_numero_finito(punto_h["c2"], "punto_h.c2")
            en_patin = abs(c1) <= 0.5 * b_f + 1e-6 and (0.5 * h_w - 1e-6) <= abs(c2) <= (0.5 * h + 1e-6)
            en_alma = abs(c1) <= 0.5 * t_w + 1e-6 and abs(c2) <= 0.5 * h_w + 1e-6
            if not (en_patin or en_alma):
                raise ValueError(
                    f"El punto H ({c1:g}, {c2:g}) queda fuera del material del perfil I."
                )
            return float(c1), float(c2), None, str(punto_h.get("etiqueta") or f"Punto ({c1:g}, {c2:g})")

        raise ValueError("En perfil I indica 'posicion' o ('c1', 'c2') en 'punto_h'.")

    # perfil_t
    b_f = float(props_sec["b_f"])
    t_w = float(props_sec["t_w"])
    y_sup = float(props_sec["y_sup"])
    y_inf = float(props_sec["y_inf"])
    y_union = float(props_sec["y_union"])
    pos = str(punto_h.get("posicion", "")).strip().lower()
    presets_t = {
        "fibra_sup_centro": (0.0, y_sup, "Fibra sup. centro (+y_sup)"),
        "borde_patin_sup_pos": (0.5 * b_f, y_sup, "Borde patín sup. (+bf/2, +y_sup)"),
        "borde_patin_sup_neg": (-0.5 * b_f, y_sup, "Borde patín sup. (-bf/2, +y_sup)"),
        "union_alma_patin": (0.0, y_union, "Unión alma-patín (y_union)"),
        "eje_neutro": (0.0, 0.0, "Eje neutro (0, 0)"),
        "centroide": (0.0, 0.0, "Centroide (0, 0)"),
        "fibra_inf_centro": (0.0, y_inf, "Fibra inf. centro (y_inf)"),
    }
    if pos in presets_t:
        c1, c2, etiq_def = presets_t[pos]
        return float(c1), float(c2), None, str(punto_h.get("etiqueta") or etiq_def)

    if "c1" in punto_h and "c2" in punto_h:
        c1 = _validar_numero_finito(punto_h["c1"], "punto_h.c1")
        c2 = _validar_numero_finito(punto_h["c2"], "punto_h.c2")
        en_patin = abs(c1) <= 0.5 * b_f + 1e-6 and (y_union - 1e-6) <= c2 <= (y_sup + 1e-6)
        en_alma = abs(c1) <= 0.5 * t_w + 1e-6 and (y_inf - 1e-6) <= c2 <= (y_union + 1e-6)
        if not (en_patin or en_alma):
            raise ValueError(
                f"El punto H ({c1:g}, {c2:g}) queda fuera del material del perfil T."
            )
        return float(c1), float(c2), None, str(punto_h.get("etiqueta") or f"Punto ({c1:g}, {c2:g})")

    raise ValueError("En perfil T indica 'posicion' o ('c1', 'c2') en 'punto_h'.")


def calcular_combinados_3d(
    eje_corte: str,
    seccion: dict[str, Any],
    cargas: list[dict[str, Any]],
    punto_h: dict[str, Any],
    origen_corte: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
    sy: float | None = None,
    unidades: str = "ksi",
    tramos: list[Any] | None = None,
    *,
    syc: float | None = None,
    sut: float | None = None,
    suc: float | None = None,
    tipo_material: str = "ductil",
    kt: float = 1.0,
    kts: float = 1.0,
    base_local_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resuelve estática 3D en un corte, evalúa esfuerzos en el punto H y converge a Mohr 2D."""
    if unidades not in UNIDADES_VALIDAS:
        raise ValueError(f"Unidades inválidas '{unidades}'. Permitidos: {UNIDADES_VALIDAS}.")

    limite_fluencia: float | None = None
    if sy is not None:
        limite_fluencia = _validar_numero_finito(sy, "sy")
        if limite_fluencia <= 0.0:
            raise ValueError("El límite de fluencia 'sy' debe ser estrictamente positivo (> 0).")

    if base_local_override is not None:
        base = {
            "eje_corte": str(base_local_override.get("eje_corte", "oblicuo")),
            "e_n": np.asarray(base_local_override["e_n"], dtype=float),
            "e_1": np.asarray(base_local_override["e_1"], dtype=float),
            "e_2": np.asarray(base_local_override["e_2"], dtype=float),
            "label_n": str(base_local_override.get("label_n", "n̂")),
            "label_1": str(base_local_override.get("label_1", "e₁")),
            "label_2": str(base_local_override.get("label_2", "e₂")),
        }
    else:
        base = obtener_base_local(eje_corte)
    props_sec = _propiedades_seccion_3d(seccion)
    origen_vec = _validar_vec3(origen_corte, "origen_corte")
    geometria_tramos = construir_geometria_tramos_3d(tramos) if tramos is not None else None
    extremo_tramos = (
        np.asarray(geometria_tramos["extremo_final"], dtype=float)
        if geometria_tramos is not None
        else None
    )
    f_total, m_total, desglose_cargas = _resolver_cargas_3d(
        cargas,
        origen_vec,
        extremo_tramos=extremo_tramos,
    )
    c1, c2, angulo_h_deg, etiqueta_h = _resolver_punto_h(punto_h, props_sec)

    if unidades == "MPa":
        u_coord = "m"
        u_sec = "mm"
        u_fuerza = "kN"
        u_momento = "kN·m"
        f_fuerza = 1e3
        f_momento = 1e6
    else:
        u_coord = "in"
        u_sec = "in"
        u_fuerza = "kip"
        u_momento = "kip·in"
        f_fuerza = 1.0
        f_momento = 1.0

    e_n = base["e_n"]
    e_1 = base["e_1"]
    e_2 = base["e_2"]

    f_axial = float(np.dot(f_total, e_n))
    v_1 = float(np.dot(f_total, e_1))
    v_2 = float(np.dot(f_total, e_2))

    torque = float(np.dot(m_total, e_n))
    m_1 = float(np.dot(m_total, e_1))
    m_2 = float(np.dot(m_total, e_2))

    area = float(props_sec["area"])
    i_1 = float(props_sec["i_1"])
    i_2 = float(props_sec["i_2"])

    sigma_axial = float((f_axial * f_fuerza) / area)
    sigma_flex_1 = float((m_1 * f_momento * c2) / i_1)
    sigma_flex_2 = float(-(m_2 * f_momento * c1) / i_2)
    sigma_total = float(sigma_axial + sigma_flex_1 + sigma_flex_2)

    advertencias: list[str] = []

    if props_sec["tipo"] in ("circular_maciza", "circular_hueca"):
        r_h = float(np.hypot(c1, c2))
        j_pol = float(props_sec["j_polar"])
        if r_h > _TOL:
            e_tang = np.array([-c2 / r_h, c1 / r_h], dtype=float)
        else:
            e_tang = np.array([0.0, 1.0], dtype=float)

        tau_tors_vec_local = ((torque * f_momento) / j_pol) * np.array([-c2, c1], dtype=float)
        tau_tors_tang = float((torque * f_momento * r_h) / j_pol)

        # Cortante transversal: en el borde circular solo sobrevive la proyección sobre la tangente e_t
        v_local = np.array([v_1, v_2], dtype=float)
        v_tang = float(np.dot(v_local, e_tang))
        k_cort = float(props_sec["k_cortante"])
        if abs(r_h - float(props_sec["r_ext"])) <= 1e-6:
            tau_cort_tang = float(k_cort * f_fuerza * v_tang)
            tau_cort_vec_local = tau_cort_tang * e_tang
        else:
            # Punto interior: evaluación radial aproximada de Jourawski en cada eje
            r_ext = float(props_sec["r_ext"])
            tau_c1 = float(k_cort * f_fuerza * v_1 * max(0.0, 1.0 - (c1 / r_ext) ** 2))
            tau_c2 = float(k_cort * f_fuerza * v_2 * max(0.0, 1.0 - (c2 / r_ext) ** 2))
            tau_cort_vec_local = np.array([tau_c1, tau_c2], dtype=float)
            tau_cort_tang = float(np.dot(tau_cort_vec_local, e_tang))
            advertencias.append(
                "El punto H está en el interior del espesor; el cortante transversal se estimó por componente parabólica."
            )

        tau_vec_local = tau_tors_vec_local + tau_cort_vec_local
        tau_total = float(tau_tors_tang + tau_cort_tang)
        tau_tors_mag = float(abs(tau_tors_tang))
        tau_cort_mag = float(abs(tau_cort_tang))
    elif props_sec["tipo"] == "rectangular":
        b1 = float(props_sec["b1"])
        b2 = float(props_sec["b2"])
        # En Jourawski sobre eje 1 (V1 paralelo a e1), el flujo varía con c1: tau_1 = (3*V1/(2A))*(1 - (2*c1/b1)^2)
        tau_c1 = float((1.5 * v_1 * f_fuerza / area) * max(0.0, 1.0 - (2.0 * c1 / b1) ** 2))
        tau_c2 = float((1.5 * v_2 * f_fuerza / area) * max(0.0, 1.0 - (2.0 * c2 / b2) ** 2))
        tau_cort_vec_local = np.array([tau_c1, tau_c2], dtype=float)

        tau_tors_vec_local = np.zeros(2, dtype=float)
        if abs(torque) > _TOL:
            a_largo = max(b1, b2)
            b_corto = min(b1, b2)
            tau_max_sv = float(
                (torque * f_momento * (3.0 + 1.8 * (b_corto / a_largo))) / (a_largo * (b_corto**2))
            )
            en_borde_1 = abs(abs(c1) - 0.5 * b1) <= 1e-6
            en_borde_2 = abs(abs(c2) - 0.5 * b2) <= 1e-6
            if en_borde_1 and en_borde_2:
                pass  # En esquinas rectangulares el cortante por torsión es 0
            elif en_borde_2:
                # Borde horizontal (±b2/2): flujo torsional paralelo a -sgn(c2)*e1
                factor_lado = 1.0 if b1 >= b2 else (b1 / b2)
                perfil = max(0.0, 1.0 - (2.0 * c1 / b1) ** 2)
                sgn_c2 = 1.0 if c2 >= 0.0 else -1.0
                tau_tors_vec_local[0] = -sgn_c2 * tau_max_sv * factor_lado * perfil
            elif en_borde_1:
                # Borde vertical (±b1/2): flujo torsional paralelo a +sgn(c1)*e2
                factor_lado = 1.0 if b2 >= b1 else (b2 / b1)
                perfil = max(0.0, 1.0 - (2.0 * c2 / b2) ** 2)
                sgn_c1 = 1.0 if c1 >= 0.0 else -1.0
                tau_tors_vec_local[1] = sgn_c1 * tau_max_sv * factor_lado * perfil
            advertencias.append(
                "Torsión en sección rectangular calculada con la aproximación de Saint-Venant "
                "(nula en las esquinas y máxima en el centro del lado largo)."
            )

        tau_vec_local = tau_cort_vec_local + tau_tors_vec_local
        mag_tau = float(np.linalg.norm(tau_vec_local))
        if mag_tau <= _TOL:
            tau_total = 0.0
        else:
            # Preservar signo de la componente dominante (e2 o e1) para representación en Mohr 2D
            dom = tau_vec_local[0] if abs(tau_vec_local[0]) >= abs(tau_vec_local[1]) else tau_vec_local[1]
            tau_total = float((1.0 if dom >= 0.0 else -1.0) * mag_tau)
        tau_tors_mag = float(np.linalg.norm(tau_tors_vec_local))
        tau_cort_mag = float(np.linalg.norm(tau_cort_vec_local))
    else:
        # Perfiles abiertos I y T (Jourawski exacto por zona + aproximación torsional de pared delgada abierta)
        h_sec = float(props_sec["h"])
        b_f = float(props_sec["b_f"])
        t_f = float(props_sec["t_f"])
        t_w = float(props_sec["t_w"])
        h_w = float(props_sec["h_w"])
        j_abierto = float(props_sec["j_polar"])
        pos_req = str(punto_h.get("posicion", "")).strip().lower()

        if props_sec["tipo"] == "perfil_i":
            en_alma = abs(c1) <= 0.5 * t_w + 1e-6 and abs(c2) <= 0.5 * h_w + 1e-6
            if en_alma:
                q_union = b_f * t_f * 0.5 * (h_sec - t_f)
                q_2 = q_union + 0.5 * t_w * max(0.0, (0.5 * h_w) ** 2 - c2**2)
                tau_c2 = float((v_2 * f_fuerza * q_2) / (i_1 * t_w))
            else:
                q_2 = 0.5 * b_f * max(0.0, (0.5 * h_sec) ** 2 - c2**2)
                tau_c2 = float((v_2 * f_fuerza * q_2) / (i_1 * b_f))

            en_patin_horiz = abs(c2) >= 0.5 * h_w - 1e-6 and pos_req not in (
                "union_alma_patin_sup",
                "union_alma_patin_inf",
            )
            tau_c1 = (
                float((v_1 * f_fuerza * max(0.0, (0.5 * b_f) ** 2 - c1**2)) / (2.0 * i_2))
                if en_patin_horiz
                else 0.0
            )
        else:  # perfil_t
            y_bar = float(props_sec["y_bar"])
            y_sup = float(props_sec["y_sup"])
            y_union = float(props_sec["y_union"])
            en_alma = c2 <= y_union + 1e-6 and abs(c1) <= 0.5 * t_w + 1e-6
            if en_alma:
                q_2 = 0.5 * t_w * max(0.0, (y_bar**2) - (c2**2))
                tau_c2 = float((v_2 * f_fuerza * q_2) / (i_1 * t_w))
            else:
                q_2 = 0.5 * b_f * max(0.0, (y_sup**2) - (c2**2))
                tau_c2 = float((v_2 * f_fuerza * q_2) / (i_1 * b_f))

            en_patin_horiz = c2 >= y_union - 1e-6 and pos_req != "union_alma_patin"
            if en_patin_horiz:
                q_1 = 0.5 * t_f * max(0.0, (0.5 * b_f) ** 2 - c1**2)
                tau_c1 = float((v_1 * f_fuerza * q_1) / (i_2 * t_f))
            else:
                tau_c1 = 0.0

        tau_cort_vec_local = np.array([tau_c1, tau_c2], dtype=float)
        tau_tors_vec_local = np.zeros(2, dtype=float)
        if abs(torque) > _TOL:
            t_local = t_w if en_alma else t_f
            tau_sv_open = float((abs(torque * f_momento) * t_local) / j_abierto)
            sgn_t = 1.0 if torque >= 0.0 else -1.0
            if en_alma:
                tau_tors_vec_local[1] = sgn_t * tau_sv_open
            else:
                sgn_c2 = 1.0 if c2 >= 0.0 else -1.0
                tau_tors_vec_local[0] = -sgn_c2 * sgn_t * tau_sv_open
            advertencias.append(
                "Torsión en perfil abierto (I/T) estimada con Saint-Venant de pared delgada "
                "sin restricción por alabeo."
            )

        tau_vec_local = tau_cort_vec_local + tau_tors_vec_local
        mag_tau = float(np.linalg.norm(tau_vec_local))
        if mag_tau <= _TOL:
            tau_total = 0.0
        else:
            dom = tau_vec_local[0] if abs(tau_vec_local[0]) >= abs(tau_vec_local[1]) else tau_vec_local[1]
            tau_total = float((1.0 if dom >= 0.0 else -1.0) * mag_tau)
        tau_tors_mag = float(np.linalg.norm(tau_tors_vec_local))
        tau_cort_mag = float(np.linalg.norm(tau_cort_vec_local))

    # Vector cortante global 3D = tau_1 * e_1 + tau_2 * e_2
    tau_vec_global = tau_vec_local[0] * e_1 + tau_vec_local[1] * e_2
    punto_h_global = origen_vec + (c1 * e_1 + c2 * e_2) * (1e-3 if unidades == "MPa" else 1.0)

    mohr_2d = calcular_mohr_2d(
        sigma_x=sigma_total,
        sigma_y=0.0,
        tau_xy=tau_total,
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

    return {
        "entradas": {
            "eje_corte": base["eje_corte"],
            "origen_corte": [float(v) for v in origen_vec],
            "seccion": seccion,
            "punto_h": punto_h,
            "sy": limite_fluencia,
            "syc": syc,
            "sut": sut,
            "suc": suc,
            "tipo_material": tipo_material,
            "kt": float(mohr_2d["entradas"]["kt"]),
            "kts": float(mohr_2d["entradas"]["kts"]),
            "unidades": unidades,
            "unidad_coordenadas": u_coord,
            "unidad_seccion": u_sec,
            "unidad_fuerza": u_fuerza,
            "unidad_momento": u_momento,
        },
        "base_local": {
            "e_n": [float(v) for v in e_n],
            "e_1": [float(v) for v in e_1],
            "e_2": [float(v) for v in e_2],
            "label_n": base["label_n"],
            "label_1": base["label_1"],
            "label_2": base["label_2"],
        },
        "seccion_calculada": {
            "tipo": props_sec["tipo"],
            "dimensiones": props_sec["dimensiones"],
            "area": area,
            "i_1": i_1,
            "i_2": i_2,
            "j_polar": props_sec["j_polar"],
        },
        "cargas_desglose": desglose_cargas,
        "resultantes_corte": {
            "fuerza_global": [float(v) for v in f_total],
            "momento_global": [float(v) for v in m_total],
            "f_axial": f_axial,
            "v_1": v_1,
            "v_2": v_2,
            "torque": torque,
            "m_1": m_1,
            "m_2": m_2,
        },
        "punto_h_resultado": {
            "etiqueta": etiqueta_h,
            "c1": float(c1),
            "c2": float(c2),
            "angulo_deg": angulo_h_deg,
            "coordenadas_globales": [float(v) for v in punto_h_global],
            "sigma_axial": sigma_axial,
            "sigma_flex_1": sigma_flex_1,
            "sigma_flex_2": sigma_flex_2,
            "sigma_total": sigma_total,
            "tau_torsion": float(tau_tors_tang) if props_sec["tipo"] in ("circular_maciza", "circular_hueca") else tau_tors_mag,
            "tau_cortante": float(tau_cort_tang) if props_sec["tipo"] in ("circular_maciza", "circular_hueca") else tau_cort_mag,
            "tau_torsion_mag": tau_tors_mag,
            "tau_cortante_mag": tau_cort_mag,
            "tau_vector_local": [float(tau_vec_local[0]), float(tau_vec_local[1])],
            "tau_vector_global": [float(v) for v in tau_vec_global],
            "tau_total": tau_total,
        },
        "tramos_geometria": geometria_tramos,
        "advertencias": advertencias,
        "mohr_2d": mohr_2d,
    }


def generar_candidatos_seccion_3d(seccion: dict[str, Any]) -> list[dict[str, Any]]:
    """Genera los puntos candidatos representativos de una sección transversal 3D."""
    props = _propiedades_seccion_3d(seccion)
    tipo = props["tipo"]
    candidatos: list[dict[str, Any]] = []

    if tipo in ("circular_maciza", "circular_hueca"):
        presets_ang = {
            0.0: ("borde_e1_pos", "Borde +e₁ (0°)"),
            90.0: ("borde_e2_pos", "Borde +e₂ (90°)"),
            180.0: ("borde_e1_neg", "Borde -e₁ (180°)"),
            270.0: ("borde_e2_neg", "Borde -e₂ (270°)"),
        }
        for paso in range(16):
            ang = float(paso * 22.5)
            pos_key, etq_def = presets_ang.get(ang, (None, f"Borde α={ang:g}°"))
            pt_ref: dict[str, Any] = {"angulo_deg": ang, "etiqueta": etq_def}
            if pos_key is not None:
                pt_ref["posicion"] = pos_key
            c1, c2, _, etq = _resolver_punto_h(pt_ref, props)
            candidatos.append(
                {
                    "etiqueta": etq,
                    "c1": c1,
                    "c2": c2,
                    "angulo_deg": ang if ang <= 180.0 else ang - 360.0,
                    "posicion": pos_key,
                }
            )
        if tipo == "circular_maciza":
            candidatos.append(
                {
                    "etiqueta": "Centroide (0, 0)",
                    "c1": 0.0,
                    "c2": 0.0,
                    "angulo_deg": 0.0,
                    "posicion": "centroide",
                }
            )
        return candidatos

    if tipo == "rectangular":
        claves = (
            "esquina_pos_pos",
            "esquina_neg_pos",
            "esquina_neg_neg",
            "esquina_pos_neg",
            "centro_borde_e1_pos",
            "centro_borde_e1_neg",
            "centro_borde_e2_pos",
            "centro_borde_e2_neg",
            "centroide",
        )
    elif tipo == "perfil_i":
        claves = (
            "fibra_sup_centro",
            "fibra_inf_centro",
            "borde_patin_sup_pos",
            "borde_patin_sup_neg",
            "borde_patin_inf_pos",
            "borde_patin_inf_neg",
            "union_alma_patin_sup",
            "union_alma_patin_inf",
            "eje_neutro",
        )
    else:
        claves = (
            "fibra_sup_centro",
            "borde_patin_sup_pos",
            "borde_patin_sup_neg",
            "union_alma_patin",
            "eje_neutro",
            "fibra_inf_centro",
        )

    for pos_key in claves:
        c1, c2, _, etq = _resolver_punto_h({"posicion": pos_key}, props)
        candidatos.append(
            {
                "etiqueta": etq,
                "c1": c1,
                "c2": c2,
                "angulo_deg": None,
                "posicion": pos_key,
            }
        )
    return candidatos


def _proyectar_punto_en_polilinea(
    punto: np.ndarray,
    segmentos: list[dict[str, Any]],
) -> float:
    """Devuelve la coordenada de arco s_global del punto más cercano sobre la polilínea."""
    mejor_dist = float("inf")
    mejor_s = 0.0
    for seg in segmentos:
        p_ini = np.asarray(seg["inicio"], dtype=float)
        p_fin = np.asarray(seg["fin"], dtype=float)
        delta = p_fin - p_ini
        l2 = float(np.dot(delta, delta))
        if l2 <= _TOL:
            continue
        t = float(np.clip(np.dot(punto - p_ini, delta) / l2, 0.0, 1.0))
        proy = p_ini + t * delta
        dist = float(np.linalg.norm(punto - proy))
        if dist < mejor_dist - 1e-12:
            mejor_dist = dist
            mejor_s = float(seg["s_inicio"]) + t * float(seg["longitud"])
    return mejor_s


def _extraer_severidad_mohr(mohr_2d: dict[str, Any]) -> tuple[float, float | None, str, float]:
    """Devuelve (severidad, factor_seguridad_min, criterio_dominante, sigma_vm)."""
    pri = mohr_2d["principales"]
    s1 = float(pri["sigma_1"])
    s2 = float(pri["sigma_2"])
    sigma_vm = float(np.sqrt(max(0.0, s1 * s1 - s1 * s2 + s2 * s2)))

    falla = mohr_2d.get("falla")
    if not falla:
        return sigma_vm, None, "Von Mises", sigma_vm

    nombres = (
        ("Von Mises", "von_mises"),
        ("Tresca", "tresca"),
        ("Mohr-Coulomb Dúctil", "mohr_coulomb_ductil"),
        ("Mohr-Coulomb Frágil", "mohr_coulomb_fragil"),
        ("Mohr Modificado", "mohr_modificado"),
    )
    n_min: float | None = None
    criterio_dom = "Equivalentes"
    sin_carga = True
    for nombre_cr, clave_cr in nombres:
        cr = falla.get(clave_cr)
        if not cr:
            continue
        n_val = cr.get("factor_seguridad")
        if n_val is None:
            continue
        sin_carga = False
        if n_min is None or float(n_val) < n_min - 1e-9:
            n_min = float(n_val)
            criterio_dom = nombre_cr

    if sin_carga or n_min is None:
        return 0.0, None, "SIN CARGA", sigma_vm

    severidad = 1.0 / max(n_min, 1e-12)
    return severidad, n_min, criterio_dom, sigma_vm


def analizar_pieza_3d(
    tramos: list[Any],
    seccion: dict[str, Any],
    cargas: list[dict[str, Any]],
    unidades: str = "MPa",
    *,
    origen_base: tuple[float, float, float] | list[float] = (0.0, 0.0, 0.0),
    sy: float | None = None,
    syc: float | None = None,
    sut: float | None = None,
    suc: float | None = None,
    tipo_material: str = "ductil",
    kt: float = 1.0,
    kts: float = 1.0,
    estacion_inspeccion: dict[str, Any] | None = None,
    punto_seccion: dict[str, Any] | None = None,
    estaciones_por_tramo: int = 7,
    top_n: int = 5,
) -> dict[str, Any]:
    """Barre toda la pieza 3D para sugerir puntos críticos e inspeccionar cualquier punto libre."""
    if not isinstance(cargas, list) or len(cargas) == 0:
        raise ValueError("Debes proporcionar al menos una carga en 'cargas'.")
    if int(estaciones_por_tramo) < 2:
        raise ValueError("'estaciones_por_tramo' debe ser al menos 2.")
    if int(top_n) < 1:
        raise ValueError("'top_n' debe ser al menos 1.")

    geo = construir_geometria_tramos_3d(tramos, origen_base=origen_base)
    segmentos = geo["segmentos"]
    nodos = geo["nodos"]
    l_total = float(geo["longitud_total"])
    origen_base_vec = np.asarray(nodos[0], dtype=float)

    s_acum = 0.0
    nodos_etiquetados: list[dict[str, Any]] = [
        {
            "idx": 0,
            "etiqueta": "O (Base)",
            "coords": [float(v) for v in nodos[0]],
            "s_global": 0.0,
        }
    ]
    for idx_seg, seg in enumerate(segmentos):
        seg["idx"] = idx_seg
        seg["s_inicio"] = float(s_acum)
        s_acum += float(seg["longitud"])
        seg["s_fin"] = float(s_acum)
        letra = chr(ord("A") + idx_seg) if idx_seg < 26 else f"N{idx_seg + 1}"
        nodos_etiquetados.append(
            {
                "idx": idx_seg + 1,
                "etiqueta": f"{letra} (Extremo libre)" if idx_seg == len(segmentos) - 1 else letra,
                "coords": [float(v) for v in nodos[idx_seg + 1]],
                "s_global": float(s_acum),
            }
        )

    # Normalizar cargas con coordenada de arco s_carga para corte aguas abajo
    cargas_norm: list[tuple[float, dict[str, Any]]] = []
    for idx_cg, cg in enumerate(cargas, start=1):
        if not isinstance(cg, dict):
            raise ValueError(f"La carga #{idx_cg} debe ser un diccionario.")
        cg_copia = copy.deepcopy(cg)
        modo = str(cg_copia.get("modo", "componentes")).strip().lower()
        nodo_idx = cg_copia.get("nodo_idx")

        if isinstance(nodo_idx, int) and 0 <= nodo_idx < len(nodos_etiquetados):
            pt_nodo = nodos_etiquetados[nodo_idx]["coords"]
            s_cg = float(nodos_etiquetados[nodo_idx]["s_global"])
            if modo != "momento" and cg_copia.get("punto_aplicacion") is None:
                cg_copia["punto_aplicacion"] = list(pt_nodo)
        elif modo == "momento":
            if cg_copia.get("punto_aplicacion") is not None:
                pt_m = _validar_vec3(cg_copia["punto_aplicacion"], f"cargas[{idx_cg}].punto_aplicacion")
                s_cg = _proyectar_punto_en_polilinea(pt_m, segmentos)
            else:
                s_cg = l_total
        elif cg_copia.get("punto_aplicacion") is not None:
            pt_d = _validar_vec3(cg_copia["punto_aplicacion"], f"cargas[{idx_cg}].punto_aplicacion")
            s_cg = _proyectar_punto_en_polilinea(pt_d, segmentos)
        elif cg_copia.get("en_extremo"):
            s_cg = l_total
        elif cg_copia.get("r") is not None:
            r_v = _validar_vec3(cg_copia["r"], f"cargas[{idx_cg}].r")
            s_cg = _proyectar_punto_en_polilinea(origen_base_vec + r_v, segmentos)
        else:
            raise ValueError(
                f"En la carga #{idx_cg}, indica 'punto_aplicacion', 'nodo_idx' o 'en_extremo'."
            )
        cargas_norm.append((s_cg, cg_copia))

    candidatos_sec = generar_candidatos_seccion_3d(seccion)
    extremo_vec = np.asarray(nodos[-1], dtype=float)

    def _evaluar_estacion(
        tramo_idx: int,
        frac: float,
        solo_resumen: bool = False,
    ) -> dict[str, Any]:
        seg = segmentos[tramo_idx]
        f_clamp = float(min(max(frac, 0.0), 1.0))
        p_ini = np.asarray(seg["inicio"], dtype=float)
        p_fin = np.asarray(seg["fin"], dtype=float)
        origen_corte = p_ini + f_clamp * (p_fin - p_ini)
        s_local = f_clamp * float(seg["longitud"])
        s_global = float(seg["s_inicio"]) + s_local
        base_local = obtener_base_desde_vector(seg["eje_unitario"])

        activas = [cg for s_cg, cg in cargas_norm if s_cg >= s_global - 1e-6]
        if not activas:
            activas = [
                {
                    "etiqueta": "Sin carga aguas abajo",
                    "modo": "componentes",
                    "componentes": [0.0, 0.0, 0.0],
                    "punto_aplicacion": [float(v) for v in origen_corte],
                }
            ]

        if solo_resumen:
            f_tot, m_tot, _ = _resolver_cargas_3d(
                activas,
                origen_corte,
                extremo_tramos=extremo_vec,
            )
            e_n = base_local["e_n"]
            e_1 = base_local["e_1"]
            e_2 = base_local["e_2"]
            return {
                "tramo_idx": tramo_idx,
                "tramo_nombre": seg["etiqueta"],
                "fraccion": f_clamp,
                "s_local": s_local,
                "s_global": s_global,
                "origen_corte": [float(v) for v in origen_corte],
                "base_local": base_local,
                "cargas_activas": activas,
                "f_axial": float(np.dot(f_tot, e_n)),
                "v_mag": float(np.hypot(np.dot(f_tot, e_1), np.dot(f_tot, e_2))),
                "torque": float(np.dot(m_tot, e_n)),
                "m_flex_mag": float(np.hypot(np.dot(m_tot, e_1), np.dot(m_tot, e_2))),
            }

        return {
            "tramo_idx": tramo_idx,
            "tramo_nombre": seg["etiqueta"],
            "fraccion": f_clamp,
            "s_local": s_local,
            "s_global": s_global,
            "origen_corte": [float(v) for v in origen_corte],
            "base_local": base_local,
            "cargas_activas": activas,
        }

    estaciones_resumen: list[dict[str, Any]] = []
    evaluaciones_todas: list[dict[str, Any]] = []

    for idx_seg, seg in enumerate(segmentos):
        fracs_set = set(round(float(val), 6) for val in np.linspace(0.0, 1.0, int(estaciones_por_tramo)))
        for s_cg, _ in cargas_norm:
            if seg["s_inicio"] + 1e-6 < s_cg < seg["s_fin"] - 1e-6:
                fracs_set.add(round((s_cg - seg["s_inicio"]) / seg["longitud"], 6))

        for frac in sorted(fracs_set):
            est = _evaluar_estacion(idx_seg, frac, solo_resumen=True)
            estaciones_resumen.append(
                {
                    "tramo_idx": est["tramo_idx"],
                    "tramo_nombre": est["tramo_nombre"],
                    "fraccion": est["fraccion"],
                    "s_local": est["s_local"],
                    "s_global": est["s_global"],
                    "f_axial": est["f_axial"],
                    "v_mag": est["v_mag"],
                    "torque": est["torque"],
                    "m_flex_mag": est["m_flex_mag"],
                }
            )

            for cand in candidatos_sec:
                pt_h_cand = (
                    {"etiqueta": cand["etiqueta"], "posicion": cand["posicion"]}
                    if cand.get("posicion") is not None
                    else {"etiqueta": cand["etiqueta"], "c1": cand["c1"], "c2": cand["c2"]}
                )
                res_cand = calcular_combinados_3d(
                    eje_corte=est["base_local"]["eje_corte"]
                    if est["base_local"]["eje_corte"] in _BASES_LOCALES
                    else "+x",
                    seccion=seccion,
                    cargas=est["cargas_activas"],
                    punto_h=pt_h_cand,
                    origen_corte=est["origen_corte"],
                    sy=sy,
                    unidades=unidades,
                    tramos=tramos,
                    syc=syc,
                    sut=sut,
                    suc=suc,
                    tipo_material=tipo_material,
                    kt=kt,
                    kts=kts,
                    base_local_override=est["base_local"],
                )
                severidad, n_min, crit_dom, sigma_vm = _extraer_severidad_mohr(res_cand["mohr_2d"])
                pt_h_res = res_cand["punto_h_resultado"]
                evaluaciones_todas.append(
                    {
                        "tramo_idx": idx_seg,
                        "tramo_nombre": seg["etiqueta"],
                        "fraccion": est["fraccion"],
                        "s_local": est["s_local"],
                        "s_global": est["s_global"],
                        "origen_corte": est["origen_corte"],
                        "etiqueta": cand["etiqueta"],
                        "posicion": cand.get("posicion"),
                        "angulo_deg": cand.get("angulo_deg"),
                        "c1": float(pt_h_res["c1"]),
                        "c2": float(pt_h_res["c2"]),
                        "coordenadas_globales": pt_h_res["coordenadas_globales"],
                        "sigma_total": float(pt_h_res["sigma_total"]),
                        "tau_total": float(pt_h_res["tau_total"]),
                        "sigma_vm": float(sigma_vm),
                        "factor_seguridad": n_min,
                        "criterio_dominante": crit_dom,
                        "severidad": float(severidad),
                    }
                )

    evaluaciones_todas.sort(
        key=lambda ev: (-round(ev["severidad"], 8), round(ev["s_global"], 8), -round(ev["sigma_vm"], 8))
    )

    criticos_sugeridos: list[dict[str, Any]] = []
    vistos: set[tuple[int, float, float, float]] = set()
    for ev in evaluaciones_todas:
        clave_dedup = (
            ev["tramo_idx"],
            round(ev["fraccion"], 3),
            round(ev["c1"], 4),
            round(ev["c2"], 4),
        )
        if clave_dedup in vistos:
            continue
        vistos.add(clave_dedup)
        item = dict(ev)
        item["ranking"] = len(criticos_sugeridos) + 1
        criticos_sugeridos.append(item)
        if len(criticos_sugeridos) >= int(top_n):
            break

    top_crit = criticos_sugeridos[0]
    if estacion_inspeccion is not None:
        t_idx_raw = int(estacion_inspeccion.get("tramo_idx", 0))
        t_idx_insp = min(max(t_idx_raw, 0), len(segmentos) - 1)
        if "s_local" in estacion_inspeccion and estacion_inspeccion["s_local"] is not None:
            l_seg = float(segmentos[t_idx_insp]["longitud"])
            s_loc_req = _validar_numero_finito(estacion_inspeccion["s_local"], "estacion_inspeccion.s_local")
            frac_insp = float(min(max(s_loc_req / l_seg, 0.0), 1.0))
        else:
            frac_req = _validar_numero_finito(estacion_inspeccion.get("fraccion", 0.0), "estacion_inspeccion.fraccion")
            frac_insp = float(min(max(frac_req, 0.0), 1.0))
    else:
        t_idx_insp = int(top_crit["tramo_idx"])
        frac_insp = float(top_crit["fraccion"])

    est_insp = _evaluar_estacion(t_idx_insp, frac_insp, solo_resumen=False)

    if punto_seccion is not None:
        pt_insp = dict(punto_seccion)
    else:
        pt_insp = {
            "etiqueta": top_crit["etiqueta"],
            "c1": top_crit["c1"],
            "c2": top_crit["c2"],
        }

    res_insp = calcular_combinados_3d(
        eje_corte=est_insp["base_local"]["eje_corte"]
        if est_insp["base_local"]["eje_corte"] in _BASES_LOCALES
        else "+x",
        seccion=seccion,
        cargas=est_insp["cargas_activas"],
        punto_h=pt_insp,
        origen_corte=est_insp["origen_corte"],
        sy=sy,
        unidades=unidades,
        tramos=tramos,
        syc=syc,
        sut=sut,
        suc=suc,
        tipo_material=tipo_material,
        kt=kt,
        kts=kts,
        base_local_override=est_insp["base_local"],
    )

    sev_insp, _, _, _ = _extraer_severidad_mohr(res_insp["mohr_2d"])
    sev_max = float(top_crit["severidad"])
    es_critico = bool(sev_max > 1e-9 and sev_insp >= 0.985 * sev_max)

    return {
        "geometria_tramos": geo,
        "nodos_etiquetados": nodos_etiquetados,
        "estaciones_resumen": estaciones_resumen,
        "puntos_criticos_sugeridos": criticos_sugeridos,
        "candidatos_seccion": candidatos_sec,
        "inspeccion": {
            "tramo_idx": est_insp["tramo_idx"],
            "tramo_nombre": est_insp["tramo_nombre"],
            "fraccion": est_insp["fraccion"],
            "s_local": est_insp["s_local"],
            "s_global": est_insp["s_global"],
            "es_critico": es_critico,
            "resultado_3d": res_insp,
        },
    }
