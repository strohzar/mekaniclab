"""Conversión determinista de unidades de ingeniería (SI e Inglés) para MecánikLab.

Mantiene los cálculos de `core/` en sus unidades canónicas según el sistema elegido
(`"MPa"` o `"ksi"`), permitiendo que el usuario ingrese magnitudes en cualquier unidad
habitual (`mm`, `cm`, `m`, `in`, `ft`, `MPa`, `kPa`, `bar`, `psi`, `ksi`, `N`, `kN`,
`kgf`, `lbf`, `kip`, etc.).
"""

from __future__ import annotations

from core.mohr import _validar_numero_finito

UNIDADES_LONGITUD: tuple[str, ...] = ("mm", "cm", "m", "in", "ft")
UNIDADES_ESFUERZO: tuple[str, ...] = ("MPa", "kPa", "Pa", "GPa", "bar", "psi", "ksi")
UNIDADES_FUERZA: tuple[str, ...] = ("kN", "N", "MN", "kgf", "lbf", "kip")
UNIDADES_CARGA_DIST: tuple[str, ...] = ("kN/m", "N/m", "N/mm", "kip/ft", "kip/in", "lbf/ft", "lbf/in")
UNIDADES_MOMENTO: tuple[str, ...] = ("kN·m", "N·m", "N·mm", "kgf·m", "kip·ft", "kip·in", "lbf·ft", "lbf·in")

_FACTOR_LONGITUD_A_M: dict[str, float] = {
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "in": 0.0254,
    "ft": 0.3048,
}

_FACTOR_ESFUERZO_A_MPA: dict[str, float] = {
    "Pa": 1e-6,
    "kPa": 1e-3,
    "MPa": 1.0,
    "GPa": 1e3,
    "bar": 0.1,
    "psi": 0.006894757293168,
    "ksi": 6.894757293168,
}

_FACTOR_FUERZA_A_KN: dict[str, float] = {
    "N": 1e-3,
    "kN": 1.0,
    "MN": 1e3,
    "kgf": 9.80665e-3,
    "lbf": 4.4482216152605e-3,
    "kip": 4.4482216152605,
}

_FACTOR_DIST_A_KN_M: dict[str, float] = {
    "kN/m": 1.0,
    "N/m": 1e-3,
    "N/mm": 1.0,
    "kip/ft": 4.4482216152605 / 0.3048,
    "kip/in": 4.4482216152605 / 0.0254,
    "lbf/ft": 4.4482216152605e-3 / 0.3048,
    "lbf/in": 4.4482216152605e-3 / 0.0254,
}

_FACTOR_MOMENTO_A_KN_M: dict[str, float] = {
    "kN·m": 1.0,
    "N·m": 1e-3,
    "N·mm": 1e-6,
    "kgf·m": 9.80665e-3,
    "kip·ft": 4.4482216152605 * 0.3048,
    "kip·in": 4.4482216152605 * 0.0254,
    "lbf·ft": 4.4482216152605e-3 * 0.3048,
    "lbf·in": 4.4482216152605e-3 * 0.0254,
}

_MAPA_CANONICO: dict[str, dict[str, dict[str, str]]] = {
    "mohr_2d": {
        "MPa": {"esfuerzo": "MPa"},
        "ksi": {"esfuerzo": "ksi"},
    },
    "cilindro_presion": {
        "MPa": {"longitud": "mm", "esfuerzo": "MPa", "fuerza": "kN", "momento": "N·m"},
        "ksi": {"longitud": "in", "esfuerzo": "ksi", "fuerza": "kip", "momento": "kip·in"},
    },
    "viga_eje": {
        "MPa": {"longitud_viga": "m", "longitud_sec": "mm", "esfuerzo": "MPa", "fuerza": "kN", "distribuida": "kN/m", "momento": "kN·m"},
        "ksi": {"longitud_viga": "ft", "longitud_sec": "in", "esfuerzo": "ksi", "fuerza": "kip", "distribuida": "kip/ft", "momento": "kip·ft"},
    },
    "combinado_3d": {
        "MPa": {"longitud_tramo": "m", "longitud_sec": "mm", "esfuerzo": "MPa", "fuerza": "kN", "momento": "kN·m"},
        "ksi": {"longitud_tramo": "in", "longitud_sec": "in", "esfuerzo": "ksi", "fuerza": "kip", "momento": "kip·in"},
    },
}


def _convertir_con_tabla(
    valor: float,
    origen: str,
    destino: str,
    tabla: dict[str, float],
    magnitud: str,
) -> float:
    """Convierte un valor escalar finito usando factores lineales a una unidad base."""
    num = _validar_numero_finito(valor, f"{magnitud}.valor")
    u_orig = str(origen or "").strip()
    u_dest = str(destino or "").strip()
    if u_orig not in tabla:
        raise ValueError(f"Unidad de {magnitud} de origen desconocida: '{u_orig}'. Válidas: {tuple(tabla.keys())}.")
    if u_dest not in tabla:
        raise ValueError(f"Unidad de {magnitud} de destino desconocida: '{u_dest}'. Válidas: {tuple(tabla.keys())}.")
    if u_orig == u_dest:
        return float(num)
    return float(num * (tabla[u_orig] / tabla[u_dest]))


def convertir_longitud(valor: float, origen: str, destino: str) -> float:
    """Convierte longitudes entre `mm`, `cm`, `m`, `in` y `ft`."""
    return _convertir_con_tabla(valor, origen, destino, _FACTOR_LONGITUD_A_M, "longitud")


def convertir_esfuerzo(valor: float, origen: str, destino: str) -> float:
    """Convierte esfuerzos/presiones entre `Pa`, `kPa`, `MPa`, `GPa`, `bar`, `psi` y `ksi`."""
    return _convertir_con_tabla(valor, origen, destino, _FACTOR_ESFUERZO_A_MPA, "esfuerzo")


def convertir_fuerza(valor: float, origen: str, destino: str) -> float:
    """Convierte fuerzas entre `N`, `kN`, `MN`, `kgf`, `lbf` y `kip`."""
    return _convertir_con_tabla(valor, origen, destino, _FACTOR_FUERZA_A_KN, "fuerza")


def convertir_carga_distribuida(valor: float, origen: str, destino: str) -> float:
    """Convierte cargas distribuidas entre `kN/m`, `N/m`, `N/mm`, `kip/ft`, `kip/in`, `lbf/ft` y `lbf/in`."""
    return _convertir_con_tabla(valor, origen, destino, _FACTOR_DIST_A_KN_M, "carga_distribuida")


def convertir_momento(valor: float, origen: str, destino: str) -> float:
    """Convierte momentos y torques entre `kN·m`, `N·m`, `N·mm`, `kgf·m`, `kip·ft`, `kip·in`, `lbf·ft` y `lbf·in`."""
    return _convertir_con_tabla(valor, origen, destino, _FACTOR_MOMENTO_A_KN_M, "momento")


def unidades_canonicas_modulo(modulo: str, sistema: str) -> dict[str, str]:
    """Devuelve las unidades canónicas internas de un módulo para el sistema `'MPa'` o `'ksi'`."""
    mod_limpio = str(modulo or "").strip()
    sist_limpio = str(sistema or "").strip()
    if mod_limpio not in _MAPA_CANONICO:
        raise ValueError(f"Módulo desconocido '{modulo}'. Permitidos: {tuple(_MAPA_CANONICO.keys())}.")
    if sist_limpio not in ("MPa", "ksi"):
        raise ValueError(f"Sistema inválido '{sistema}'. Debe ser 'MPa' o 'ksi'.")
    return dict(_MAPA_CANONICO[mod_limpio][sist_limpio])
