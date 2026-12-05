"""Catálogo de materiales de ingeniería basado en las tablas de Shigley.

Referencias:
- Tabla A-20: Propiedades deterministas de algunos aceros al carbono y aleados (HR / CD).
- Tabla A-21: Resistencias promedio de algunos aceros aleados tratados térmicamente (Q&T).
- Tabla A-24: Propiedades mecánicas de hierros fundidos grises (ASTM A48).

Unidades base internas en MPa; conversión exacta a ksi usando 1 ksi = 6.894757293168361 MPa.
"""

from __future__ import annotations

from typing import Any

MPA_POR_KSI: float = 6.894757293168361


def _reg_acero(
    nombre: str,
    tabla: str,
    sut_mpa: float,
    sy_mpa: float,
    sut_ksi: float,
    sy_ksi: float,
) -> dict[str, Any]:
    """Construye un registro de acero dúctil (Syt = Syc = Sy, Sut = Suc)."""
    return {
        "nombre": nombre,
        "categoria": "Acero (Dúctil)",
        "tipo_material": "ductil",
        "tabla": tabla,
        "MPa": {
            "syt": float(sy_mpa),
            "syc": float(sy_mpa),
            "sut": float(sut_mpa),
            "suc": float(sut_mpa),
        },
        "ksi": {
            "syt": float(sy_ksi),
            "syc": float(sy_ksi),
            "sut": float(sut_ksi),
            "suc": float(sut_ksi),
        },
    }


def _reg_hierro_fundido(
    nombre: str,
    tabla: str,
    sut_ksi: float,
    suc_ksi: float,
) -> dict[str, Any]:
    """Construye un registro de hierro fundido frágil (Tabla A-24, sin fluencia marcada)."""
    sut_mpa = round(sut_ksi * MPA_POR_KSI, 1)
    suc_mpa = round(suc_ksi * MPA_POR_KSI, 1)
    return {
        "nombre": nombre,
        "categoria": "Hierro fundido (Frágil)",
        "tipo_material": "fragil",
        "tabla": tabla,
        "MPa": {
            "syt": None,
            "syc": None,
            "sut": float(sut_mpa),
            "suc": float(suc_mpa),
        },
        "ksi": {
            "syt": None,
            "syc": None,
            "sut": float(sut_ksi),
            "suc": float(suc_ksi),
        },
    }


CATALOGO_MATERIALES: list[dict[str, Any]] = [
    # Tabla A-20 (Shigley) - Aceros al carbono laminados en caliente (HR) y estirados en frío (CD)
    _reg_acero("AISI 1006 HR (Tabla A-20)", "A-20", 300.0, 170.0, 43.0, 24.0),
    _reg_acero("AISI 1006 CD (Tabla A-20)", "A-20", 330.0, 280.0, 48.0, 41.0),
    _reg_acero("AISI 1010 HR (Tabla A-20)", "A-20", 320.0, 180.0, 47.0, 26.0),
    _reg_acero("AISI 1010 CD (Tabla A-20)", "A-20", 370.0, 300.0, 53.0, 44.0),
    _reg_acero("AISI 1015 HR (Tabla A-20)", "A-20", 340.0, 190.0, 50.0, 27.5),
    _reg_acero("AISI 1015 CD (Tabla A-20)", "A-20", 390.0, 320.0, 56.0, 47.0),
    _reg_acero("AISI 1018 HR (Tabla A-20)", "A-20", 400.0, 220.0, 58.0, 32.0),
    _reg_acero("AISI 1018 CD (Tabla A-20)", "A-20", 440.0, 370.0, 64.0, 54.0),
    _reg_acero("AISI 1020 HR (Tabla A-20)", "A-20", 380.0, 210.0, 55.0, 30.0),
    _reg_acero("AISI 1020 CD (Tabla A-20)", "A-20", 470.0, 390.0, 68.0, 57.0),
    _reg_acero("AISI 1030 HR (Tabla A-20)", "A-20", 470.0, 260.0, 68.0, 37.5),
    _reg_acero("AISI 1030 CD (Tabla A-20)", "A-20", 520.0, 440.0, 76.0, 64.0),
    _reg_acero("AISI 1040 HR (Tabla A-20)", "A-20", 520.0, 290.0, 76.0, 42.0),
    _reg_acero("AISI 1040 CD (Tabla A-20)", "A-20", 590.0, 490.0, 85.0, 71.0),
    _reg_acero("AISI 1045 HR (Tabla A-20)", "A-20", 570.0, 310.0, 82.0, 45.0),
    _reg_acero("AISI 1045 CD (Tabla A-20)", "A-20", 630.0, 530.0, 91.0, 77.0),
    _reg_acero("AISI 1050 HR (Tabla A-20)", "A-20", 620.0, 340.0, 90.0, 49.5),
    _reg_acero("AISI 1050 CD (Tabla A-20)", "A-20", 690.0, 580.0, 100.0, 84.0),
    _reg_acero("AISI 1060 HR (Tabla A-20)", "A-20", 680.0, 370.0, 98.0, 54.0),
    _reg_acero("AISI 1095 HR (Tabla A-20)", "A-20", 830.0, 460.0, 120.0, 66.0),
    # Tabla A-21 (Shigley) - Aceros aleados templados y revenidos (Q&T)
    _reg_acero("AISI 4140 Q&T 425°C / 800°F (Tabla A-21)", "A-21", 1248.0, 1138.0, 181.0, 165.0),
    _reg_acero("AISI 4140 Q&T 540°C / 1000°F (Tabla A-21)", "A-21", 951.0, 834.0, 138.0, 121.0),
    _reg_acero("AISI 4340 Q&T 425°C / 800°F (Tabla A-21)", "A-21", 1468.0, 1365.0, 213.0, 198.0),
    _reg_acero("AISI 4340 Q&T 540°C / 1000°F (Tabla A-21)", "A-21", 1207.0, 1145.0, 175.0, 166.0),
    # Tabla A-24 (Shigley) - Hierros fundidos grises (ASTM A48)
    _reg_hierro_fundido("Hierro Fundido ASTM No. 20 (Tabla A-24)", "A-24", 22.0, 83.0),
    _reg_hierro_fundido("Hierro Fundido ASTM No. 25 (Tabla A-24)", "A-24", 26.0, 97.0),
    _reg_hierro_fundido("Hierro Fundido ASTM No. 30 (Tabla A-24)", "A-24", 31.0, 109.0),
    _reg_hierro_fundido("Hierro Fundido ASTM No. 35 (Tabla A-24)", "A-24", 36.5, 124.0),
    _reg_hierro_fundido("Hierro Fundido ASTM No. 40 (Tabla A-24)", "A-24", 42.5, 140.0),
    _reg_hierro_fundido("Hierro Fundido ASTM No. 50 (Tabla A-24)", "A-24", 52.5, 164.0),
    _reg_hierro_fundido("Hierro Fundido ASTM No. 60 (Tabla A-24)", "A-24", 62.5, 187.5),
]

_POR_NOMBRE: dict[str, dict[str, Any]] = {m["nombre"]: m for m in CATALOGO_MATERIALES}

PRESETS_CONCENTRADORES: dict[str, dict[str, Any]] = {
    "Sin concentrador (Kt = 1.00, Kts = 1.00)": {"kt": 1.0, "kts": 1.0},
    "Chavetero / filete suave (Kt = 1.60, Kts = 1.30)": {"kt": 1.6, "kts": 1.3},
    "Escalón con radio pequeño (Kt = 2.20, Kts = 1.60)": {"kt": 2.2, "kts": 1.6},
    "Agujero transversal en placa/eje (Kt = 3.00, Kts = 1.00)": {"kt": 3.0, "kts": 1.0},
    "Personalizado": {"kt": None, "kts": None},
}


def listar_nombres_materiales(categoria: str | None = None) -> list[str]:
    """Devuelve la lista de nombres de materiales, opcionalmente filtrada por categoría."""
    if categoria is None or categoria == "Todos":
        return [m["nombre"] for m in CATALOGO_MATERIALES]
    return [m["nombre"] for m in CATALOGO_MATERIALES if m["categoria"] == categoria]


def obtener_material(nombre: str, unidades: str = "MPa") -> dict[str, Any]:
    """Devuelve las propiedades de un material del catálogo en 'MPa' o 'ksi'."""
    if unidades not in ("MPa", "ksi"):
        raise ValueError(f"Unidades inválidas '{unidades}'.")
    if nombre not in _POR_NOMBRE:
        raise KeyError(f"Material no encontrado en catálogo: '{nombre}'.")
    mat = _POR_NOMBRE[nombre]
    props = mat[unidades]
    return {
        "nombre": mat["nombre"],
        "categoria": mat["categoria"],
        "tipo_material": mat["tipo_material"],
        "tabla": mat["tabla"],
        "unidades": unidades,
        **props,
    }
