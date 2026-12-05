"""Pruebas unitarias para `core/unidades.py`."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.unidades import (  # noqa: E402
    convertir_carga_distribuida,
    convertir_esfuerzo,
    convertir_fuerza,
    convertir_longitud,
    convertir_momento,
    unidades_canonicas_modulo,
)


class TestUnidades(unittest.TestCase):
    """Valida exactitud de factores NIST/SI y manejo de errores."""

    def test_conversiones_longitud(self) -> None:
        self.assertAlmostEqual(convertir_longitud(1.0, "ft", "in"), 12.0, places=9)
        self.assertAlmostEqual(convertir_longitud(100.0, "cm", "m"), 1.0, places=9)
        self.assertAlmostEqual(convertir_longitud(25.4, "mm", "in"), 1.0, places=9)
        self.assertAlmostEqual(convertir_longitud(1.0, "m", "mm"), 1000.0, places=9)
        self.assertAlmostEqual(convertir_longitud(10.0, "ft", "m"), 3.048, places=9)

    def test_conversiones_esfuerzo(self) -> None:
        self.assertAlmostEqual(convertir_esfuerzo(1000.0, "psi", "ksi"), 1.0, places=9)
        self.assertAlmostEqual(convertir_esfuerzo(1.0, "ksi", "MPa"), 6.894757293168, places=9)
        self.assertAlmostEqual(convertir_esfuerzo(10.0, "bar", "MPa"), 1.0, places=9)
        self.assertAlmostEqual(convertir_esfuerzo(1.0, "GPa", "kPa"), 1_000_000.0, places=6)

    def test_conversiones_fuerza_distribuida_y_momento(self) -> None:
        self.assertAlmostEqual(convertir_fuerza(1.0, "kip", "lbf"), 1000.0, places=9)
        self.assertAlmostEqual(convertir_fuerza(1000.0, "N", "kN"), 1.0, places=9)
        self.assertAlmostEqual(convertir_fuerza(1.0, "kgf", "N"), 9.80665, places=6)

        self.assertAlmostEqual(convertir_carga_distribuida(1.0, "N/mm", "kN/m"), 1.0, places=9)
        self.assertAlmostEqual(convertir_carga_distribuida(1200.0, "lbf/ft", "kip/in"), 0.1, places=9)

        self.assertAlmostEqual(convertir_momento(1.0, "kN·m", "N·m"), 1000.0, places=9)
        self.assertAlmostEqual(convertir_momento(12_000.0, "lbf·in", "kip·ft"), 1.0, places=9)
        self.assertAlmostEqual(convertir_momento(1.0, "kgf·m", "N·m"), 9.80665, places=6)

    def test_mapa_canonico_y_errores(self) -> None:
        self.assertEqual(
            unidades_canonicas_modulo("viga_eje", "ksi"),
            {
                "longitud_viga": "ft",
                "longitud_sec": "in",
                "esfuerzo": "ksi",
                "fuerza": "kip",
                "distribuida": "kip/ft",
                "momento": "kip·ft",
            },
        )
        with self.assertRaises(ValueError):
            convertir_longitud(1.0, "km", "m")
        with self.assertRaises(ValueError):
            convertir_esfuerzo(math.nan, "MPa", "ksi")
        with self.assertRaises(ValueError):
            unidades_canonicas_modulo("otro", "MPa")


if __name__ == "__main__":
    unittest.main()
