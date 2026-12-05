"""Pruebas unitarias para la serialización e importación portátil `.json` de modelos."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.modelos_json import (  # noqa: E402
    MODULOS_MODELO_VALIDOS,
    VERSION_MODELO_JSON,
    cargar_modelo_json,
    serializar_modelo_json,
)


class TestModelosJson(unittest.TestCase):
    """Valida ida y vuelta (round-trip) y rechazo de archivos corruptos/incompatibles."""

    def test_roundtrip_todos_los_modulos(self) -> None:
        ejemplos = {
            "mohr_2d": {"unidades": "MPa", "sigma_x": 50.0, "sigma_y": -10.0, "tau_xy": 40.0},
            "recipiente_presion": {"cil_geometria": "esfera", "cil_ri": 500.0, "cil_espesor": 10.0},
            "viga_eje": {
                "vig_sec_tipo": "perfil_t",
                "vig_cargas_tabla": [{"tipo": "puntual", "valor": -30.0, "x_inicio": 2.0, "x_fin": 2.0}],
            },
            "combinado_3d": {
                "c3d_eje_corte": "+y",
                "c3d_cargas": [{"modo": "direccion", "magnitud": 2.8, "punto_aplicacion": [6, 12, 0], "punto_destino": [6, 0, -5]}],
            },
        }
        for modulo in MODULOS_MODELO_VALIDOS:
            raw = serializar_modelo_json(modulo, ejemplos[modulo], nombre=f"caso_{modulo}")
            cargado = cargar_modelo_json(raw.encode("utf-8"), modulo_esperado=modulo)
            self.assertEqual(cargado["version"], VERSION_MODELO_JSON)
            self.assertEqual(cargado["modulo"], modulo)
            self.assertEqual(cargado["nombre"], f"caso_{modulo}")
            self.assertEqual(cargado["parametros"], ejemplos[modulo])

    def test_validaciones_modulo_erroneo_y_corrupto(self) -> None:
        raw = serializar_modelo_json("mohr_2d", {"sigma_x": 10.0})
        with self.assertRaises(ValueError):
            cargar_modelo_json(raw, modulo_esperado="viga_eje")
        with self.assertRaises(ValueError):
            cargar_modelo_json("{json roto", modulo_esperado="mohr_2d")
        with self.assertRaises(ValueError):
            cargar_modelo_json(json.dumps({"version": 99, "modulo": "mohr_2d", "parametros": {}}))
        with self.assertRaises(ValueError):
            cargar_modelo_json(b"\xff\xfe\xfd")
        with self.assertRaises(ValueError):
            serializar_modelo_json("mohr_2d", {"sigma_x": math.nan})
        with self.assertRaises(ValueError):
            serializar_modelo_json("modulo_inexistente", {})


if __name__ == "__main__":
    unittest.main()
