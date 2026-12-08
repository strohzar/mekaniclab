"""Pruebas de humo para `ui/graficos.py`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import plotly.graph_objects as go

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.mohr import calcular_mohr_2d  # noqa: E402
from ui.graficos import (  # noqa: E402
    crear_esquema_elemento_plano_editable,
    crear_grafico_circulo_mohr,
    crear_grafico_concentrador_chaflan,
    crear_grafico_elemento_diferencial,
    crear_grafico_envolvente_falla,
)


class TestGraficosMohr(unittest.TestCase):
    """Verifica generación válida de figuras Plotly sin excepciones."""

    def test_graficos_caso_beer_johnston(self) -> None:
        res = calcular_mohr_2d(50.0, -10.0, 40.0, theta_deg=30.0, sy=250.0, unidades="MPa")
        fig_mohr = crear_grafico_circulo_mohr(res)
        fig_elem = crear_grafico_elemento_diferencial(res)
        fig_env = crear_grafico_envolvente_falla(res)

        self.assertIsInstance(fig_mohr, go.Figure)
        self.assertIsInstance(fig_elem, go.Figure)
        self.assertIsInstance(fig_env, go.Figure)
        self.assertGreaterEqual(len(fig_mohr.data), 5)
        self.assertGreaterEqual(len(fig_elem.data), 3)
        self.assertGreaterEqual(len(fig_env.data), 4)

        for fig in (fig_mohr, fig_elem, fig_env):
            self.assertEqual(fig.layout.font.color, "#0f172a")
            self.assertEqual(fig.layout.legend.font.color, "#0f172a")
            self.assertEqual(fig.layout.xaxis.tickfont.color, "#0f172a")
            self.assertEqual(fig.layout.yaxis.tickfont.color, "#0f172a")

        self.assertLess(fig_mohr.layout.legend.y, 0.0)
        self.assertLess(fig_env.layout.legend.y, 0.0)

    def test_graficos_shigley_con_circulos_3d_y_sin_sy(self) -> None:
        res = calcular_mohr_2d(12.0, 6.0, 4.0, theta_deg=0.0, sy=None, unidades="ksi")
        fig_mohr = crear_grafico_circulo_mohr(res)
        fig_elem = crear_grafico_elemento_diferencial(res)
        fig_env = crear_grafico_envolvente_falla(res)

        self.assertIsInstance(fig_mohr, go.Figure)
        self.assertIsInstance(fig_elem, go.Figure)
        self.assertIsNone(fig_env)
        nombres = [traza.name for traza in fig_mohr.data]
        self.assertIn("Círculos 3D (σ₃ = 0)", nombres)

    def test_graficos_hidrostatico_y_sin_carga(self) -> None:
        hidro = calcular_mohr_2d(80.0, 80.0, 0.0, theta_deg=25.0, sy=250.0, unidades="MPa")
        self.assertIsInstance(crear_grafico_circulo_mohr(hidro), go.Figure)
        self.assertIsInstance(crear_grafico_elemento_diferencial(hidro), go.Figure)
        self.assertIsInstance(crear_grafico_envolvente_falla(hidro), go.Figure)

        sin_carga = calcular_mohr_2d(0.0, 0.0, 0.0, theta_deg=0.0, sy=250.0, unidades="MPa")
        self.assertIsInstance(crear_grafico_circulo_mohr(sin_carga), go.Figure)
        self.assertIsInstance(crear_grafico_elemento_diferencial(sin_carga), go.Figure)
        self.assertIsInstance(crear_grafico_envolvente_falla(sin_carga), go.Figure)

    def test_esquema_elemento_plano_editable(self) -> None:
        fig_mixto = crear_esquema_elemento_plano_editable(50.0, -25.0, 30.0, unidad="ksi", theta_deg=22.5)
        self.assertIsInstance(fig_mixto, go.Figure)
        self.assertEqual(fig_mixto.layout.font.color, "#0f172a")
        self.assertEqual(fig_mixto.layout.xaxis.constrain, "domain")
        self.assertEqual(fig_mixto.layout.yaxis.constrain, "domain")
        self.assertLess(fig_mixto.layout.legend.y, 0.0)

        fig_cero = crear_esquema_elemento_plano_editable(0.0, 0.0, 0.0, unidad="MPa", theta_deg=0.0)
        self.assertIsInstance(fig_cero, go.Figure)
        self.assertTrue(any("Sin esfuerzos aplicados" in (a.text or "") for a in fig_cero.layout.annotations))

    def test_grafico_concentrador_chaflan(self) -> None:
        fig_kt = crear_grafico_concentrador_chaflan(kt=1.8)
        self.assertIsInstance(fig_kt, go.Figure)
        self.assertEqual(fig_kt.layout.font.color, "#0f172a")
        self.assertEqual(fig_kt.layout.xaxis.constrain, "domain")
        self.assertEqual(fig_kt.layout.yaxis.constrain, "domain")
        self.assertLess(fig_kt.layout.legend.y, 0.0)


if __name__ == "__main__":
    unittest.main()
