"""Pruebas unitarias para `core/cilindros.py`, gráfico radial y Tutor IA de cilindros."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import plotly.graph_objects as go

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.cilindros import calcular_cilindro_presion, evaluar_radio_recipiente  # noqa: E402
from core.tutor_ia import TutorIA  # noqa: E402
from ui.graficos import crear_grafico_distribucion_cilindro  # noqa: E402
from ui.selector_visual import crear_esquema_recipiente_acotado  # noqa: E402


class TestCilindrosPresion(unittest.TestCase):
    """Validación contra casos clásicos de Beer & Johnston / Shigley y verificaciones 3D."""

    def test_caso_beer_johnston_pared_delgada(self) -> None:
        """Pared delgada (r_i/t = 20 >= 10): r_i=200 mm, t=10 mm, p_i=4 MPa, Sy=250 MPa."""
        res = calcular_cilindro_presion(
            r_i=200.0,
            espesor=10.0,
            p_i=4.0,
            p_o=0.0,
            extremos_cerrados=True,
            sy=250.0,
            unidades="MPa",
        )

        self.assertEqual(res["clasificacion"]["teoria_recomendada"], "pared_delgada")
        self.assertEqual(res["clasificacion"]["teoria_aplicada"], "pared_delgada")
        self.assertAlmostEqual(res["clasificacion"]["relacion_r_t"], 20.0, places=9)
        self.assertEqual(res["clasificacion"]["advertencias"], [])

        crit = res["punto_critico"]
        self.assertAlmostEqual(crit["sigma_theta"], 80.0, places=9)
        self.assertAlmostEqual(crit["sigma_z"], 40.0, places=9)
        self.assertAlmostEqual(crit["sigma_r"], 0.0, places=9)
        self.assertAlmostEqual(crit["tau_theta_z"], 0.0, places=9)

        vm_esp = 40.0 * math.sqrt(3.0)
        self.assertAlmostEqual(crit["sigma_vm_3d"], vm_esp, places=6)
        self.assertAlmostEqual(crit["sigma_tresca_3d"], 80.0, places=9)

        falla = res["falla_3d"]
        self.assertIsNotNone(falla)
        self.assertAlmostEqual(falla["von_mises"]["factor_seguridad"], 250.0 / vm_esp, places=6)
        self.assertAlmostEqual(falla["tresca"]["factor_seguridad"], 3.125, places=9)
        self.assertEqual(falla["von_mises"]["estado"], "SEGURO")

        # Coincide con Mohr 2D en plano tangente (θ, z)
        self.assertAlmostEqual(res["mohr_2d"]["principales"]["sigma_1"], 80.0, places=9)
        self.assertAlmostEqual(res["mohr_2d"]["principales"]["sigma_2"], 40.0, places=9)

    def test_caso_shigley_lame_pared_gruesa_ksi(self) -> None:
        """Lamé (r_i=4 in, r_o=6 in, p_i=10 ksi, cerrados, Sy=42 ksi): punto crítico en r_i."""
        res = calcular_cilindro_presion(
            r_i=4.0,
            r_o=6.0,
            p_i=10.0,
            p_o=0.0,
            extremos_cerrados=True,
            sy=42.0,
            unidades="ksi",
        )

        self.assertEqual(res["clasificacion"]["teoria_recomendada"], "pared_gruesa")
        self.assertEqual(res["clasificacion"]["teoria_aplicada"], "pared_gruesa")
        self.assertAlmostEqual(res["entradas"]["espesor"], 2.0, places=9)

        p_int = res["punto_interno"]
        p_ext = res["punto_externo"]
        self.assertAlmostEqual(p_int["sigma_theta"], 26.0, places=9)
        self.assertAlmostEqual(p_int["sigma_r"], -10.0, places=9)
        self.assertAlmostEqual(p_int["sigma_z"], 8.0, places=9)

        self.assertAlmostEqual(p_ext["sigma_theta"], 16.0, places=9)
        self.assertAlmostEqual(p_ext["sigma_r"], 0.0, places=9)
        self.assertAlmostEqual(p_ext["sigma_z"], 8.0, places=9)

        crit = res["punto_critico"]
        self.assertEqual(crit["ubicacion"], "pared_interna")
        self.assertAlmostEqual(crit["r"], 4.0, places=9)
        self.assertAlmostEqual(crit["sigma_tresca_3d"], 36.0, places=9)
        self.assertAlmostEqual(crit["sigma_vm_3d"], 18.0 * math.sqrt(3.0), places=6)

        # Converge a Mohr 2D en plano (θ, r) con σ1=26, σ2=-10
        self.assertEqual(crit["plano_mohr"], "plano_theta_r")
        self.assertAlmostEqual(res["mohr_2d"]["principales"]["sigma_1"], 26.0, places=9)
        self.assertAlmostEqual(res["mohr_2d"]["principales"]["sigma_2"], -10.0, places=9)

    def test_lame_presion_interna_y_externa_e_invariante_suma(self) -> None:
        """Con p_i y p_o y extremos abiertos, σ_θ(r) + σ_r(r) = 2*C1 es constante en el espesor."""
        res = calcular_cilindro_presion(
            r_i=30.0,
            r_o=60.0,
            p_i=20.0,
            p_o=50.0,
            extremos_cerrados=False,
            unidades="MPa",
        )
        c1 = res["geometria"]["lame_c1"]
        dist = res["distribucion"]
        for st, sr, sz in zip(dist["sigma_theta"], dist["sigma_r"], dist["sigma_z"]):
            self.assertAlmostEqual(st + sr, 2.0 * c1, places=8)
            self.assertAlmostEqual(sz, 0.0, places=9)

    def test_combinado_con_torsion_desplaza_critico_a_pared_externa(self) -> None:
        """Cuando la torsión domina sobre la presión, el esfuerzo máximo pasa a r_o."""
        res = calcular_cilindro_presion(
            r_i=50.0,
            espesor=10.0,
            p_i=1.0,
            p_o=0.0,
            extremos_cerrados=True,
            carga_axial=80.0,
            torque=15000.0,
            sy=300.0,
            unidades="MPa",
        )
        crit = res["punto_critico"]
        self.assertEqual(crit["ubicacion"], "pared_externa")
        self.assertAlmostEqual(crit["r"], 60.0, places=9)
        self.assertEqual(crit["plano_mohr"], "plano_theta_z")
        self.assertAlmostEqual(res["mohr_2d"]["entradas"]["tau_xy"], crit["tau_theta_z"], places=9)

        # JSON serializable sin NaN
        serializado = json.dumps(res, allow_nan=False)
        self.assertIn("punto_critico", serializado)

    def test_validaciones_advertencia_grafico_y_tutor_ia(self) -> None:
        forzado = calcular_cilindro_presion(
            r_i=40.0,
            espesor=10.0,
            p_i=10.0,
            modo_teoria="pared_delgada",
        )
        self.assertEqual(forzado["clasificacion"]["teoria_aplicada"], "pared_delgada")
        self.assertEqual(len(forzado["clasificacion"]["advertencias"]), 1)

        with self.assertRaises(ValueError):
            calcular_cilindro_presion(r_i=0.0, espesor=5.0, p_i=10.0)
        with self.assertRaises(ValueError):
            calcular_cilindro_presion(r_i=50.0, r_o=40.0, p_i=10.0)
        with self.assertRaises(ValueError):
            calcular_cilindro_presion(r_i=50.0, r_o=70.0, espesor=10.0, p_i=10.0)
        with self.assertRaises(ValueError):
            calcular_cilindro_presion(r_i=50.0, espesor=10.0, p_i=-5.0)
        with self.assertRaises(ValueError):
            calcular_cilindro_presion(r_i=50.0, espesor=10.0, p_i=10.0, sy=0.0)

        fig = crear_grafico_distribucion_cilindro(forzado)
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(fig.layout.font.color, "#0f172a")
        self.assertEqual(fig.layout.xaxis.tickfont.color, "#0f172a")
        self.assertLess(fig.layout.legend.y, 0.0)

        llamadas: list[dict] = []

        def _fake_gen(*, model: str, contents, config):
            llamadas.append({"model": model, "contents": contents})
            return SimpleNamespace(text="En Lamé la pared interna r_i soporta el mayor σ_θ.")

        cliente_falso = SimpleNamespace(models=SimpleNamespace(generate_content=_fake_gen))
        tutor = TutorIA(cliente=cliente_falso)
        texto = tutor.explicar_cilindro(forzado)
        self.assertIn("Lamé", texto)
        self.assertEqual(llamadas[0]["model"], "gemini-4-hydrogen")
        self.assertIn('"teoria_aplicada": "pared_delgada"', llamadas[0]["contents"])

    def test_esfera_pared_delgada_y_lame_pared_gruesa(self) -> None:
        """Valida esfera de pared delgada (σ=pr/2t) y esfera Lamé de pared gruesa (r³)."""
        res_delgada = calcular_cilindro_presion(
            r_i=500.0,
            espesor=10.0,
            p_i=2.4,
            p_o=0.0,
            sy=250.0,
            unidades="MPa",
            geometria="esfera",
        )
        self.assertEqual(res_delgada["entradas"]["geometria"], "esfera")
        self.assertEqual(res_delgada["clasificacion"]["teoria_aplicada"], "pared_delgada")
        crit_d = res_delgada["punto_critico"]
        # sigma_theta = sigma_phi = p_i * r_i / (2 * t) = 2.4 * 500 / 20 = 60 MPa
        self.assertAlmostEqual(crit_d["sigma_theta"], 60.0, places=9)
        self.assertAlmostEqual(crit_d["sigma_phi"], 60.0, places=9)
        self.assertAlmostEqual(crit_d["sigma_r"], 0.0, places=9)
        # Principales (60, 60, 0) -> VM = 60, Tresca = 60
        self.assertAlmostEqual(crit_d["sigma_vm_3d"], 60.0, places=9)
        self.assertAlmostEqual(crit_d["sigma_tresca_3d"], 60.0, places=9)
        self.assertEqual(crit_d["plano_mohr"], "plano_theta_phi")

        # Esfera de pared gruesa (Lamé): ri=4, ro=6, pi=12, po=2 ksi
        ri, ro, pi, po = 4.0, 6.0, 12.0, 2.0
        res_gruesa = calcular_cilindro_presion(
            r_i=ri,
            r_o=ro,
            p_i=pi,
            p_o=po,
            carga_axial=5.0,  # Debe advertir e ignorar en esfera
            unidades="ksi",
            geometria="esfera",
        )
        self.assertEqual(res_gruesa["clasificacion"]["teoria_aplicada"], "pared_gruesa")
        self.assertTrue(any("esféricos" in a for a in res_gruesa["clasificacion"]["advertencias"]))
        p_int = res_gruesa["punto_interno"]
        p_ext = res_gruesa["punto_externo"]
        self.assertAlmostEqual(p_int["sigma_r"], -pi, places=9)
        self.assertAlmostEqual(p_ext["sigma_r"], -po, places=9)

        # Invariante esférico de Lamé: sigma_r + 2*sigma_theta = 3*C1 constante en todo r
        denom = ro**3 - ri**3
        c1_esp = (pi * (ri**3) - po * (ro**3)) / denom
        c2_esp = ((pi - po) * (ri**3) * (ro**3)) / denom
        self.assertAlmostEqual(p_int["sigma_theta"], c1_esp + 0.5 * c2_esp / (ri**3), places=9)
        self.assertAlmostEqual(p_ext["sigma_theta"], c1_esp + 0.5 * c2_esp / (ro**3), places=9)
        self.assertAlmostEqual(p_int["sigma_r"] + 2.0 * p_int["sigma_theta"], 3.0 * c1_esp, places=9)
        self.assertAlmostEqual(p_ext["sigma_r"] + 2.0 * p_ext["sigma_theta"], 3.0 * c1_esp, places=9)

        fig_esf = crear_grafico_distribucion_cilindro(res_gruesa)
        self.assertIn("Esfera", fig_esf.layout.title.text)
        self.assertEqual(fig_esf.layout.font.color, "#0f172a")
        self.assertLess(fig_esf.layout.legend.y, 0.0)

    def test_evaluar_radio_recipiente_arbitrario_y_fragil(self) -> None:
        """Valida inspección libre en r_i, r_medio, r_o, material frágil con Kt/Kts y plano acotado."""
        res_cil = calcular_cilindro_presion(
            r_i=4.0,
            espesor=2.0,
            p_i=10.0,
            p_o=0.0,
            torque=25.0,
            sy=None,
            unidades="ksi",
            geometria="cilindro",
            sut=31.0,
            suc=109.0,
            tipo_material="fragil",
            kt=1.5,
            kts=1.2,
        )
        ev_int = evaluar_radio_recipiente(res_cil, 4.0)
        ev_mid = evaluar_radio_recipiente(res_cil, 5.0)
        ev_ext = evaluar_radio_recipiente(res_cil, 6.0)

        self.assertAlmostEqual(ev_int["punto"]["sigma_r"], -10.0, places=9)
        self.assertAlmostEqual(ev_ext["punto"]["sigma_r"], 0.0, places=9)
        self.assertGreater(ev_int["punto"]["sigma_theta"], ev_mid["punto"]["sigma_theta"])
        self.assertGreater(ev_mid["punto"]["sigma_theta"], ev_ext["punto"]["sigma_theta"])
        self.assertGreater(ev_ext["punto"]["tau_theta_z"], ev_int["punto"]["tau_theta_z"])

        self.assertTrue(ev_mid["mohr_2d"]["entradas"]["concentrador_activo"])
        self.assertIsNotNone(ev_mid["mohr_2d"]["falla"]["mohr_modificado"])
        self.assertIsNone(ev_mid["falla_3d"])
        self.assertEqual(
            ev_int["es_critico"] or ev_ext["es_critico"],
            True,
        )

        with self.assertRaises(ValueError):
            evaluar_radio_recipiente(res_cil, 3.5)
        with self.assertRaises(ValueError):
            evaluar_radio_recipiente(res_cil, 6.5)

        fig_plano = crear_esquema_recipiente_acotado(
            geometria="cilindro",
            r_i=4.0,
            espesor=2.0,
            p_i=10.0,
            p_o=0.0,
            u_len="in",
            u_esf="ksi",
            r_crit=res_cil["punto_critico"]["r"],
            r_eval=5.0,
        )
        self.assertIsInstance(fig_plano, go.Figure)
        self.assertEqual(fig_plano.layout.font.color, "#0f172a")
        self.assertLess(fig_plano.layout.legend.y, 0.0)


if __name__ == "__main__":
    unittest.main()
