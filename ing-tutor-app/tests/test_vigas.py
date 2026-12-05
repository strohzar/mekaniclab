"""Pruebas unitarias para `core/vigas.py`, gráficos DCL/V-M, extractor y Tutor IA de vigas."""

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

from core.extractor_imagen import normalizar_extraccion, preparar_estado_viga_para_ui  # noqa: E402
from core.tutor_ia import TutorIA  # noqa: E402
from core.vigas import calcular_propiedades_seccion, calcular_viga_singularidad  # noqa: E402
from ui.graficos import (  # noqa: E402
    crear_grafico_dcl_viga,
    crear_grafico_diagramas_v_m,
    crear_grafico_seccion_viga,
)


class TestVigasSingularidad(unittest.TestCase):
    """Validación contra casos clásicos de Beer & Johnston / Shigley y puntos críticos."""

    def test_caso_beer_johnston_apoyada_puntual(self) -> None:
        """Viga L=4m, puntual -20 kN en x=2m, rectangular 100x200 mm, Sy=250 MPa."""
        res = calcular_viga_singularidad(
            longitud=4.0,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 4.0}],
            cargas=[{"tipo": "puntual", "x": 2.0, "valor": -20.0}],
            seccion={"tipo": "rectangular", "b": 100.0, "h": 200.0},
            sy=250.0,
            unidades="MPa",
        )

        apoyos_r = res["reacciones"]["reacciones_apoyos"]
        self.assertAlmostEqual(apoyos_r[0]["ry"], 10.0, places=8)
        self.assertAlmostEqual(apoyos_r[1]["ry"], 10.0, places=8)
        self.assertAlmostEqual(res["extremos_diagramas"]["v_max_abs"], 10.0, places=6)
        self.assertAlmostEqual(res["extremos_diagramas"]["m_max_abs"], 20.0, places=6)

        crit = res["punto_critico"]
        self.assertEqual(crit["categoria_y"], "fibra_extrema")
        self.assertAlmostEqual(abs(crit["sigma_x"]), 30.0, places=5)
        self.assertAlmostEqual(crit["tau_xy"], 0.0, places=6)

        # Cortante en eje neutro = 3/2 * V/A = 1.5 * 10000 / 20000 = 0.75 MPa
        neutro = [c for c in res["candidatos_resumen"] if c["categoria_y"] == "eje_neutro"][0]
        self.assertAlmostEqual(abs(neutro["tau_xy"]), 0.75, places=6)

        falla = res["mohr_2d"]["falla"]
        self.assertIsNotNone(falla)
        self.assertAlmostEqual(falla["von_mises"]["factor_seguridad"], 250.0 / 30.0, places=4)

    def test_caso_shigley_voladizo_distribuida_ksi(self) -> None:
        """Voladizo L=10 ft empotrado en 0, w=-2 kip/ft, rectangular 4x8 in, Sy=36 ksi."""
        res = calcular_viga_singularidad(
            longitud=10.0,
            apoyos=[{"tipo": "empotrado", "x": 0.0}],
            cargas=[{"tipo": "distribuida", "x_inicio": 0.0, "x_fin": 10.0, "valor": -2.0}],
            seccion={"tipo": "rectangular", "b": 4.0, "h": 8.0},
            sy=36.0,
            unidades="ksi",
        )

        emp = res["reacciones"]["reacciones_apoyos"][0]
        self.assertAlmostEqual(emp["ry"], 20.0, places=8)
        self.assertAlmostEqual(emp["m"], 100.0, places=8)
        self.assertAlmostEqual(res["extremos_diagramas"]["m_max_abs"], 100.0, places=6)
        self.assertAlmostEqual(res["diagramas"]["m"][0], -100.0, places=6)
        self.assertAlmostEqual(res["diagramas"]["m"][-1], 0.0, places=6)

        crit = res["punto_critico"]
        # M = -100 kip·ft = -1200 kip·in; I = 4*8^3/12 = 170.6667 in^4; c = 4 in -> 28.125 ksi
        self.assertAlmostEqual(abs(crit["sigma_x"]), 28.125, places=4)
        self.assertAlmostEqual(res["mohr_2d"]["falla"]["von_mises"]["factor_seguridad"], 36.0 / 28.125, places=4)

    def test_perfil_i_corto_critico_en_union_alma_patin(self) -> None:
        """Caso 3: viga corta perfil I donde la unión alma-patín supera a fibra extrema y eje neutro."""
        res = calcular_viga_singularidad(
            longitud=1.0,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 1.0}],
            cargas=[{"tipo": "puntual", "x": 0.5, "valor": -200.0}],
            seccion={"tipo": "perfil_i", "h": 200.0, "b_f": 120.0, "t_f": 15.0, "t_w": 6.0},
            sy=250.0,
            unidades="MPa",
        )

        crit = res["punto_critico"]
        self.assertEqual(crit["categoria_y"], "union_alma_patin")
        self.assertAlmostEqual(abs(crit["y"]), 85.0, places=6)

        por_cat = {c["categoria_y"]: c for c in res["candidatos_resumen"]}
        self.assertGreater(por_cat["union_alma_patin"]["sigma_vm"], por_cat["fibra_extrema"]["sigma_vm"])
        self.assertGreater(por_cat["union_alma_patin"]["sigma_vm"], por_cat["eje_neutro"]["sigma_vm"])

    def test_eje_circular_combinado_flexion_torsion_axial(self) -> None:
        """Caso 4: eje circular macizo d=50 mm bajo flexión + torsión + tracción axial."""
        res = calcular_viga_singularidad(
            longitud=1.0,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 1.0}],
            cargas=[
                {"tipo": "puntual", "x": 0.5, "valor": -10.0},
                {"tipo": "torque", "x": 1.0, "valor": 1.5},
                {"tipo": "axial", "x": 1.0, "valor": 20.0},
            ],
            seccion={"tipo": "circular_maciza", "d": 50.0},
            sy=350.0,
            unidades="MPa",
        )

        crit = res["punto_critico"]
        # M_max = 2.5 kN·m -> flex = 2.5e6 * 25 / (pi*50^4/64) = 203.7183 MPa
        # Axial = 20000 / (pi*25^2) = 10.1859 MPa -> suma en fibra en tracción y = -r -> 213.904 MPa
        # Torsion = 1.5e6 * 25 / (pi*50^4/32) = 61.1155 MPa
        area = math.pi * 50.0**2 / 4.0
        inercia = math.pi * 50.0**4 / 64.0
        j_pol = math.pi * 50.0**4 / 32.0
        sigma_esp = 20e3 / area + 2.5e6 * 25.0 / inercia
        tau_esp = 1.5e6 * 25.0 / j_pol

        self.assertLess(crit["y"], 0.0)
        self.assertAlmostEqual(crit["sigma_x"], sigma_esp, places=3)
        self.assertAlmostEqual(abs(crit["tau_xy"]), tau_esp, places=3)
        self.assertAlmostEqual(res["mohr_2d"]["entradas"]["sigma_x"], crit["sigma_x"], places=6)
        self.assertAlmostEqual(res["mohr_2d"]["entradas"]["tau_xy"], crit["tau_xy"], places=6)

    def test_carga_triangular_momento_voladizo_graficos_y_tutor(self) -> None:
        """Caso 5: carga triangular + momento + voladizo derecho, validaciones, gráficos y Tutor IA."""
        res = calcular_viga_singularidad(
            longitud=5.0,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 4.0}],
            cargas=[
                {"tipo": "distribuida", "x_inicio": 0.0, "x_fin": 4.0, "valor": 0.0, "valor_fin": -12.0},
                {"tipo": "momento", "x": 2.0, "valor": 10.0},
                {"tipo": "puntual", "x": 5.0, "valor": -5.0},
            ],
            seccion={"tipo": "circular_hueca", "d_o": 120.0, "d_i": 80.0},
            sy=280.0,
            unidades="MPa",
        )
        # Equilibrio vertical exacto: R_A + R_B = 0.5*12*4 + 5 = 29 kN
        ap_r = res["reacciones"]["reacciones_apoyos"]
        self.assertAlmostEqual(ap_r[0]["ry"] + ap_r[1]["ry"], 29.0, places=6)
        # Momento en extremo libre derecho debe cerrar a ~0
        self.assertAlmostEqual(res["diagramas"]["m"][-1], 0.0, places=4)

        serializado = json.dumps(res, allow_nan=False)
        self.assertIn("ecuaciones_latex", serializado)

        # Gráficos DCL y diagramas V/M con contraste claro
        fig_dcl = crear_grafico_dcl_viga(
            5.0,
            res["entradas"]["apoyos"],
            res["entradas"]["cargas"],
            reacciones=res["reacciones"],
            unidades="MPa",
            x_crit=res["punto_critico"]["x"],
        )
        fig_vm = crear_grafico_diagramas_v_m(res)
        for fig in (fig_dcl, fig_vm):
            self.assertIsInstance(fig, go.Figure)
            self.assertEqual(fig.layout.font.color, "#0f172a")
            self.assertLess(fig.layout.legend.y, 0.0)

        # Extractor de imagen -> UI viga
        ext = normalizar_extraccion(
            {
                "tipo_problema": "viga_eje",
                "enunciado_resumen": "Viga de 6 m con carga puntual.",
                "unidad_esfuerzo_original": "MPa",
                "confianza": "alta",
                "viga_eje": {
                    "longitud": 6.0,
                    "unidad_longitud": "m",
                    "seccion_tipo": "perfil I",
                    "tipo_apoyo_sugerido": "simplemente_apoyada",
                    "apoyos_x": [0.0, 6.0],
                    "cargas_estructuradas": [
                        {"tipo": "puntual", "valor": -30.0, "x_inicio": 3.0, "x_fin": 3.0}
                    ],
                },
            }
        )
        estado_vig = preparar_estado_viga_para_ui(ext)
        self.assertEqual(estado_vig["seccion_tipo"], "perfil_i")
        self.assertEqual(estado_vig["longitud"], 6.0)
        self.assertEqual(estado_vig["cargas"][0]["valor"], -30.0)

        # Tutor IA explicar_viga con mock
        llamadas: list[dict] = []

        def _fake_gen(*, model: str, contents, config):
            llamadas.append({"model": model, "contents": contents})
            return SimpleNamespace(text="El diagrama M(x) alcanza su pico donde V(x)=0.")

        tutor = TutorIA(cliente=SimpleNamespace(models=SimpleNamespace(generate_content=_fake_gen)))
        texto = tutor.explicar_viga(res)
        self.assertIn("M(x)", texto)
        self.assertEqual(llamadas[0]["model"], "gemini-4-hydrogen")
        self.assertIn("ecuaciones_latex", llamadas[0]["contents"])

        # Validaciones de errores
        with self.assertRaises(ValueError):
            calcular_propiedades_seccion({"tipo": "circular_hueca", "d_o": 50.0, "d_i": 60.0})
        with self.assertRaises(ValueError):
            calcular_propiedades_seccion({"tipo": "perfil_i", "h": 20.0, "b_f": 40.0, "t_f": 10.0, "t_w": 5.0})
        with self.assertRaises(ValueError):
            calcular_viga_singularidad(
                4.0,
                [{"tipo": "pasador", "x": 0.0}],  # solo 1 apoyo no empotrado -> inestable
                [],
                {"tipo": "rectangular", "b": 100.0, "h": 200.0},
            )
        with self.assertRaises(ValueError):
            calcular_viga_singularidad(
                4.0,
                [{"tipo": "empotrado", "x": 0.0}, {"tipo": "rodillo", "x": 4.0}],  # hiperestática
                [],
                {"tipo": "rectangular", "b": 100.0, "h": 200.0},
            )

    def test_perfil_t_asimetrico_y_grafico_seccion(self) -> None:
        """Valida Perfil T (EN en alma y EN en patín), extractor 'perfil t' y gráfico 2D."""
        # Caso 1: EN en el alma: h=180, b_f=140, t_f=20, t_w=16
        # alma: 16*160 = 2560, y_w = 80; patin: 140*20 = 2800, y_f = 170
        # A = 5360; y_bar = (2560*80 + 2800*170)/5360 = 680800/5360 = 127.014925 mm
        props = calcular_propiedades_seccion(
            {"tipo": "perfil_t", "h": 180.0, "b_f": 140.0, "t_f": 20.0, "t_w": 16.0}
        )
        area_esp = 16.0 * 160.0 + 140.0 * 20.0
        y_bar_esp = (2560.0 * 80.0 + 2800.0 * 170.0) / area_esp
        i_esp = (
            16.0 * (160.0**3) / 12.0 + 2560.0 * ((y_bar_esp - 80.0) ** 2)
            + 140.0 * (20.0**3) / 12.0 + 2800.0 * ((170.0 - y_bar_esp) ** 2)
        )
        self.assertAlmostEqual(props["area"], area_esp, places=9)
        self.assertAlmostEqual(props["y_bar"], y_bar_esp, places=9)
        self.assertAlmostEqual(props["y_sup"], 180.0 - y_bar_esp, places=9)
        self.assertAlmostEqual(props["y_inf"], -y_bar_esp, places=9)
        self.assertAlmostEqual(props["inercia"], i_esp, places=6)

        res_t = calcular_viga_singularidad(
            longitud=4.0,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 4.0}],
            cargas=[{"tipo": "puntual", "x": 2.0, "valor": -30.0}],
            seccion={"tipo": "perfil_t", "h": 180.0, "b_f": 140.0, "t_f": 20.0, "t_w": 16.0},
            sy=250.0,
            unidades="MPa",
        )
        # Momento maximo M = +30 kN*m = 30e6 N*mm -> fibra inferior (y_inf = -y_bar) tiene mayor magnitud (tracción)
        crit = res_t["punto_critico"]
        self.assertEqual(crit["categoria_y"], "fibra_inferior")
        sigma_inf_esp = -(30.0e6 * (-y_bar_esp)) / i_esp
        self.assertAlmostEqual(crit["sigma_x"], sigma_inf_esp, places=5)

        # Caso 2: EN dentro del patín: patín ancho y grueso, alma corta (h=100, b_f=200, t_f=40, t_w=20)
        # a_f=8000 (y=80), a_w=1200 (y=30) -> y_bar = 73.478 mm > h_w = 60 mm
        props_f = calcular_propiedades_seccion(
            {"tipo": "perfil_t", "h": 100.0, "b_f": 200.0, "t_f": 40.0, "t_w": 20.0}
        )
        q_n_esp = 0.5 * 200.0 * ((100.0 - props_f["y_bar"]) ** 2)
        cand_en = [c for c in props_f["candidatos_y"] if c["categoria"] == "eje_neutro"][0]
        self.assertAlmostEqual(cand_en["q"], q_n_esp, places=6)
        self.assertAlmostEqual(cand_en["t"], 200.0, places=6)

        # Gráfico de sección transversal para Perfil T
        fig_sec = crear_grafico_seccion_viga(res_t)
        self.assertIsInstance(fig_sec, go.Figure)
        self.assertEqual(fig_sec.layout.font.color, "#0f172a")
        self.assertLess(fig_sec.layout.legend.y, 0.0)

        # Extractor reconoce "perfil T" y lo separa de "perfil I"
        ext_t = normalizar_extraccion(
            {
                "tipo_problema": "viga_eje",
                "enunciado_resumen": "Viga T con carga puntual.",
                "unidad_esfuerzo_original": "MPa",
                "confianza": "alta",
                "viga_eje": {"longitud": 4.0, "seccion_tipo": "perfil T"},
            }
        )
        self.assertEqual(preparar_estado_viga_para_ui(ext_t)["seccion_tipo"], "perfil_t")

        with self.assertRaises(ValueError):
            calcular_propiedades_seccion({"tipo": "perfil_t", "h": 20.0, "b_f": 50.0, "t_f": 20.0, "t_w": 10.0})

    def test_eje_con_poleas_correa_y_engrane_y_grafico_dcl(self) -> None:
        """Valida conversión de poleas/engranes en vigas/ejes, equilibrio de torque y DCL visual."""
        poleas = [
            {
                "etiqueta": "Polea C",
                "modo": "correa",
                "x": 0.4,
                "diametro": 200.0,  # r = 0.10 m
                "t1": 6.0,
                "t2": 2.0,
                "direccion_fuerza": "-y",
                "sentido_torque": 1,
            },
            {
                "etiqueta": "Engrane D",
                "modo": "engrane",
                "x": 0.9,
                "diametro": 300.0,  # r = 0.15 m
                "fuerza_tangencial": 4.0,
                "angulo_presion_deg": 0.0,
                "direccion_fuerza": "-y",
                "sentido_torque": -1,
            },
        ]
        res = calcular_viga_singularidad(
            longitud=1.2,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 1.2}],
            cargas=[],
            seccion={"tipo": "circular_maciza", "d": 50.0},
            sy=320.0,
            unidades="MPa",
            poleas=poleas,
        )
        # Polea C: Fy = -(6+2) = -8 kN, T = +(6-2)*0.10 = +0.40 kN·m
        # Engrane D (phi=0): Fy = -4 kN, T = -4*0.15 = -0.60 kN·m
        self.assertEqual(len(res["poleas"]), 2)
        self.assertAlmostEqual(res["poleas"][0]["f_y"], -8.0, places=6)
        self.assertAlmostEqual(res["poleas"][0]["torque"], 0.40, places=6)
        self.assertAlmostEqual(res["poleas"][1]["f_y"], -4.0, places=6)
        self.assertAlmostEqual(res["poleas"][1]["torque"], -0.60, places=6)
        # Suma de torques externos = +0.40 - 0.60 = -0.20 -> reacción torsional = +0.20 kN·m
        self.assertAlmostEqual(res["reacciones"]["t_reac"], 0.20, places=6)
        # Reacciones verticales: R_B * 1.2 - 8*0.4 - 4*0.9 = 0 -> R_B = 6.8/1.2 = 5.6667 kN, R_A = 6.3333 kN
        reacs = res["reacciones"]["reacciones_apoyos"]
        self.assertAlmostEqual(reacs[0]["ry"], 12.0 - (6.8 / 1.2), places=5)
        self.assertAlmostEqual(reacs[1]["ry"], 6.8 / 1.2, places=5)
        self.assertGreater(res["punto_critico"]["sigma_vm"], 0.0)

        fig_dcl = crear_grafico_dcl_viga(
            longitud=1.2,
            apoyos=[{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 1.2}],
            cargas=res["entradas"]["cargas"],
            reacciones=res["reacciones"],
            unidades="MPa",
            x_crit=res["punto_critico"]["x"],
            poleas=res["poleas"],
        )
        self.assertIsInstance(fig_dcl, go.Figure)
        self.assertTrue(any(tr.name == "Polea / Engrane" for tr in fig_dcl.data))


if __name__ == "__main__":
    unittest.main()
