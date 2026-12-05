"""Pruebas unitarias para `core/combinados_3d.py` y regresiones de sección en Vigas."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.combinados_3d import (  # noqa: E402
    analizar_pieza_3d,
    calcular_combinados_3d,
    construir_geometria_tramos_3d,
    generar_candidatos_seccion_3d,
    obtener_base_desde_vector,
    obtener_base_local,
)
from core.extractor_imagen import (  # noqa: E402
    normalizar_extraccion,
    preparar_estado_combinado_3d_para_ui,
    preparar_estado_viga_para_ui,
)
from core.tutor_ia import MODELO_POR_DEFECTO, TutorIA  # noqa: E402
from ui.graficos_3d import crear_grafico_esquema_3d, crear_grafico_seccion_3d  # noqa: E402
from ui.selector_visual import crear_vista_previa_pieza_3d  # noqa: E402


class _RespuestaFalsa:
    def __init__(self, text: str) -> None:
        self.text = text


class _ModelsFalso:
    def __init__(self, respuesta: str) -> None:
        self.respuesta = respuesta
        self.llamadas: list[tuple[str, object]] = []

    def generate_content(self, *, model: str, contents: object, config: object = None) -> _RespuestaFalsa:
        self.llamadas.append((model, contents))
        return _RespuestaFalsa(self.respuesta)


class _ClienteFalso:
    def __init__(self, respuesta: str) -> None:
        self.models = _ModelsFalso(respuesta)


class TestCombinados3D(unittest.TestCase):
    """Validación contra Beer & Johnston P8.73, sección rectangular y validaciones."""

    def test_beer_johnston_p8_73_punto_h_y_punto_k(self) -> None:
        """Beer & Johnston P8.73: D=2.4 in, F=2.8 kips de D(6,12,0) a E(6,0,-5), corte en y=4."""
        cargas = [
            {
                "etiqueta": "Fuerza F (D -> E)",
                "modo": "direccion",
                "magnitud": 2.8,
                "punto_aplicacion": [6.0, 12.0, 0.0],
                "punto_destino": [6.0, 0.0, -5.0],
            }
        ]
        res_h = calcular_combinados_3d(
            eje_corte="+y",
            origen_corte=(0.0, 4.0, 0.0),
            seccion={"tipo": "circular_maciza", "d": 2.4},
            cargas=cargas,
            punto_h={"angulo_deg": 0.0, "etiqueta": "Punto H (+z)"},
            sy=36.0,
            unidades="ksi",
        )

        # Fuerzas y momentos resultantes en el centroide del corte O(0, 4, 0)
        rc = res_h["resultantes_corte"]
        self.assertAlmostEqual(rc["fuerza_global"][0], 0.0, places=9)
        self.assertAlmostEqual(rc["fuerza_global"][1], -33.6 / 13.0, places=6)
        self.assertAlmostEqual(rc["fuerza_global"][2], -14.0 / 13.0, places=6)
        self.assertAlmostEqual(rc["momento_global"][0], -112.0 / 13.0, places=6)
        self.assertAlmostEqual(rc["momento_global"][1], 84.0 / 13.0, places=6)
        self.assertAlmostEqual(rc["momento_global"][2], -201.6 / 13.0, places=6)

        # Esfuerzos exactos en el punto H (z = +1.2 in, x = 0)
        area = math.pi * 1.2**2
        inercia = math.pi * 2.4**4 / 64.0
        j_pol = math.pi * 2.4**4 / 32.0
        sigma_ax_esp = (-33.6 / 13.0) / area
        sigma_flex_esp = (112.0 / 13.0) * 1.2 / inercia
        sigma_tot_esp = sigma_ax_esp + sigma_flex_esp
        tau_tors_esp = (84.0 / 13.0) * 1.2 / j_pol

        ph = res_h["punto_h_resultado"]
        self.assertAlmostEqual(ph["c1"], 1.2, places=9)
        self.assertAlmostEqual(ph["c2"], 0.0, places=9)
        self.assertAlmostEqual(ph["sigma_axial"], sigma_ax_esp, places=6)
        self.assertAlmostEqual(ph["sigma_total"], sigma_tot_esp, places=6)
        self.assertAlmostEqual(ph["tau_torsion"], tau_tors_esp, places=6)
        self.assertAlmostEqual(ph["tau_cortante"], 0.0, places=9)
        self.assertAlmostEqual(ph["tau_total"], tau_tors_esp, places=6)

        # Convergencia a Mohr 2D: σ1 = +6.6313 ksi, σ2 = -0.8546 ksi, τ_max = 3.7429 ksi
        pri = res_h["mohr_2d"]["principales"]
        self.assertAlmostEqual(pri["sigma_1"], 6.631301, places=4)
        self.assertAlmostEqual(pri["sigma_2"], -0.854566, places=4)
        self.assertAlmostEqual(pri["tau_max_plano"], 3.742934, places=4)
        self.assertAlmostEqual(pri["theta_p1_deg"], 19.744, places=2)

        # Punto K (+x, α = 90°): la torsión y el cortante transversal de Fz se suman en dirección -z
        res_k = calcular_combinados_3d(
            eje_corte="+y",
            origen_corte=(0.0, 4.0, 0.0),
            seccion={"tipo": "circular_maciza", "d": 2.4},
            cargas=cargas,
            punto_h={"angulo_deg": 90.0, "etiqueta": "Punto K (+x)"},
            sy=36.0,
            unidades="ksi",
        )
        pk = res_k["punto_h_resultado"]
        self.assertAlmostEqual(pk["sigma_total"], -11.997834, places=4)
        self.assertAlmostEqual(pk["tau_vector_global"][2], -2.697926, places=4)
        self.assertAlmostEqual(abs(pk["tau_total"]), 2.697926, places=4)

    def test_seccion_rectangular_mensula_biaxial_mpa(self) -> None:
        """Ménsula rectangular (eje +x, b1=80 mm en y, b2=120 mm en z) con carga 3D en MPa."""
        cargas = [
            {
                "etiqueta": "Carga oblicua",
                "modo": "componentes",
                "componentes": [40.0, -12.0, 6.0],  # kN
                "r": [1.5, 0.0, 0.0],  # m -> M_y = -9 kN·m, M_z = -18 kN·m
            }
        ]
        # Borde medio +e2 (c1=0, c2=+60 mm): máximo cortante transversal de V_1 (F_y=-12 kN), nulo de V_2
        res_borde = calcular_combinados_3d(
            eje_corte="+x",
            seccion={"tipo": "rectangular", "b1": 80.0, "b2": 120.0},
            cargas=cargas,
            punto_h={"posicion": "centro_borde_e2_pos"},
            sy=250.0,
            unidades="MPa",
        )
        area = 80.0 * 120.0
        i_1 = 80.0 * (120.0**3) / 12.0  # inercia alrededor de e1 (+y)
        sigma_ax = 40e3 / area
        # m_1 = M_y = -9 kN·m -> M_1 * c2 / I_1 = (-9e6)*(60)/i_1 = -46.875 MPa
        sigma_f1 = (-9e6 * 60.0) / i_1
        tau_v1 = 1.5 * 12e3 / area
        self.assertAlmostEqual(res_borde["punto_h_resultado"]["sigma_total"], sigma_ax + sigma_f1, places=6)
        self.assertAlmostEqual(res_borde["punto_h_resultado"]["tau_cortante_mag"], tau_v1, places=6)

        # Esquina (+e1, +e2): flexión biaxial completa y cortante transversal nulo
        res_esq = calcular_combinados_3d(
            eje_corte="+x",
            seccion={"tipo": "rectangular", "b1": 80.0, "b2": 120.0},
            cargas=cargas,
            punto_h={"posicion": "esquina_pos_pos"},
            sy=250.0,
            unidades="MPa",
        )
        self.assertAlmostEqual(res_esq["punto_h_resultado"]["tau_cortante_mag"], 0.0, places=9)

        # En centro_borde_e1_pos (c1=+40 mm, c2=0): tau_V2 alcanza 3*V2/(2*A) = 0.9375 MPa
        res_neutro_e2 = calcular_combinados_3d(
            eje_corte="+x",
            seccion={"tipo": "rectangular", "b1": 80.0, "b2": 120.0},
            cargas=cargas,
            punto_h={"posicion": "centro_borde_e1_pos"},
            sy=250.0,
            unidades="MPa",
        )
        i_2 = 120.0 * (80.0**3) / 12.0
        # m_2 = M_z = -18 kN·m -> -m_2 * c1 / I_2 = -(-18e6)*(40)/i_2 = +140.625 MPa
        sigma_f2 = -(-18e6 * 40.0) / i_2
        self.assertAlmostEqual(res_neutro_e2["punto_h_resultado"]["sigma_total"], sigma_ax + sigma_f2, places=6)
        self.assertAlmostEqual(res_neutro_e2["punto_h_resultado"]["tau_cortante_mag"], 1.5 * 6e3 / area, places=6)

        serializado = json.dumps(res_neutro_e2, allow_nan=False)
        self.assertIn("mohr_2d", serializado)

    def test_circular_hueca_bases_dextrogiras_y_validaciones(self) -> None:
        for eje in ("+x", "+y", "+z", "-x", "-y", "-z"):
            base = obtener_base_local(eje)
            cruz = [
                base["e_1"][1] * base["e_2"][2] - base["e_1"][2] * base["e_2"][1],
                base["e_1"][2] * base["e_2"][0] - base["e_1"][0] * base["e_2"][2],
                base["e_1"][0] * base["e_2"][1] - base["e_1"][1] * base["e_2"][0],
            ]
            for i in range(3):
                self.assertAlmostEqual(cruz[i], base["e_n"][i], places=9)

        res_hueco = calcular_combinados_3d(
            eje_corte="+z",
            seccion={"tipo": "circular_hueca", "d_o": 100.0, "d_i": 60.0},
            cargas=[
                {"modo": "componentes", "componentes": [0.0, -10.0, 0.0], "r": [0.5, 0.0, 0.0]},
                {"modo": "momento", "componentes": [0.0, 0.0, 4.0]},
            ],
            punto_h={"angulo_deg": 0.0},
            unidades="MPa",
        )
        self.assertGreater(res_hueco["punto_h_resultado"]["tau_torsion_mag"], 0.0)

        with self.assertRaises(ValueError):
            calcular_combinados_3d(
                eje_corte="+y",
                seccion={"tipo": "circular_maciza", "d": 2.0},
                cargas=[{"modo": "direccion", "magnitud": 5.0, "punto_aplicacion": [1, 1, 1], "punto_destino": [1, 1, 1]}],
                punto_h={"angulo_deg": 0.0},
                unidades="ksi",
            )
        with self.assertRaises(ValueError):
            calcular_combinados_3d(
                eje_corte="+y",
                seccion={"tipo": "rectangular", "b1": 4.0, "b2": 6.0},
                cargas=[{"modo": "componentes", "componentes": [1, 0, 0], "r": [0, 1, 0]}],
                punto_h={"c1": 3.0, "c2": 0.0},
                unidades="ksi",
            )

    def test_regresion_transicion_seccion_vigas(self) -> None:
        """Verifica que 'circular maciza' no se clasifica como 'perfil_i' y las cotas son válidas."""
        ext = normalizar_extraccion(
            {
                "tipo_problema": "viga_eje",
                "enunciado_resumen": "Eje circular macizo de 2 in.",
                "unidad_esfuerzo_original": "ksi",
                "confianza": "alta",
                "viga_eje": {
                    "longitud": 12.0,
                    "unidad_longitud": "in",
                    "seccion_tipo": "circular maciza",
                },
            }
        )
        estado = preparar_estado_viga_para_ui(ext)
        self.assertEqual(estado["seccion_tipo"], "circular_maciza")
        self.assertGreater(estado["dim_h"], 2.0 * estado["dim_tf"])
        self.assertGreater(estado["dim_bf"], estado["dim_tw"])
        self.assertGreater(estado["dim_do"], estado["dim_di"])

        ext_i = normalizar_extraccion(
            {
                "tipo_problema": "viga_eje",
                "enunciado_resumen": "Viga perfil I W8x31.",
                "unidad_esfuerzo_original": "ksi",
                "confianza": "alta",
                "viga_eje": {"longitud": 10.0, "seccion_tipo": "W8x31"},
            }
        )
        self.assertEqual(preparar_estado_viga_para_ui(ext_i)["seccion_tipo"], "perfil_i")

    def test_graficos_3d_y_seccion_transversal(self) -> None:
        """Verifica contraste, leyenda inferior y trazas en gráficos 3D y de sección."""
        res_circ = calcular_combinados_3d(
            eje_corte="+y",
            origen_corte=(0.0, 4.0, 0.0),
            seccion={"tipo": "circular_maciza", "d": 2.4},
            cargas=[
                {
                    "etiqueta": "F (D->E)",
                    "modo": "direccion",
                    "magnitud": 2.8,
                    "punto_aplicacion": [6.0, 12.0, 0.0],
                    "punto_destino": [6.0, 0.0, -5.0],
                }
            ],
            punto_h={"etiqueta": "H", "posicion": "borde_e1_pos"},
            sy=36.0,
            unidades="ksi",
        )
        fig_3d = crear_grafico_esquema_3d(
            res_circ,
            nodos_tramos=[[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [6.0, 12.0, 0.0]],
        )
        fig_sec = crear_grafico_seccion_3d(res_circ)

        self.assertGreaterEqual(len(fig_3d.data), 4)
        self.assertEqual(fig_3d.layout.paper_bgcolor, "#ffffff")
        self.assertEqual(fig_3d.layout.font.color, "#0f172a")
        self.assertLess(fig_3d.layout.legend.y, 0.0)

        self.assertGreaterEqual(len(fig_sec.data), 2)
        self.assertEqual(fig_sec.layout.paper_bgcolor, "#ffffff")
        self.assertEqual(fig_sec.layout.font.color, "#0f172a")
        self.assertEqual(fig_sec.layout.xaxis.tickfont.color, "#0f172a")
        self.assertLess(fig_sec.layout.legend.y, 0.0)

        res_rect = calcular_combinados_3d(
            eje_corte="+x",
            seccion={"tipo": "rectangular", "b1": 50.0, "b2": 100.0},
            cargas=[{"modo": "componentes", "componentes": [-2.0, -4.0, -3.0], "r": [1.2, 0.0, 0.4]}],
            punto_h={"posicion": "centro_borde_e1_pos"},
            unidades="MPa",
        )
        fig_3d_rect = crear_grafico_esquema_3d(res_rect)
        fig_sec_rect = crear_grafico_seccion_3d(res_rect)
        self.assertGreaterEqual(len(fig_3d_rect.data), 3)
        self.assertGreaterEqual(len(fig_sec_rect.data), 2)

    def test_extractor_combinado_3d_normalizacion_y_ui(self) -> None:
        """Valida la normalización de combinado_3d e inferencia automática de ksi."""
        ext = normalizar_extraccion(
            {
                "tipo_problema": "combinado_3d",
                "enunciado_resumen": "Poste acodado Beer & Johnston P8.73 con D=2.4 in y F=2.8 kips.",
                "unidad_esfuerzo_original": None,
                "confianza": "alta",
                "material": {"nombre": "Acero A36", "sy": 36.0},
                "combinado_3d": {
                    "eje_corte": "+y",
                    "origen_corte": [0.0, 4.0, 0.0],
                    "unidad_coordenadas": "in",
                    "unidad_fuerza": "kip",
                    "seccion_tipo": "circular_maciza",
                    "unidad_seccion": "in",
                    "diametro": 2.4,
                    "cargas": [
                        {
                            "etiqueta": "F (D->E)",
                            "modo": "direccion",
                            "magnitud": 2.8,
                            "punto_aplicacion": [6.0, 12.0, 0.0],
                            "punto_destino": [6.0, 0.0, -5.0],
                        }
                    ],
                    "punto_h_etiqueta": "H",
                    "punto_h_posicion": "borde_e1_pos",
                },
            }
        )
        self.assertEqual(ext["tipo_problema"], "combinado_3d")
        self.assertEqual(ext["unidades_app"], "ksi")
        estado_ui = preparar_estado_combinado_3d_para_ui(ext)
        self.assertEqual(estado_ui["eje_corte"], "+y")
        self.assertEqual(estado_ui["origen_corte"], [0.0, 4.0, 0.0])
        self.assertAlmostEqual(estado_ui["dim_d"], 2.4, places=6)
        self.assertEqual(len(estado_ui["cargas"]), 1)
        self.assertEqual(estado_ui["cargas"][0]["modo"], "direccion")

    def test_tutor_ia_explicar_combinado_3d_con_mock(self) -> None:
        """TutorIA.explicar_combinado_3d debe usar gemini-4-hydrogen sobre datos ya calculados."""
        res = calcular_combinados_3d(
            eje_corte="+y",
            origen_corte=(0.0, 4.0, 0.0),
            seccion={"tipo": "circular_maciza", "d": 2.4},
            cargas=[
                {
                    "etiqueta": "F",
                    "modo": "direccion",
                    "magnitud": 2.8,
                    "punto_aplicacion": [6.0, 12.0, 0.0],
                    "punto_destino": [6.0, 0.0, -5.0],
                }
            ],
            punto_h={"etiqueta": "H", "posicion": "borde_e1_pos"},
            sy=36.0,
            unidades="ksi",
        )
        cliente = _ClienteFalso("Explicación 3D pedagógica.")
        tutor = TutorIA(cliente=cliente)
        texto = tutor.explicar_combinado_3d(res)

        self.assertEqual(texto, "Explicación 3D pedagógica.")
        self.assertEqual(len(cliente.models.llamadas), 1)
        modelo_llamado, contenido = cliente.models.llamadas[0]
        self.assertEqual(modelo_llamado, MODELO_POR_DEFECTO)
        self.assertIn("5.7767", str(contenido))
        self.assertIn("2.3805", str(contenido))

    def test_tramos_conectados_3d_y_beer_p873(self) -> None:
        """Valida construcción por tramos conectados en 3D y aplicación de carga en el extremo."""
        tramos_dict = [
            {"etiqueta": "Poste vertical", "dx": 0.0, "dy": 12.0, "dz": 0.0},
            {"etiqueta": "Brazo horizontal", "dx": 6.0, "dy": 0.0, "dz": 0.0},
        ]
        res = calcular_combinados_3d(
            eje_corte="+y",
            origen_corte=(0.0, 4.0, 0.0),
            seccion={"tipo": "circular_maciza", "d": 2.4},
            tramos=tramos_dict,
            cargas=[
                {
                    "etiqueta": "F (D->E)",
                    "modo": "direccion",
                    "magnitud": 2.8,
                    "en_extremo": True,
                    "punto_destino": [6.0, 0.0, -5.0],
                }
            ],
            punto_h={"etiqueta": "H", "posicion": "borde_e1_pos"},
            sy=36.0,
            unidades="ksi",
        )
        geo = res["tramos_geometria"]
        self.assertIsNotNone(geo)
        self.assertEqual(geo["nodos"], [[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [6.0, 12.0, 0.0]])
        self.assertEqual(geo["extremo_final"], [6.0, 12.0, 0.0])
        self.assertAlmostEqual(geo["longitud_total"], 18.0, places=9)
        self.assertAlmostEqual(res["punto_h_resultado"]["sigma_total"], 5.776735, places=5)
        self.assertAlmostEqual(res["punto_h_resultado"]["tau_total"], 2.380523, places=5)

        geo_nodos = construir_geometria_tramos_3d([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.2, 0.0, 0.4]])
        self.assertEqual(len(geo_nodos["segmentos"]), 2)
        self.assertAlmostEqual(geo_nodos["longitud_total"], 1.6, places=9)

        with self.assertRaises(ValueError):
            construir_geometria_tramos_3d([{"dx": 0.0, "dy": 0.0, "dz": 0.0}])

    def test_perfil_t_3d_asimetrico_flexion_biaxial_y_cortante(self) -> None:
        """Valida Perfil T en 3D (y_bar, I1, I2, flexión biaxial, Jourawski y límites de material)."""
        sec_t = {"tipo": "perfil_t", "h": 180.0, "b_f": 140.0, "t_f": 20.0, "t_w": 16.0}
        # Corte +x -> e_n=(1,0,0), e_1=(0,1,0) [+y], e_2=(0,0,1) [+z]
        # Carga en brazo r=(1.0, 0.0, 0.0): F=(-20, 0, -30) kN -> Fa=-20 kN, V1=0, V2=-30 kN
        # M = r × F = (1,0,0)×(-20,0,-30) = (0, 30, 0) kN·m -> M1 = +30 kN·m, M2 = 0, T = 0
        cargas = [{"etiqueta": "P", "modo": "componentes", "componentes": [-20.0, 0.0, -30.0], "r": [1.0, 0.0, 0.0]}]

        area_esp = 16.0 * 160.0 + 140.0 * 20.0
        y_bar_esp = (2560.0 * 80.0 + 2800.0 * 170.0) / area_esp
        i1_esp = (
            16.0 * (160.0**3) / 12.0 + 2560.0 * ((y_bar_esp - 80.0) ** 2)
            + 140.0 * (20.0**3) / 12.0 + 2800.0 * ((170.0 - y_bar_esp) ** 2)
        )
        i2_esp = (20.0 * (140.0**3) + 160.0 * (16.0**3)) / 12.0

        res_inf = calcular_combinados_3d(
            eje_corte="+x",
            seccion=sec_t,
            cargas=cargas,
            punto_h={"posicion": "fibra_inf_centro"},
            sy=250.0,
            unidades="MPa",
        )
        self.assertAlmostEqual(res_inf["seccion_calculada"]["area"], area_esp, places=6)
        self.assertAlmostEqual(res_inf["seccion_calculada"]["i_1"], i1_esp, places=4)
        self.assertAlmostEqual(res_inf["seccion_calculada"]["i_2"], i2_esp, places=4)

        # En fibra inferior: c1 = 0, c2 = -y_bar -> sigma = (-20e3 / A) + (30e6 * (-y_bar)) / I1, tau = 0
        sigma_inf_esp = (-20.0e3 / area_esp) + (30.0e6 * (-y_bar_esp)) / i1_esp
        self.assertAlmostEqual(res_inf["punto_h_resultado"]["sigma_total"], sigma_inf_esp, places=5)
        self.assertAlmostEqual(res_inf["punto_h_resultado"]["tau_total"], 0.0, places=6)

        res_union = calcular_combinados_3d(
            eje_corte="+x",
            seccion=sec_t,
            cargas=cargas,
            punto_h={"posicion": "union_alma_patin"},
            unidades="MPa",
        )
        q_union = 2800.0 * (170.0 - y_bar_esp)
        tau_union_esp = (-30.0e3 * q_union) / (i1_esp * 16.0)
        self.assertAlmostEqual(res_union["punto_h_resultado"]["tau_total"], tau_union_esp, places=5)

        res_en = calcular_combinados_3d(
            eje_corte="+x",
            seccion=sec_t,
            cargas=cargas,
            punto_h={"posicion": "eje_neutro"},
            unidades="MPa",
        )
        q_en = 0.5 * 16.0 * (y_bar_esp**2)
        tau_en_esp = (-30.0e3 * q_en) / (i1_esp * 16.0)
        self.assertAlmostEqual(res_en["punto_h_resultado"]["tau_total"], tau_en_esp, places=5)

        # Fuera del material (zona hueca bajo el volado del patín: c1=50 mm, c2=-50 mm) debe fallar
        with self.assertRaises(ValueError):
            calcular_combinados_3d(
                eje_corte="+x",
                seccion=sec_t,
                cargas=cargas,
                punto_h={"c1": 50.0, "c2": -50.0},
                unidades="MPa",
            )

    def test_perfil_i_3d_union_alma_patin_y_torsion_abierta(self) -> None:
        """Valida Perfil I en 3D: propiedades, Jourawski en unión alma-patín y torsión abierta."""
        sec_i = {"tipo": "perfil_i", "h": 200.0, "b_f": 120.0, "t_f": 15.0, "t_w": 6.0}
        cargas = [
            {"modo": "componentes", "componentes": [0.0, 0.0, -50.0], "r": [0.5, 0.0, 0.0]},
            {"modo": "momento", "componentes": [0.8, 0.0, 0.0]},  # Torque Tx = 0.8 kN·m
        ]
        res_i = calcular_combinados_3d(
            eje_corte="+x",
            seccion=sec_i,
            cargas=cargas,
            punto_h={"posicion": "union_alma_patin_sup"},
            sy=250.0,
            unidades="MPa",
        )
        area_esp = 2.0 * 120.0 * 15.0 + 170.0 * 6.0
        i1_esp = (120.0 * (200.0**3) - (120.0 - 6.0) * (170.0**3)) / 12.0
        self.assertAlmostEqual(res_i["seccion_calculada"]["area"], area_esp, places=6)
        self.assertAlmostEqual(res_i["seccion_calculada"]["i_1"], i1_esp, places=4)
        self.assertGreater(res_i["punto_h_resultado"]["tau_cortante_mag"], 0.0)
        self.assertGreater(res_i["punto_h_resultado"]["tau_torsion_mag"], 0.0)
        self.assertTrue(any("alabeo" in av for av in res_i["advertencias"]))
        self.assertIsNotNone(res_i["mohr_2d"]["falla"])

    def test_graficos_3d_perfil_i_perfil_t_y_tramos(self) -> None:
        """Verifica gráficos 3D y de sección para perfil_i, perfil_t y tramos_geometria."""
        tramos = [
            {"etiqueta": "Viga X", "dx": 1.0, "dy": 0.0, "dz": 0.0},
            {"etiqueta": "Brazo Z", "dx": 0.0, "dy": 0.0, "dz": 0.3},
        ]
        res_t = calcular_combinados_3d(
            eje_corte="+x",
            seccion={"tipo": "perfil_t", "h": 180.0, "b_f": 140.0, "t_f": 20.0, "t_w": 16.0},
            tramos=tramos,
            cargas=[{"modo": "componentes", "componentes": [-20.0, 0.0, -30.0], "r": [1.0, 0.0, 0.0]}],
            punto_h={"posicion": "union_alma_patin"},
            sy=250.0,
            unidades="MPa",
        )
        fig_3d_t = crear_grafico_esquema_3d(res_t)
        fig_sec_t = crear_grafico_seccion_3d(res_t)
        self.assertGreaterEqual(len(fig_3d_t.data), 4)
        self.assertEqual(fig_3d_t.layout.font.color, "#0f172a")
        self.assertLess(fig_3d_t.layout.legend.y, 0.0)
        self.assertEqual(list(fig_3d_t.data[0].x), [0.0, 1.0, 1.0])
        self.assertGreaterEqual(len(fig_sec_t.data), 2)
        self.assertEqual(fig_sec_t.layout.font.color, "#0f172a")
        self.assertLess(fig_sec_t.layout.legend.y, 0.0)

        res_i = calcular_combinados_3d(
            eje_corte="+x",
            seccion={"tipo": "perfil_i", "h": 200.0, "b_f": 120.0, "t_f": 15.0, "t_w": 6.0},
            tramos=tramos,
            cargas=[{"modo": "componentes", "componentes": [0.0, 0.0, -40.0], "r": [1.0, 0.0, 0.0]}],
            punto_h={"posicion": "union_alma_patin_sup"},
            unidades="MPa",
        )
        fig_3d_i = crear_grafico_esquema_3d(res_i)
        fig_sec_i = crear_grafico_seccion_3d(res_i)
        self.assertGreaterEqual(len(fig_3d_i.data), 4)
        self.assertGreaterEqual(len(fig_sec_i.data), 2)

    def test_analizar_pieza_3d_criticos_automaticos_e_inspeccion_libre(self) -> None:
        """Valida búsqueda automática de puntos críticos e inspección libre de cualquier punto/tramo."""
        tramos_l = [
            {"etiqueta": "Poste vertical", "dx": 0.0, "dy": 12.0, "dz": 0.0},
            {"etiqueta": "Brazo horizontal", "dx": 6.0, "dy": 0.0, "dz": 0.0},
        ]
        cargas_l = [
            {
                "etiqueta": "F (D->E)",
                "modo": "direccion",
                "magnitud": 2.8,
                "punto_aplicacion": [6.0, 12.0, 0.0],
                "punto_destino": [6.0, 0.0, -5.0],
            }
        ]
        sec_circ = {"tipo": "circular_maciza", "d": 2.4}

        # 1. Búsqueda automática sin punto predefinido: el #1 debe ocurrir en la base del poste (s=0, y=0)
        an_auto = analizar_pieza_3d(
            tramos=tramos_l,
            seccion=sec_circ,
            cargas=cargas_l,
            unidades="ksi",
            sy=36.0,
        )
        criticos = an_auto["puntos_criticos_sugeridos"]
        self.assertGreaterEqual(len(criticos), 3)
        self.assertEqual(criticos[0]["tramo_idx"], 0)
        self.assertAlmostEqual(criticos[0]["s_local"], 0.0, places=6)
        self.assertTrue(an_auto["inspeccion"]["es_critico"])
        self.assertGreater(criticos[0]["sigma_vm"], 10.0)

        # 2. Inspección libre en Beer & Johnston P8.73 (y=4 in -> tramo 0, frac=4/12, punto H y punto K)
        an_h = analizar_pieza_3d(
            tramos=tramos_l,
            seccion=sec_circ,
            cargas=cargas_l,
            unidades="ksi",
            sy=36.0,
            estacion_inspeccion={"tramo_idx": 0, "fraccion": 4.0 / 12.0},
            punto_seccion={"etiqueta": "H", "posicion": "borde_e1_pos"},
        )
        pt_h = an_h["inspeccion"]["resultado_3d"]["punto_h_resultado"]
        area_p = math.pi * 1.2**2
        inercia_p = math.pi * (2.4**4) / 64.0
        j_p = math.pi * (2.4**4) / 32.0
        sigma_h_esp = (-33.6 / 13.0) / area_p + (112.0 / 13.0) * 1.2 / inercia_p
        tau_h_esp = (84.0 / 13.0) * 1.2 / j_p
        self.assertAlmostEqual(pt_h["sigma_total"], sigma_h_esp, places=5)
        self.assertAlmostEqual(pt_h["tau_total"], tau_h_esp, places=5)
        self.assertFalse(an_h["inspeccion"]["es_critico"])

        # 3. Tramo descargado aguas abajo de una carga intermedia debe devolver esfuerzos nulos
        an_desc = analizar_pieza_3d(
            tramos=tramos_l,
            seccion=sec_circ,
            cargas=[
                {
                    "etiqueta": "Fcodo",
                    "modo": "componentes",
                    "componentes": [0.0, -2.0, 0.0],
                    "punto_aplicacion": [0.0, 12.0, 0.0],
                }
            ],
            unidades="ksi",
            estacion_inspeccion={"tramo_idx": 1, "fraccion": 0.5},
            punto_seccion={"etiqueta": "Libre", "posicion": "borde_e1_pos"},
        )
        pt_desc = an_desc["inspeccion"]["resultado_3d"]["punto_h_resultado"]
        self.assertAlmostEqual(pt_desc["sigma_total"], 0.0, places=9)
        self.assertAlmostEqual(pt_desc["tau_total"], 0.0, places=9)

        # 4. Tramo oblicuo + material frágil con Kt/Kts + gráficos seleccionables
        base_ob = obtener_base_desde_vector([1.0, 1.0, 0.0])
        cruz = [
            base_ob["e_1"][1] * base_ob["e_2"][2] - base_ob["e_1"][2] * base_ob["e_2"][1],
            base_ob["e_1"][2] * base_ob["e_2"][0] - base_ob["e_1"][0] * base_ob["e_2"][2],
            base_ob["e_1"][0] * base_ob["e_2"][1] - base_ob["e_1"][1] * base_ob["e_2"][0],
        ]
        for i in range(3):
            self.assertAlmostEqual(cruz[i], base_ob["e_n"][i], places=9)

        an_frag = analizar_pieza_3d(
            tramos=[{"etiqueta": "Diagonal", "dx": 1.0, "dy": 1.0, "dz": 0.0}],
            seccion={"tipo": "rectangular", "b1": 60.0, "b2": 80.0},
            cargas=[{"modo": "componentes", "componentes": [0.0, 0.0, -5.0], "punto_aplicacion": [1.0, 1.0, 0.0]}],
            unidades="MPa",
            sy=None,
            sut=213.7,
            suc=751.5,
            tipo_material="fragil",
            kt=1.6,
            kts=1.3,
        )
        self.assertEqual(an_frag["puntos_criticos_sugeridos"][0]["criterio_dominante"], "Mohr-Coulomb Frágil")
        self.assertIsNotNone(an_frag["puntos_criticos_sugeridos"][0]["factor_seguridad"])

        cands = generar_candidatos_seccion_3d(sec_circ)
        self.assertEqual(len(cands), 17)
        fig_prev = crear_vista_previa_pieza_3d(tramos_l, cargas_l, "in", "kip")
        self.assertGreaterEqual(len(fig_prev.data), 4)
        fig_3d_cr = crear_grafico_esquema_3d(an_auto["inspeccion"]["resultado_3d"], puntos_criticos=criticos)
        self.assertTrue(any(tr.name == "Críticos sugeridos" for tr in fig_3d_cr.data))
        fig_sec_click = crear_grafico_seccion_3d(an_h["inspeccion"]["resultado_3d"], puntos_seleccionables=cands)
        self.assertTrue(any(tr.name == "Puntos clicables" for tr in fig_sec_click.data))


if __name__ == "__main__":
    unittest.main()
