"""Pruebas unitarias para catálogo Shigley, criterios Mohr-Coulomb / Mohr Modificado y Kt/Kts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.cilindros import calcular_cilindro_presion  # noqa: E402
from core.combinados_3d import calcular_combinados_3d  # noqa: E402
from core.materiales import listar_nombres_materiales, obtener_material  # noqa: E402
from core.mohr import calcular_criterios_falla, calcular_mohr_2d  # noqa: E402
from core.vigas import calcular_viga_singularidad  # noqa: E402
from ui.graficos import crear_grafico_envolvente_falla  # noqa: E402


class TestMaterialesYCriteriosFalla(unittest.TestCase):
    """Valida catálogo A-20/A-21/A-24, Mohr-Coulomb Dúctil/Frágil, Mohr Modificado y Kt/Kts."""

    def test_catalogo_shigley_aceros_y_hierros_fundidos(self) -> None:
        aceros = listar_nombres_materiales("Acero (Dúctil)")
        hierros = listar_nombres_materiales("Hierro fundido (Frágil)")
        self.assertGreaterEqual(len(aceros), 20)
        self.assertGreaterEqual(len(hierros), 7)

        m1020 = obtener_material("AISI 1020 HR (Tabla A-20)", unidades="MPa")
        self.assertEqual(m1020["tipo_material"], "ductil")
        self.assertAlmostEqual(m1020["syt"], 210.0, places=6)
        self.assertAlmostEqual(m1020["sut"], 380.0, places=6)

        astm30 = obtener_material("Hierro Fundido ASTM No. 30 (Tabla A-24)", unidades="ksi")
        self.assertEqual(astm30["tipo_material"], "fragil")
        self.assertIsNone(astm30["syt"])
        self.assertAlmostEqual(astm30["sut"], 31.0, places=6)
        self.assertAlmostEqual(astm30["suc"], 109.0, places=6)

    def test_mohr_coulomb_ductil_simetrico_y_asimetrico(self) -> None:
        # Si Syt = Syc = Sy en cuadrante IV, MC Dúctil coincide con Tresca
        f_sim = calcular_criterios_falla(70.0, -30.0, 250.0)
        self.assertAlmostEqual(
            f_sim["mohr_coulomb_ductil"]["factor_seguridad"],
            f_sim["tresca"]["factor_seguridad"],
            places=9,
        )

        # Con asimetría Syt=200, Syc=300 en (80, -120): 1/n = 80/200 - (-120)/300 = 0.4 + 0.4 = 0.8 -> n = 1.25
        f_asim = calcular_criterios_falla(80.0, -120.0, 200.0, syc=300.0)
        self.assertAlmostEqual(f_asim["mohr_coulomb_ductil"]["factor_seguridad"], 1.25, places=9)

    def test_criterios_fragiles_astm_30_cuadrante_iv_y_iii(self) -> None:
        # Hierro Fundido ASTM No. 30: Sut = 31 ksi, Suc = 109 ksi
        # Cuadrante IV con |sigma_2| > sigma_1: sigma_1 = 15 ksi, sigma_2 = -45 ksi
        f_iv = calcular_criterios_falla(15.0, -45.0, None, sut=31.0, suc=109.0, tipo_material="fragil")
        n_mcf_esp = 1.0 / (15.0 / 31.0 - (-45.0) / 109.0)
        n_mm_esp = 1.0 / (((109.0 - 31.0) * 15.0) / (109.0 * 31.0) - (-45.0) / 109.0)
        self.assertAlmostEqual(f_iv["mohr_coulomb_fragil"]["factor_seguridad"], n_mcf_esp, places=8)
        self.assertAlmostEqual(f_iv["mohr_modificado"]["factor_seguridad"], n_mm_esp, places=8)
        self.assertGreater(f_iv["mohr_modificado"]["factor_seguridad"], f_iv["mohr_coulomb_fragil"]["factor_seguridad"])

        # Cuadrante IV con |sigma_2| <= sigma_1: sigma_1 = 20, sigma_2 = -10 -> MM usa Sut/sigma_1 = 31/20 = 1.55
        f_iv_b = calcular_criterios_falla(20.0, -10.0, None, sut=31.0, suc=109.0, tipo_material="fragil")
        self.assertAlmostEqual(f_iv_b["mohr_modificado"]["factor_seguridad"], 31.0 / 20.0, places=9)

        # Cuadrante III: sigma_1 = -10, sigma_2 = -54.5 -> Suc / |sigma_2| = 2.0
        f_iii = calcular_criterios_falla(-10.0, -54.5, None, sut=31.0, suc=109.0, tipo_material="fragil")
        self.assertAlmostEqual(f_iii["mohr_coulomb_fragil"]["factor_seguridad"], 2.0, places=9)
        self.assertAlmostEqual(f_iii["mohr_modificado"]["factor_seguridad"], 2.0, places=9)

    def test_concentradores_kt_kts_y_grafico_fragil(self) -> None:
        res = calcular_mohr_2d(
            sigma_x=20.0,
            sigma_y=0.0,
            tau_xy=10.0,
            sy=None,
            unidades="ksi",
            kt=2.0,
            kts=1.5,
            sut=31.0,
            suc=109.0,
            tipo_material="fragil",
        )
        self.assertTrue(res["entradas"]["concentrador_activo"])
        self.assertAlmostEqual(res["entradas"]["sigma_x_nominal"], 20.0, places=9)
        self.assertAlmostEqual(res["entradas"]["sigma_x"], 40.0, places=9)
        self.assertAlmostEqual(res["entradas"]["tau_xy"], 15.0, places=9)
        self.assertFalse(res["falla"]["mohr_modificado"]["es_seguro"])

        fig = crear_grafico_envolvente_falla(res)
        self.assertIsNotNone(fig)
        nombres = [tr.name for tr in fig.data]
        self.assertIn("Mohr Modificado (Frágil)", nombres)
        self.assertIn("Mohr-Coulomb Frágil", nombres)

        with self.assertRaises(ValueError):
            calcular_mohr_2d(10.0, 0.0, 0.0, kt=0.8)
        with self.assertRaises(ValueError):
            calcular_mohr_2d(10.0, 0.0, 0.0, kts=0.9)

    def test_propagacion_material_y_concentradores_cilindro_y_esfera(self) -> None:
        # Cilindro en ksi con material frágil (ASTM No. 30) y concentradores
        res_frag = calcular_cilindro_presion(
            r_i=10.0,
            espesor=1.0,
            p_i=2.0,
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
        ent_f = res_frag["mohr_2d"]["entradas"]
        self.assertTrue(ent_f["concentrador_activo"])
        self.assertAlmostEqual(ent_f["sigma_x"], 1.5 * ent_f["sigma_x_nominal"], places=9)
        self.assertAlmostEqual(ent_f["tau_xy"], 1.2 * ent_f["tau_xy_nominal"], places=9)
        self.assertIsNotNone(res_frag["mohr_2d"]["falla"]["mohr_coulomb_fragil"])
        self.assertIsNotNone(res_frag["mohr_2d"]["falla"]["mohr_modificado"])
        self.assertIsNone(res_frag["mohr_2d"]["falla"]["von_mises"])
        self.assertIsNone(res_frag["falla_3d"])
        self.assertEqual(res_frag["entradas"]["tipo_material"], "fragil")
        self.assertAlmostEqual(res_frag["entradas"]["kt"], 1.5, places=9)
        self.assertAlmostEqual(res_frag["entradas"]["kts"], 1.2, places=9)

        # Cilindro en MPa con carga combinada y material dúctil asimétrico
        res_duc = calcular_cilindro_presion(
            r_i=80.0,
            espesor=12.0,
            p_i=15.0,
            torque=3000.0,
            sy=200.0,
            unidades="MPa",
            geometria="cilindro",
            syc=300.0,
            tipo_material="ductil",
            kt=2.0,
            kts=1.5,
        )
        falla_duc = res_duc["mohr_2d"]["falla"]
        self.assertAlmostEqual(falla_duc["syc"], 300.0, places=9)
        self.assertIsNotNone(falla_duc["mohr_coulomb_ductil"])
        self.assertIsNotNone(res_duc["falla_3d"])
        self.assertGreater(
            res_duc["falla_3d"]["von_mises"]["esfuerzo_equivalente"],
            res_duc["punto_critico"]["sigma_vm_3d"],
        )

        # Esfera con material frágil y kt=1.4
        res_esf = calcular_cilindro_presion(
            r_i=12.0,
            espesor=1.0,
            p_i=1.5,
            sy=None,
            unidades="ksi",
            geometria="esfera",
            sut=31.0,
            suc=109.0,
            tipo_material="fragil",
            kt=1.4,
        )
        self.assertTrue(res_esf["mohr_2d"]["entradas"]["concentrador_activo"])
        self.assertAlmostEqual(
            res_esf["mohr_2d"]["entradas"]["sigma_x"],
            1.4 * res_esf["mohr_2d"]["entradas"]["sigma_x_nominal"],
            places=9,
        )
        self.assertIsNotNone(res_esf["mohr_2d"]["falla"]["mohr_modificado"])

        with self.assertRaises(ValueError):
            calcular_cilindro_presion(r_i=10.0, espesor=1.0, p_i=1.0, kt=0.5)

    def test_propagacion_material_y_concentradores_vigas(self) -> None:
        apoyos = [{"tipo": "empotrado", "x": 0.0}]
        cargas = [
            {"tipo": "puntual", "x": 4.0, "valor": -10.0},
            {"tipo": "torque", "x": 4.0, "valor": 2.0},
        ]
        seccion = {"tipo": "circular_maciza", "d": 100.0}

        res_frag = calcular_viga_singularidad(
            longitud=4.0,
            apoyos=apoyos,
            cargas=cargas,
            seccion=seccion,
            sy=None,
            unidades="MPa",
            sut=213.7,
            suc=751.5,
            tipo_material="fragil",
            kt=1.8,
            kts=1.4,
        )
        ent_f = res_frag["mohr_2d"]["entradas"]
        self.assertAlmostEqual(ent_f["sigma_x"], 1.8 * ent_f["sigma_x_nominal"], places=9)
        self.assertAlmostEqual(ent_f["tau_xy"], 1.4 * ent_f["tau_xy_nominal"], places=9)
        self.assertIsNotNone(res_frag["mohr_2d"]["falla"]["mohr_coulomb_fragil"])
        self.assertIsNotNone(res_frag["mohr_2d"]["falla"]["mohr_modificado"])
        self.assertAlmostEqual(res_frag["entradas"]["kt"], 1.8, places=9)

        res_duc = calcular_viga_singularidad(
            longitud=4.0,
            apoyos=apoyos,
            cargas=cargas,
            seccion=seccion,
            sy=250.0,
            unidades="MPa",
            syc=350.0,
            tipo_material="ductil",
            kt=1.5,
            kts=1.2,
        )
        self.assertAlmostEqual(res_duc["mohr_2d"]["falla"]["syc"], 350.0, places=9)
        self.assertIsNotNone(res_duc["mohr_2d"]["falla"]["mohr_coulomb_ductil"])

        with self.assertRaises(ValueError):
            calcular_viga_singularidad(
                longitud=4.0,
                apoyos=apoyos,
                cargas=cargas,
                seccion=seccion,
                sy=250.0,
                kts=0.9,
            )

    def test_propagacion_material_y_concentradores_combinados_3d(self) -> None:
        cargas = [
            {
                "etiqueta": "F",
                "modo": "direccion",
                "magnitud": 2.8,
                "punto_aplicacion": [6.0, 12.0, 0.0],
                "punto_destino": [6.0, 0.0, -5.0],
            }
        ]
        seccion = {"tipo": "circular_maciza", "d": 2.4}
        punto_h = {"posicion": "borde_e1_pos"}

        res_frag = calcular_combinados_3d(
            eje_corte="+y",
            seccion=seccion,
            cargas=cargas,
            punto_h=punto_h,
            origen_corte=(0.0, 4.0, 0.0),
            sy=None,
            unidades="ksi",
            sut=31.0,
            suc=109.0,
            tipo_material="fragil",
            kt=1.6,
            kts=1.3,
        )
        ent_f = res_frag["mohr_2d"]["entradas"]
        self.assertAlmostEqual(
            ent_f["sigma_x"],
            1.6 * res_frag["punto_h_resultado"]["sigma_total"],
            places=9,
        )
        self.assertAlmostEqual(
            ent_f["tau_xy"],
            1.3 * res_frag["punto_h_resultado"]["tau_total"],
            places=9,
        )
        self.assertIsNotNone(res_frag["mohr_2d"]["falla"]["mohr_coulomb_fragil"])
        self.assertIsNotNone(res_frag["mohr_2d"]["falla"]["mohr_modificado"])

        res_duc = calcular_combinados_3d(
            eje_corte="+y",
            seccion=seccion,
            cargas=cargas,
            punto_h=punto_h,
            origen_corte=(0.0, 4.0, 0.0),
            sy=40.0,
            unidades="ksi",
            syc=60.0,
            tipo_material="ductil",
        )
        self.assertAlmostEqual(res_duc["mohr_2d"]["falla"]["syc"], 60.0, places=9)
        self.assertIsNotNone(res_duc["mohr_2d"]["falla"]["mohr_coulomb_ductil"])

        with self.assertRaises(ValueError):
            calcular_combinados_3d(
                eje_corte="+y",
                seccion=seccion,
                cargas=cargas,
                punto_h=punto_h,
                origen_corte=(0.0, 4.0, 0.0),
                sy=40.0,
                kt=0.5,
            )


if __name__ == "__main__":
    unittest.main()
