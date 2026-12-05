"""Pruebas unitarias y script de verificación para `core/mohr.py`.

Compatible con `pytest` y `python -m unittest`.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

# Asegurar que ing-tutor-app esté en sys.path al ejecutarse directamente o con unittest.
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.mohr import calcular_mohr_2d, generar_puntos_circulo  # noqa: E402


class TestMohr2D(unittest.TestCase):
    """Validación contra casos clásicos de libros de texto e invariantes físicos."""

    def test_caso_beer_johnston_triangulo_345(self) -> None:
        """Caso 1 (Beer & Johnston): sigma_x=50, sigma_y=-10, tau_xy=40 MPa, theta=30°."""
        res = calcular_mohr_2d(
            sigma_x=50.0,
            sigma_y=-10.0,
            tau_xy=40.0,
            theta_deg=30.0,
            sy=250.0,
            unidades="MPa",
        )

        self.assertEqual(res["entradas"]["unidades"], "MPa")
        self.assertAlmostEqual(res["circulo"]["sigma_prom"], 20.0, places=9)
        self.assertAlmostEqual(res["circulo"]["radio"], 50.0, places=9)
        self.assertFalse(res["circulo"]["es_hidrostatico"])

        self.assertAlmostEqual(res["principales"]["sigma_1"], 70.0, places=9)
        self.assertAlmostEqual(res["principales"]["sigma_2"], -30.0, places=9)
        self.assertAlmostEqual(res["principales"]["tau_max_plano"], 50.0, places=9)
        self.assertAlmostEqual(res["principales"]["tau_max_abs"], 50.0, places=9)

        theta_p1_esp = math.degrees(0.5 * math.atan2(80.0, 60.0))
        self.assertAlmostEqual(res["principales"]["theta_p1_deg"], theta_p1_esp, places=6)
        self.assertAlmostEqual(res["principales"]["theta_p2_deg"], theta_p1_esp - 90.0, places=6)
        self.assertAlmostEqual(res["principales"]["theta_s_deg"], theta_p1_esp - 45.0, places=6)

        raiz3 = math.sqrt(3.0)
        self.assertAlmostEqual(res["plano_rotado"]["sigma_x_prima"], 35.0 + 20.0 * raiz3, places=6)
        self.assertAlmostEqual(res["plano_rotado"]["sigma_y_prima"], 5.0 - 20.0 * raiz3, places=6)
        self.assertAlmostEqual(res["plano_rotado"]["tau_xy_prima"], 20.0 - 15.0 * raiz3, places=6)

        falla = res["falla"]
        self.assertIsNotNone(falla)
        sigma_vm_esp = math.sqrt(7900.0)
        self.assertAlmostEqual(falla["von_mises"]["esfuerzo_equivalente"], sigma_vm_esp, places=6)
        self.assertAlmostEqual(falla["von_mises"]["factor_seguridad"], 250.0 / sigma_vm_esp, places=6)
        self.assertEqual(falla["von_mises"]["estado"], "SEGURO")

        self.assertAlmostEqual(falla["tresca"]["esfuerzo_equivalente"], 100.0, places=9)
        self.assertAlmostEqual(falla["tresca"]["factor_seguridad"], 2.5, places=9)
        self.assertEqual(falla["tresca"]["estado"], "SEGURO")
        self.assertEqual(falla["criterio_mas_conservador"], "Tresca")
        self.assertFalse(falla["mismo_signo_principales"])

    def test_caso_shigley_mismo_signo_ksi(self) -> None:
        """Caso 2 (Shigley, ksi): sigma_1=14, sigma_2=4 (mismo signo -> Tresca usa sigma_1 - 0)."""
        res = calcular_mohr_2d(
            sigma_x=12.0,
            sigma_y=6.0,
            tau_xy=4.0,
            theta_deg=0.0,
            sy=42.0,
            unidades="ksi",
        )

        self.assertAlmostEqual(res["circulo"]["sigma_prom"], 9.0, places=9)
        self.assertAlmostEqual(res["circulo"]["radio"], 5.0, places=9)
        self.assertAlmostEqual(res["principales"]["sigma_1"], 14.0, places=9)
        self.assertAlmostEqual(res["principales"]["sigma_2"], 4.0, places=9)
        self.assertEqual(res["principales"]["principales_3d"], [14.0, 4.0, 0.0])
        self.assertAlmostEqual(res["principales"]["tau_max_plano"], 5.0, places=9)
        self.assertAlmostEqual(res["principales"]["tau_max_abs"], 7.0, places=9)

        falla = res["falla"]
        self.assertIsNotNone(falla)
        self.assertTrue(falla["mismo_signo_principales"])
        self.assertAlmostEqual(falla["tresca"]["esfuerzo_equivalente"], 14.0, places=9)
        self.assertAlmostEqual(falla["tresca"]["factor_seguridad"], 3.0, places=9)

        sigma_vm_esp = math.sqrt(14.0**2 - 14.0 * 4.0 + 4.0**2)
        self.assertAlmostEqual(falla["von_mises"]["esfuerzo_equivalente"], sigma_vm_esp, places=6)
        self.assertAlmostEqual(falla["von_mises"]["factor_seguridad"], 42.0 / sigma_vm_esp, places=6)

    def test_cortante_puro_diferencia_maxima_vm_tresca(self) -> None:
        """Caso 3 (Cortante puro): Von Mises seguro mientras Tresca predice falla."""
        res = calcular_mohr_2d(
            sigma_x=0.0,
            sigma_y=0.0,
            tau_xy=100.0,
            theta_deg=45.0,
            sy=185.0,
            unidades="MPa",
        )

        self.assertAlmostEqual(res["principales"]["theta_p1_deg"], 45.0, places=9)
        self.assertAlmostEqual(res["principales"]["sigma_1"], 100.0, places=9)
        self.assertAlmostEqual(res["principales"]["sigma_2"], -100.0, places=9)
        self.assertAlmostEqual(res["plano_rotado"]["sigma_x_prima"], 100.0, places=9)
        self.assertAlmostEqual(res["plano_rotado"]["sigma_y_prima"], -100.0, places=9)
        self.assertAlmostEqual(res["plano_rotado"]["tau_xy_prima"], 0.0, places=9)

        falla = res["falla"]
        self.assertIsNotNone(falla)
        self.assertTrue(falla["von_mises"]["es_seguro"])
        self.assertEqual(falla["von_mises"]["estado"], "SEGURO")
        self.assertFalse(falla["tresca"]["es_seguro"])
        self.assertEqual(falla["tresca"]["estado"], "FALLA")

        relacion = falla["von_mises"]["factor_seguridad"] / falla["tresca"]["factor_seguridad"]
        self.assertAlmostEqual(relacion, 2.0 / math.sqrt(3.0), places=9)

    def test_rotacion_hacia_planos_principales_y_cortante_con_sigma_x_menor(self) -> None:
        """Caso 4 (sigma_x < sigma_y): verifica que theta_p1 apunta siempre a sigma_1."""
        res_base = calcular_mohr_2d(sigma_x=-20.0, sigma_y=60.0, tau_xy=-30.0)
        theta_p1 = res_base["principales"]["theta_p1_deg"]
        theta_s = res_base["principales"]["theta_s_deg"]

        rot_principal = calcular_mohr_2d(sigma_x=-20.0, sigma_y=60.0, tau_xy=-30.0, theta_deg=theta_p1)
        self.assertAlmostEqual(rot_principal["plano_rotado"]["sigma_x_prima"], res_base["principales"]["sigma_1"], places=8)
        self.assertAlmostEqual(rot_principal["plano_rotado"]["sigma_y_prima"], res_base["principales"]["sigma_2"], places=8)
        self.assertAlmostEqual(rot_principal["plano_rotado"]["tau_xy_prima"], 0.0, places=8)

        rot_cortante = calcular_mohr_2d(sigma_x=-20.0, sigma_y=60.0, tau_xy=-30.0, theta_deg=theta_s)
        self.assertAlmostEqual(rot_cortante["plano_rotado"]["sigma_x_prima"], res_base["circulo"]["sigma_prom"], places=8)
        self.assertAlmostEqual(rot_cortante["plano_rotado"]["sigma_y_prima"], res_base["circulo"]["sigma_prom"], places=8)
        self.assertAlmostEqual(rot_cortante["plano_rotado"]["tau_xy_prima"], res_base["circulo"]["radio"], places=8)

    def test_invariantes_borde_serializacion_y_validaciones(self) -> None:
        """Caso 5: invariantes de tensor, estado hidrostático, sin carga, JSON y errores."""
        sx, sy_esf, txy = 85.0, -25.0, -45.0
        traza_orig = sx + sy_esf
        det_orig = sx * sy_esf - txy * txy

        for angulo in (-75.0, -15.0, 0.0, 22.5, 67.0, 135.0):
            res = calcular_mohr_2d(sx, sy_esf, txy, theta_deg=angulo)
            rot = res["plano_rotado"]
            self.assertAlmostEqual(rot["sigma_x_prima"] + rot["sigma_y_prima"], traza_orig, places=8)
            self.assertAlmostEqual(
                rot["sigma_x_prima"] * rot["sigma_y_prima"] - rot["tau_xy_prima"] ** 2,
                det_orig,
                places=8,
            )

        # Estado hidrostático (círculo degenerado en un punto)
        hidro = calcular_mohr_2d(80.0, 80.0, 0.0, theta_deg=33.0)
        self.assertTrue(hidro["circulo"]["es_hidrostatico"])
        self.assertAlmostEqual(hidro["circulo"]["radio"], 0.0, places=9)
        self.assertAlmostEqual(hidro["principales"]["sigma_1"], 80.0, places=9)
        self.assertAlmostEqual(hidro["principales"]["sigma_2"], 80.0, places=9)
        self.assertIsNone(hidro["falla"])

        # Estado sin carga con Sy definido
        sin_carga = calcular_mohr_2d(0.0, 0.0, 0.0, sy=250.0)
        self.assertEqual(sin_carga["falla"]["von_mises"]["estado"], "SIN CARGA")
        self.assertIsNone(sin_carga["falla"]["von_mises"]["factor_seguridad"])
        self.assertTrue(sin_carga["falla"]["tresca"]["es_seguro"])

        # Generación de puntos del círculo
        sig_pts, tau_pts = generar_puntos_circulo(20.0, 50.0, num_puntos=181)
        self.assertEqual(len(sig_pts), 181)
        self.assertEqual(len(tau_pts), 181)
        radios = np.hypot(sig_pts - 20.0, tau_pts)
        self.assertTrue(np.allclose(radios, 50.0, atol=1e-9))

        # Serialización JSON sin NaN ni objetos NumPy sueltos
        serializado = json.dumps(calcular_mohr_2d(50.0, -10.0, 40.0, 30.0, sy=250.0), allow_nan=False)
        self.assertIn("von_mises", serializado)

        # Validaciones de entrada
        with self.assertRaises(ValueError):
            calcular_mohr_2d(50.0, -10.0, 40.0, sy=0.0)
        with self.assertRaises(ValueError):
            calcular_mohr_2d(50.0, -10.0, 40.0, sy=-100.0)
        with self.assertRaises(ValueError):
            calcular_mohr_2d(50.0, -10.0, 40.0, unidades="psi")
        with self.assertRaises(ValueError):
            calcular_mohr_2d(float("nan"), -10.0, 40.0)
        with self.assertRaises(ValueError):
            calcular_mohr_2d(50.0, float("inf"), 40.0)


def imprimir_resumen_verificacion() -> None:
    """Imprime un resumen numérico de los casos de referencia de libro de texto."""
    casos = [
        ("Beer & Johnston (MPa)", dict(sigma_x=50.0, sigma_y=-10.0, tau_xy=40.0, theta_deg=30.0, sy=250.0, unidades="MPa")),
        ("Shigley (ksi)", dict(sigma_x=12.0, sigma_y=6.0, tau_xy=4.0, theta_deg=0.0, sy=42.0, unidades="ksi")),
        ("Cortante Puro (MPa)", dict(sigma_x=0.0, sigma_y=0.0, tau_xy=100.0, theta_deg=45.0, sy=185.0, unidades="MPa")),
    ]
    for nombre, params in casos:
        r = calcular_mohr_2d(**params)
        u = r["entradas"]["unidades"]
        c = r["circulo"]
        p = r["principales"]
        rot = r["plano_rotado"]
        f = r["falla"]
        print(f"\n=== {nombre} ===")
        print(f"Entradas: sx={params['sigma_x']} {u}, sy={params['sigma_y']} {u}, txy={params['tau_xy']} {u}, theta={params['theta_deg']} deg, Sy={params['sy']} {u}")
        print(f"Circulo:  sigma_prom={c['sigma_prom']:.4f} {u}, R={c['radio']:.4f} {u}")
        print(f"Princip.: sigma_1={p['sigma_1']:.4f} {u}, sigma_2={p['sigma_2']:.4f} {u}, tau_max_plano={p['tau_max_plano']:.4f} {u}, tau_max_abs={p['tau_max_abs']:.4f} {u}")
        print(f"Angulos:  theta_p1={p['theta_p1_deg']:.4f} deg, theta_p2={p['theta_p2_deg']:.4f} deg, theta_s={p['theta_s_deg']:.4f} deg")
        print(f"Rotado:   sx'={rot['sigma_x_prima']:.4f} {u}, sy'={rot['sigma_y_prima']:.4f} {u}, txy'={rot['tau_xy_prima']:.4f} {u}")
        print(
            f"Falla:    sigma_VM={f['von_mises']['esfuerzo_equivalente']:.4f} {u} (n_VM={f['von_mises']['factor_seguridad']:.4f}, {f['von_mises']['estado']}) | "
            f"sigma_Tresca={f['tresca']['esfuerzo_equivalente']:.4f} {u} (n_Tresca={f['tresca']['factor_seguridad']:.4f}, {f['tresca']['estado']})"
        )


if __name__ == "__main__":
    if "--resumen" in sys.argv:
        imprimir_resumen_verificacion()
    else:
        unittest.main()
