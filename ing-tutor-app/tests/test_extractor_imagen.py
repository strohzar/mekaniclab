"""Pruebas unitarias para `core/extractor_imagen.py`."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from google.genai import errors as genai_errors  # noqa: E402

from core.extractor_imagen import (  # noqa: E402
    MAX_DIMENSION_PX,
    MAX_IMAGENES,
    MODELO_EXTRACTOR_POR_DEFECTO,
    MODELOS_RESPALDO_EXTRACTOR,
    TAMANO_MAX_BYTES,
    TAMANO_TOTAL_MAX_BYTES,
    ExtractorImagen,
    ExtractorImagenError,
    calcular_hash_imagenes,
    normalizar_extraccion,
    optimizar_imagen_bytes,
    preparar_estado_cilindro_para_ui,
    preparar_estado_mohr_para_ui,
    validar_imagen_bytes,
)
from core.tutor_ia import MODELO_POR_DEFECTO, TutorIA, TutorIANoConfiguradoError  # noqa: E402


class _FakeVisionModels:
    """Simulador de `client.models` para pruebas multimodales sin red."""

    def __init__(self, respuestas: list[str] | None = None, fallar_503_en: set[str] | None = None) -> None:
        self.respuestas = respuestas or ["{}"]
        self.fallar_503_en = fallar_503_en or set()
        self.llamadas: list[dict] = []

    def generate_content(self, *, model: str, contents, config) -> SimpleNamespace:
        self.llamadas.append({"model": model, "contents": contents, "config": config})
        if model in self.fallar_503_en:
            raise genai_errors.APIError(
                503,
                {"error": {"code": 503, "message": "Service Unavailable"}},
                None,
            )
        texto = self.respuestas[0] if len(self.respuestas) == 1 else self.respuestas.pop(0)
        return SimpleNamespace(text=texto)


class _FakeVisionClient:
    """Simulador de `google.genai.Client`."""

    def __init__(self, respuestas: list[str] | None = None, fallar_503_en: set[str] | None = None) -> None:
        self.models = _FakeVisionModels(respuestas=respuestas, fallar_503_en=fallar_503_en)


class TestExtractorImagen(unittest.TestCase):
    """Valida lectura multimodal, esquema estricto, normalización y manejo sin API key."""

    def test_validacion_bytes_y_mime_types(self) -> None:
        self.assertEqual(validar_imagen_bytes(b"\x89PNG\r\n\x1a\n", nombre_archivo="fig.png"), "image/png")
        self.assertEqual(validar_imagen_bytes(b"jpg", mime_type="image/jpg"), "image/jpeg")
        self.assertEqual(validar_imagen_bytes(b"webp", nombre_archivo="captura.webp"), "image/webp")

        with self.assertRaises(ValueError):
            validar_imagen_bytes(b"", nombre_archivo="vacio.png")
        with self.assertRaises(ValueError):
            validar_imagen_bytes(b"pdf", nombre_archivo="doc.pdf")
        with self.assertRaises(ValueError):
            validar_imagen_bytes(b"x" * (TAMANO_MAX_BYTES + 1), nombre_archivo="grande.png")

    def test_comportamiento_sin_gemini_api_key(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with patch("core.tutor_ia.cargar_entorno"):
                extractor = ExtractorImagen()
                self.assertFalse(extractor.esta_disponible())
                with self.assertRaises(TutorIANoConfiguradoError):
                    extractor.extraer_desde_bytes(b"img", nombre_archivo="problema.png")

    def test_extraccion_mohr_con_conversion_psi_a_ksi(self) -> None:
        payload = {
            "tipo_problema": "mohr_2d",
            "enunciado_resumen": "Elemento plano bajo 12000 psi en x, -4000 psi en y y 3000 psi cortante.",
            "unidad_esfuerzo_original": "psi",
            "confianza": "alta",
            "dudas_o_ilegibles": [],
            "material": {"nombre": "Acero A36", "sy": 36000.0},
            "mohr_2d": {
                "sigma_x": 12000.0,
                "sigma_y": -4000.0,
                "tau_xy": 3000.0,
                "theta_deg": 25.0,
                "notas_signos": "Flecha +x en tracción, -y en compresión, cortante positivo hacia arriba en +x.",
            },
        }
        cliente = _FakeVisionClient(respuestas=[json.dumps(payload)])
        extractor = ExtractorImagen(cliente=cliente)

        self.assertTrue(extractor.esta_disponible())
        res = extractor.extraer_desde_bytes(
            b"\x89PNGfake",
            nombre_archivo="beer_7_12.png",
            contexto_usuario="Usar convención estándar",
        )

        self.assertEqual(res["tipo_problema"], "mohr_2d")
        self.assertEqual(res["unidades_app"], "ksi")
        self.assertEqual(res["unidad_original"], "psi")
        self.assertEqual(res["modelo_usado"], MODELO_EXTRACTOR_POR_DEFECTO)
        self.assertEqual(ExtractorImagen().modelo, "gemini-3.8-flash")
        self.assertEqual(TutorIA().modelo, "gemini-4-hydrogen")
        self.assertEqual(MODELO_POR_DEFECTO, "gemini-4-hydrogen")
        self.assertAlmostEqual(res["mohr_2d"]["sigma_x"], 12.0, places=9)
        self.assertAlmostEqual(res["mohr_2d"]["sigma_y"], -4.0, places=9)
        self.assertAlmostEqual(res["mohr_2d"]["tau_xy"], 3.0, places=9)
        self.assertAlmostEqual(res["mohr_2d"]["theta_deg"], 25.0, places=9)
        self.assertAlmostEqual(res["material"]["sy"], 36.0, places=9)
        self.assertEqual(res["campos_faltantes"], [])
        self.assertTrue(any("Conversión automática" in av for av in res["advertencias"]))

        # Verificar que se envió Part multimodal + JSON schema estricto con temperatura 0
        llamada = cliente.models.llamadas[0]
        self.assertEqual(llamada["model"], MODELO_EXTRACTOR_POR_DEFECTO)
        self.assertEqual(llamada["config"].response_mime_type, "application/json")
        self.assertEqual(llamada["config"].temperature, 0.0)
        self.assertEqual(llamada["contents"][1].inline_data.mime_type, "image/png")

        estado_ui = preparar_estado_mohr_para_ui(res)
        self.assertEqual(estado_ui["unidades"], "ksi")
        self.assertTrue(estado_ui["usar_sy"])
        self.assertAlmostEqual(estado_ui["sy"], 36.0, places=9)

    def test_campos_ilegibles_angulo_fuera_de_rango_y_respaldo_503(self) -> None:
        payload_con_fences = """```json
        {
          "tipo_problema": "mohr_2d",
          "enunciado_resumen": "Cortante borroso en captura.",
          "unidad_esfuerzo_original": "MPa",
          "confianza": "baja",
          "dudas_o_ilegibles": ["El valor de τxy está parcialmente cortado."],
          "mohr_2d": {
            "sigma_x": 80.0,
            "sigma_y": 20.0,
            "tau_xy": null,
            "theta_deg": 120.0
          }
        }
        ```"""
        cliente = _FakeVisionClient(
            respuestas=[payload_con_fences],
            fallar_503_en={MODELO_EXTRACTOR_POR_DEFECTO},
        )
        extractor = ExtractorImagen(
            cliente=cliente,
            reintentos_transitorios=0,
            espera_reintento=0.0,
        )

        res = extractor.extraer_desde_bytes(b"jpgbytes", mime_type="image/jpeg")
        self.assertEqual(res["modelo_usado"], MODELOS_RESPALDO_EXTRACTOR[0])
        self.assertEqual(res["campos_faltantes"], ["tau_xy"])
        self.assertIsNone(res["mohr_2d"]["tau_xy"])
        self.assertAlmostEqual(res["mohr_2d"]["theta_deg"], -60.0, places=9)
        self.assertGreaterEqual(len(res["advertencias"]), 4)

        estado_ui = preparar_estado_mohr_para_ui(res)
        self.assertFalse(estado_ui["usar_sy"])
        self.assertEqual(estado_ui["tau_xy"], 0.0)
        self.assertAlmostEqual(estado_ui["theta_deg"], -60.0, places=9)

    def test_json_invalido_y_esquemas_futuros(self) -> None:
        extractor_malo = ExtractorImagen(cliente=_FakeVisionClient(respuestas=["no es json"]))
        with self.assertRaises(ExtractorImagenError):
            extractor_malo.extraer_desde_bytes(b"png", nombre_archivo="x.png")

        cilindro = normalizar_extraccion(
            {
                "tipo_problema": "cilindro_presion",
                "enunciado_resumen": "Tanque cilíndrico con p_i = 15000 kPa.",
                "unidad_esfuerzo_original": "kPa",
                "confianza": "alta",
                "cilindro_presion": {
                    "radio_interno": 0.1,
                    "espesor": 0.008,
                    "unidad_longitud": "m",
                    "presion_interna": 15000.0,
                    "extremos_cerrados": True,
                },
            }
        )
        self.assertEqual(cilindro["tipo_problema"], "cilindro_presion")
        self.assertEqual(cilindro["unidades_app"], "MPa")
        self.assertAlmostEqual(cilindro["cilindro_presion"]["presion_interna"], 15.0, places=9)
        self.assertAlmostEqual(cilindro["cilindro_presion"]["radio_interno"], 100.0, places=9)
        self.assertAlmostEqual(cilindro["cilindro_presion"]["espesor"], 8.0, places=9)
        self.assertAlmostEqual(cilindro["cilindro_presion"]["radio_externo"], 108.0, places=9)

        estado_cil = preparar_estado_cilindro_para_ui(cilindro)
        self.assertAlmostEqual(estado_cil["r_i"], 100.0, places=9)
        self.assertAlmostEqual(estado_cil["espesor"], 8.0, places=9)
        self.assertAlmostEqual(estado_cil["p_i"], 15.0, places=9)

        viga = normalizar_extraccion(
            {
                "tipo_problema": "viga_eje",
                "enunciado_resumen": "Viga simplemente apoyada de 4 m con carga puntual.",
                "unidad_esfuerzo_original": "MPa",
                "confianza": "media",
                "viga_eje": {
                    "longitud": 4.0,
                    "unidad_longitud": "m",
                    "descripcion_apoyos": "Pasador en x=0, rodillo en x=4",
                    "descripcion_cargas": "P=10 kN hacia abajo en x=2",
                },
            }
        )
        self.assertEqual(viga["tipo_problema"], "viga_eje")
        self.assertEqual(viga["viga_eje"]["longitud"], 4.0)

    def test_extraccion_multi_imagen_y_limites(self) -> None:
        payload = {
            "tipo_problema": "mohr_2d",
            "enunciado_resumen": "Enunciado en imagen 1 y propiedades del acero en imagen 2.",
            "unidad_esfuerzo_original": "MPa",
            "confianza": "alta",
            "material": {"nombre": "Acero 1020", "sy": 350.0},
            "mohr_2d": {"sigma_x": 60.0, "sigma_y": -20.0, "tau_xy": 30.0, "theta_deg": 15.0},
        }
        cliente = _FakeVisionClient(respuestas=[json.dumps(payload)])
        extractor = ExtractorImagen(cliente=cliente)

        res = extractor.extraer_desde_imagenes(
            [
                (b"\x89PNGimg1", "enunciado.png", "image/png"),
                (b"JPEGimg2", "tabla_material.jpg", "image/jpeg"),
            ],
            contexto_usuario="Imagen 2 contiene el Sy del acero.",
        )

        self.assertEqual(res["num_imagenes"], 2)
        self.assertAlmostEqual(res["material"]["sy"], 350.0, places=9)
        partes = cliente.models.llamadas[0]["contents"]
        # 2 etiquetas + 2 imágenes + 1 prompt final = 5 partes
        self.assertEqual(len(partes), 5)
        self.assertEqual(partes[1].inline_data.mime_type, "image/png")
        self.assertEqual(partes[3].inline_data.mime_type, "image/jpeg")

        with self.assertRaises(ValueError):
            extractor.extraer_desde_imagenes([])
        with self.assertRaises(ValueError):
            extractor.extraer_desde_imagenes(
                [(b"a", f"img_{i}.png", "image/png") for i in range(MAX_IMAGENES + 1)]
            )
        # 3 imágenes de 11 MB cada una superan TAMANO_TOTAL_MAX_BYTES (30 MB) aunque cada una < 15 MB
        bloque_11mb = b"x" * (11 * 1024 * 1024)
        self.assertGreater(3 * len(bloque_11mb), TAMANO_TOTAL_MAX_BYTES)
        with self.assertRaises(ValueError):
            extractor.extraer_desde_imagenes(
                [
                    (bloque_11mb, "1.png", "image/png"),
                    (bloque_11mb, "2.png", "image/png"),
                    (bloque_11mb, "3.png", "image/png"),
                ]
            )

    def test_compresion_pillow_y_hash_sha256(self) -> None:
        # Imagen grande 2400x1600 RGBA PNG -> debe comprimirse a WEBP/JPEG <= 1400 px
        img_grande = Image.new("RGBA", (2400, 1600), (240, 245, 255, 200))
        buf_grande = io.BytesIO()
        img_grande.save(buf_grande, format="PNG")
        bytes_orig = buf_grande.getvalue()

        bytes_webp, mime_webp = optimizar_imagen_bytes(bytes_orig, "image/png", formato="WEBP")
        self.assertEqual(mime_webp, "image/webp")
        self.assertLess(len(bytes_webp), len(bytes_orig))
        with Image.open(io.BytesIO(bytes_webp)) as img_opt:
            self.assertEqual(img_opt.size, (MAX_DIMENSION_PX, 933))

        bytes_jpeg, mime_jpeg = optimizar_imagen_bytes(bytes_orig, "image/png", formato="JPEG")
        self.assertEqual(mime_jpeg, "image/jpeg")
        with Image.open(io.BytesIO(bytes_jpeg)) as img_jpg:
            self.assertEqual(img_jpg.size, (MAX_DIMENSION_PX, 933))
            self.assertEqual(img_jpg.mode, "RGB")

        # Imagen pequeña (640x480) no debe agrandarse
        img_peq = Image.new("RGB", (640, 480), (255, 255, 255))
        buf_peq = io.BytesIO()
        img_peq.save(buf_peq, format="PNG")
        bytes_peq_opt, _ = optimizar_imagen_bytes(buf_peq.getvalue(), "image/png")
        with Image.open(io.BytesIO(bytes_peq_opt)) as img_chk:
            self.assertEqual(img_chk.size, (640, 480))

        # Integración completa: ExtractorImagen envía la versión comprimida en WEBP
        payload = {
            "tipo_problema": "mohr_2d",
            "enunciado_resumen": "Captura 2400x1600.",
            "unidad_esfuerzo_original": "MPa",
            "confianza": "alta",
            "mohr_2d": {"sigma_x": 40.0, "sigma_y": 10.0, "tau_xy": 20.0},
        }
        cliente = _FakeVisionClient(respuestas=[json.dumps(payload)])
        extractor = ExtractorImagen(cliente=cliente)
        extractor.extraer_desde_bytes(bytes_orig, nombre_archivo="captura.png")
        parte_img = cliente.models.llamadas[0]["contents"][1]
        self.assertEqual(parte_img.inline_data.mime_type, "image/webp")
        self.assertLess(len(parte_img.inline_data.data), len(bytes_orig))

        # SHA-256 determinista, sensible a contexto y sin colisiones de frontera
        h1 = calcular_hash_imagenes([(b"ab", "1.png", "image/png"), (b"c", "2.png", "image/png")], contexto_usuario="MPa")
        h2 = calcular_hash_imagenes([(b"ab", "otro.png", "image/png"), (b"c", "2.png", "image/png")], contexto_usuario="  MPa  ")
        h_col = calcular_hash_imagenes([(b"a", "1.png", "image/png"), (b"bc", "2.png", "image/png")], contexto_usuario="MPa")
        h_ctx = calcular_hash_imagenes([(b"ab", "1.png", "image/png"), (b"c", "2.png", "image/png")], contexto_usuario="ksi")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h_col)
        self.assertNotEqual(h1, h_ctx)

    def test_cache_sha256_en_app_evita_reprocesar(self) -> None:
        import streamlit as st
        import app as app_mod

        payload = {
            "tipo_problema": "mohr_2d",
            "enunciado_resumen": "Ejercicio cacheado.",
            "unidad_esfuerzo_original": "MPa",
            "confianza": "alta",
            "mohr_2d": {"sigma_x": 50.0, "sigma_y": -10.0, "tau_xy": 40.0},
        }
        cliente = _FakeVisionClient(respuestas=[json.dumps(payload), json.dumps(payload)])
        extractor = ExtractorImagen(cliente=cliente)

        class _FakeArchivo:
            def __init__(self, data: bytes, name: str, mime: str) -> None:
                self._data = data
                self.name = name
                self.type = mime

            def getvalue(self) -> bytes:
                return self._data

        archivos = [_FakeArchivo(b"\x89PNGmismaimagen", "problema.png", "image/png")]
        st.session_state["cache_extracciones_sha256"] = {}

        # Primera lectura -> llama a la API (1 llamada)
        app_mod._ejecutar_extraccion_imagenes(extractor, archivos, "en MPa")
        self.assertEqual(len(cliente.models.llamadas), 1)
        self.assertFalse(st.session_state["extraccion_pendiente"]["desde_cache"])

        # Segunda lectura idéntica -> acierta caché SHA-256 (sigue en 1 llamada)
        app_mod._ejecutar_extraccion_imagenes(extractor, archivos, "en MPa")
        self.assertEqual(len(cliente.models.llamadas), 1)
        self.assertTrue(st.session_state["extraccion_pendiente"]["desde_cache"])

        # Re-lectura forzada -> vuelve a llamar a la API (2 llamadas)
        app_mod._ejecutar_extraccion_imagenes(extractor, archivos, "en MPa", forzar_relectura=True)
        self.assertEqual(len(cliente.models.llamadas), 2)
        self.assertFalse(st.session_state["extraccion_pendiente"]["desde_cache"])


if __name__ == "__main__":
    unittest.main()
