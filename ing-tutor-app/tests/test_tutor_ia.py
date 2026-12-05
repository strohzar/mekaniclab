"""Pruebas unitarias para `core/tutor_ia.py`."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from google.genai import errors as genai_errors

from core.mohr import calcular_mohr_2d  # noqa: E402
from core.tutor_ia import (  # noqa: E402
    MODELO_POR_DEFECTO,
    MODELOS_RESPALDO,
    TutorIA,
    TutorIAError,
    TutorIANoConfiguradoError,
    api_key_configurada,
    obtener_api_key,
)


class _FakeModels:
    """Simulador mínimo de `client.models` para pruebas deterministas."""

    def __init__(self, respuesta_texto: str = "Explicación pedagógica de prueba.", error: Exception | None = None) -> None:
        self.respuesta_texto = respuesta_texto
        self.error = error
        self.llamadas: list[dict] = []

    def generate_content(self, *, model: str, contents, config) -> SimpleNamespace:
        self.llamadas.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.respuesta_texto)


class _FakeClient:
    """Simulador de `google.genai.Client`."""

    def __init__(self, respuesta_texto: str = "Explicación pedagógica de prueba.", error: Exception | None = None) -> None:
        self.models = _FakeModels(respuesta_texto=respuesta_texto, error=error)


class TestTutorIA(unittest.TestCase):
    """Valida lectura de clave, prompts con datos exactos y manejo de errores."""

    def test_deteccion_api_key_y_placeholders(self) -> None:
        self.assertIsNone(obtener_api_key(""))
        self.assertIsNone(obtener_api_key("   "))
        self.assertIsNone(obtener_api_key("tu_clave_aqui"))
        self.assertEqual(obtener_api_key("  AIzaFakeKey123  "), "AIzaFakeKey123")
        self.assertFalse(api_key_configurada("tu_clave_aqui"))
        self.assertTrue(api_key_configurada("AIzaFakeKey123"))

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with patch("core.tutor_ia.cargar_entorno"):
                tutor_sin_clave = TutorIA()
                self.assertFalse(tutor_sin_clave.esta_disponible())
                with self.assertRaises(TutorIANoConfiguradoError):
                    tutor_sin_clave.explicar_estado(calcular_mohr_2d(50.0, -10.0, 40.0))

    def test_explicar_estado_inyecta_datos_deterministas_y_modelo_correcto(self) -> None:
        resultado = calcular_mohr_2d(50.0, -10.0, 40.0, theta_deg=30.0, sy=250.0, unidades="MPa")
        cliente_falso = _FakeClient(respuesta_texto="El estado muestra σ1 = 70 MPa y es seguro.")
        tutor = TutorIA(cliente=cliente_falso)

        self.assertEqual(tutor.modelo, "gemini-4-hydrogen")
        self.assertEqual(MODELO_POR_DEFECTO, "gemini-4-hydrogen")
        self.assertTrue(tutor.esta_disponible())

        texto = tutor.explicar_estado(resultado)
        self.assertIn("70 MPa", texto)
        self.assertEqual(len(cliente_falso.models.llamadas), 1)

        llamada = cliente_falso.models.llamadas[0]
        self.assertEqual(llamada["model"], "gemini-4-hydrogen")
        self.assertIn("Python calcula", llamada["config"].system_instruction)
        self.assertIn('"sigma_1": 70.0', llamada["contents"])
        self.assertIn('"factor_seguridad": 2.5', llamada["contents"])

    def test_responder_pregunta_contextual_con_historial(self) -> None:
        resultado = calcular_mohr_2d(12.0, 6.0, 4.0, theta_deg=0.0, sy=42.0, unidades="ksi")
        cliente_falso = _FakeClient(respuesta_texto="Porque σ1 y σ2 son positivos y σ3 = 0 entra en Tresca.")
        tutor = TutorIA(cliente=cliente_falso)

        historial = [
            {"role": "user", "content": "¿Cuál es el cortante máximo absoluto?"},
            {"role": "assistant", "content": "Es 7.00 ksi considerando σ3 = 0."},
        ]
        respuesta = tutor.responder_pregunta(
            resultado,
            "¿Por qué Tresca usa 14 ksi en vez de 10 ksi?",
            historial=historial,
        )

        self.assertIn("Tresca", respuesta)
        contenidos = cliente_falso.models.llamadas[0]["contents"]
        self.assertEqual(len(contenidos), 5)
        self.assertEqual(contenidos[0].role, "user")
        self.assertIn('"tau_max_abs": 7.0', contenidos[0].parts[0].text)
        self.assertEqual(contenidos[2].role, "user")
        self.assertEqual(contenidos[3].role, "model")
        self.assertEqual(contenidos[4].role, "user")
        self.assertIn("14 ksi", contenidos[4].parts[0].text)

        with self.assertRaises(ValueError):
            tutor.responder_pregunta(resultado, "   ")

    def test_manejo_errores_respuesta_vacia_y_excepcion_red(self) -> None:
        resultado = calcular_mohr_2d(50.0, -10.0, 40.0)

        tutor_vacio = TutorIA(cliente=_FakeClient(respuesta_texto="   "))
        with self.assertRaises(TutorIAError):
            tutor_vacio.explicar_estado(resultado)

        tutor_error = TutorIA(cliente=_FakeClient(error=ConnectionError("Sin red")))
        with self.assertRaises(TutorIAError) as ctx:
            tutor_error.explicar_estado(resultado)
        self.assertIn("ConnectionError", str(ctx.exception))

    def test_reintento_y_respaldo_automatico_ante_503(self) -> None:
        resultado = calcular_mohr_2d(50.0, -10.0, 40.0)
        error_503 = genai_errors.APIError(503, {"error": {"code": 503, "message": "Service Unavailable"}}, None)

        class _FakeModelsConRespaldo:
            def __init__(self, modelos_ok: set[str]) -> None:
                self.modelos_ok = modelos_ok
                self.llamadas: list[str] = []

            def generate_content(self, *, model: str, contents, config) -> SimpleNamespace:
                self.llamadas.append(model)
                if model not in self.modelos_ok:
                    raise error_503
                return SimpleNamespace(text="Explicación desde modelo de respaldo.")

        cliente_respaldo = SimpleNamespace(models=_FakeModelsConRespaldo({"gemini-4-carbon"}))
        tutor = TutorIA(cliente=cliente_respaldo, reintentos_transitorios=1, espera_reintento=0.0)
        texto = tutor.explicar_estado(resultado)

        self.assertIn("respaldo", texto)
        self.assertEqual(tutor.ultimo_modelo_usado, "gemini-4-carbon")
        self.assertEqual(
            cliente_respaldo.models.llamadas,
            ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-4-carbon"],
        )

        cliente_todo_503 = SimpleNamespace(models=_FakeModelsConRespaldo(set()))
        tutor_caido = TutorIA(cliente=cliente_todo_503, reintentos_transitorios=0, espera_reintento=0.0)
        with self.assertRaises(TutorIAError) as ctx:
            tutor_caido.explicar_estado(resultado)
        self.assertIn("503", str(ctx.exception))
        self.assertEqual(
            len(cliente_todo_503.models.llamadas),
            1 + len(MODELOS_RESPALDO),
        )

    def test_prioridad_api_key_sesion_secrets_y_env(self) -> None:
        class _FakeSecrets:
            def __init__(self, data: dict[str, str] | None = None, error: Exception | None = None) -> None:
                self._data = data or {}
                self._error = error

            def get(self, key: str, default: str = "") -> str:
                if self._error is not None:
                    raise self._error
                return self._data.get(key, default)

        # 1. Parámetro explícito (barra lateral) prevalece sobre st.secrets y entorno/.env
        fake_st_con_clave = SimpleNamespace(secrets=_FakeSecrets({"GEMINI_API_KEY": "clave_secrets_cloud"}))
        with patch.dict(sys.modules, {"streamlit": fake_st_con_clave}):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "clave_env_local"}, clear=False):
                self.assertEqual(obtener_api_key("  clave_sesion_usuario  "), "clave_sesion_usuario")

                # 2. Sin parámetro de sesión, st.secrets prevalece sobre entorno/.env
                self.assertEqual(obtener_api_key(), "clave_secrets_cloud")

        # 3. Si st.secrets falla por ausencia de secrets.toml, cae limpiamente a entorno/.env
        fake_st_sin_archivo = SimpleNamespace(secrets=_FakeSecrets(error=FileNotFoundError("sin secrets.toml")))
        with patch.dict(sys.modules, {"streamlit": fake_st_sin_archivo}):
            with patch.dict(os.environ, {"GEMINI_API_KEY": "clave_env_local"}, clear=False):
                with patch("core.tutor_ia.cargar_entorno"):
                    self.assertEqual(obtener_api_key(), "clave_env_local")

            # 4. Sin ninguna fuente configurada retorna None y TutorIA no queda bloqueado con excepción
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                with patch("core.tutor_ia.cargar_entorno"):
                    self.assertIsNone(obtener_api_key())
                    self.assertFalse(TutorIA().esta_disponible())


if __name__ == "__main__":
    unittest.main()
