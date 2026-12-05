"""Tutor pedagógico de IA para Mecánica de Materiales usando `google-genai`.

Regla de oro de la arquitectura:
Python calcula de forma determinista (`core/mohr.py`) y la IA explica los resultados
ya calculados, sin ejecutar ni reinterpretar operaciones matemáticas por su cuenta.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

MODELO_POR_DEFECTO: str = "gemini-4-hydrogen"
MODELOS_RESPALDO: tuple[str, ...] = (
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
)
_CODIGOS_TRANSITORIOS: frozenset[int] = frozenset({500, 502, 503, 504})
_PLACEHOLDERS_INVALIDOS: frozenset[str] = frozenset({"", "tu_clave_aqui", "your_api_key_here"})
_APP_ROOT = Path(__file__).resolve().parent.parent

_PROMPT_SISTEMA_PROFESOR: str = """Eres un profesor universitario senior de Mecánica de Materiales y Diseño Mecánico, claro, cercano y riguroso.

Reglas estrictas:
1. REGLA DE ORO (Python calcula, la IA explica): Todos los valores numéricos recibidos en el JSON fueron calculados de forma exacta y determinista por Python/NumPy. NUNCA los recalcules ni los contradigas; cítalos exactamente como aparecen en el JSON.
2. CONVENCIÓN DE SIGNOS USADA EN LA APP (Hibbeler / Shigley):
   - σx, σy > 0 representan tracción; σx, σy < 0 representan compresión.
   - τxy > 0 apunta hacia arriba en la cara +x (par antihorario en las caras x).
   - θ > 0 es rotación antihoraria (CCW) desde el eje x hacia x'.
   - En el Círculo de Mohr, el eje vertical τ apunta positivo hacia abajo, ubicando X = (σx, τxy) y Y = (σy, -τxy).
3. Responde siempre en español, usando formato Markdown limpio y ecuaciones en LaTeX ($...$ o $$...$$) cuando ayuden a la comprensión física.
4. No inventes propiedades del material ni dimensiones geométricas que no estén en el JSON."""


class TutorIAError(RuntimeError):
    """Error controlado durante la comunicación con el servicio de IA."""


class TutorIANoConfiguradoError(TutorIAError):
    """Se lanza cuando falta una GEMINI_API_KEY válida."""


def cargar_entorno() -> None:
    """Carga variables de entorno desde `ing-tutor-app/.env` si existe, sin sobrescribir."""
    env_local = _APP_ROOT / ".env"
    if env_local.exists():
        load_dotenv(dotenv_path=env_local, override=False)
    load_dotenv(override=False)


def _leer_api_key_streamlit_secrets() -> str | None:
    """Lee `GEMINI_API_KEY` desde `st.secrets` en Streamlit Cloud sin fallar en local."""
    try:
        import streamlit as st
    except Exception:
        return None

    try:
        candidata = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return None

    if not isinstance(candidata, str):
        return None
    limpia = candidata.strip()
    if limpia in _PLACEHOLDERS_INVALIDOS:
        return None
    return limpia


def obtener_api_key(api_key: str | None = None) -> str | None:
    """Obtiene la GEMINI_API_KEY válida por prioridad: parámetro > st.secrets > entorno/.env."""
    if api_key is not None:
        limpia = str(api_key).strip()
        if limpia in _PLACEHOLDERS_INVALIDOS:
            return None
        return limpia

    clave_secrets = _leer_api_key_streamlit_secrets()
    if clave_secrets is not None:
        return clave_secrets

    cargar_entorno()
    candidata = os.getenv("GEMINI_API_KEY", "")
    limpia = candidata.strip()
    if limpia in _PLACEHOLDERS_INVALIDOS:
        return None
    return limpia


def api_key_configurada(api_key: str | None = None) -> bool:
    """Indica si existe una clave GEMINI_API_KEY utilizable."""
    return obtener_api_key(api_key) is not None


class TutorIA:
    """Cliente pedagógico sobre `google-genai` conectado al modelo `gemini-4-hydrogen`."""

    def __init__(
        self,
        modelo: str = MODELO_POR_DEFECTO,
        api_key: str | None = None,
        cliente: Any | None = None,
        modelos_respaldo: tuple[str, ...] = MODELOS_RESPALDO,
        reintentos_transitorios: int = 1,
        espera_reintento: float = 0.8,
    ) -> None:
        self.modelo = modelo
        self._api_key = obtener_api_key(api_key)
        self._cliente = cliente
        self.modelos_respaldo = tuple(m for m in modelos_respaldo if m != modelo)
        self.reintentos_transitorios = max(0, int(reintentos_transitorios))
        self.espera_reintento = max(0.0, float(espera_reintento))
        self.ultimo_modelo_usado: str | None = None

    def esta_disponible(self) -> bool:
        """Devuelve True si hay cliente inyectado o GEMINI_API_KEY configurada."""
        return self._cliente is not None or self._api_key is not None

    def _asegurar_cliente(self) -> Any:
        """Inicializa de forma perezosa el cliente oficial `genai.Client`."""
        if self._cliente is not None:
            return self._cliente
        if self._api_key is None:
            raise TutorIANoConfiguradoError(
                "No se encontró GEMINI_API_KEY. Puedes pegarla en la barra lateral (🔑 API Key Gemini), "
                "configurarla en Settings → Secrets de Streamlit Cloud o en `ing-tutor-app/.env`."
            )
        self._cliente = genai.Client(api_key=self._api_key)
        return self._cliente

    @staticmethod
    def _serializar_estado(resultado: dict[str, Any]) -> str:
        """Serializa el diccionario determinista de `core/mohr.py` en JSON legible."""
        return json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False)

    def _invocar_modelo(self, cliente: Any, modelo: str, contents: Any, config: types.GenerateContentConfig) -> Any:
        """Invoca un modelo específico con reintentos ante errores transitorios (503/5xx)."""
        ultimo_error: Exception | None = None
        for intento in range(self.reintentos_transitorios + 1):
            try:
                return cliente.models.generate_content(
                    model=modelo,
                    contents=contents,
                    config=config,
                )
            except genai_errors.APIError as exc:
                ultimo_error = exc
                codigo = getattr(exc, "code", None)
                if codigo in _CODIGOS_TRANSITORIOS and intento < self.reintentos_transitorios:
                    if self.espera_reintento > 0.0:
                        time.sleep(self.espera_reintento * (intento + 1))
                    continue
                raise
        raise ultimo_error  # pragma: no cover

    def generar_contenido(self, contents: Any, config: types.GenerateContentConfig) -> str:
        """Invoca `generate_content` con la configuración dada y respaldo automático ante 503."""
        cliente = self._asegurar_cliente()
        candidatos = (self.modelo, *self.modelos_respaldo)
        respuesta = None
        ultimo_api_error: genai_errors.APIError | None = None

        for idx, modelo_actual in enumerate(candidatos):
            try:
                respuesta = self._invocar_modelo(cliente, modelo_actual, contents, config)
                self.ultimo_modelo_usado = modelo_actual
                break
            except genai_errors.APIError as exc:
                ultimo_api_error = exc
                codigo = getattr(exc, "code", None)
                if codigo in (401, 403):
                    raise TutorIAError(
                        "La clave `GEMINI_API_KEY` fue rechazada o no tiene permisos para este modelo."
                    ) from exc
                if codigo == 429:
                    raise TutorIAError(
                        "Se alcanzó temporalmente el límite de solicitudes o cuota de la API. "
                        "Intenta nuevamente en unos segundos."
                    ) from exc
                # Si el servidor está saturado (503/5xx) o el modelo de respaldo no existe (404), probar el siguiente
                if codigo in _CODIGOS_TRANSITORIOS or (idx > 0 and codigo == 404):
                    continue
                raise TutorIAError(
                    f"El servicio de Gemini devolvió un error (código {codigo or 'desconocido'})."
                ) from exc
            except TutorIAError:
                raise
            except Exception as exc:
                raise TutorIAError(
                    f"No se pudo obtener respuesta del Tutor IA ({type(exc).__name__}). "
                    "Verifica tu conexión a internet y tu clave en `.env`."
                ) from exc

        if respuesta is None:
            codigo = getattr(ultimo_api_error, "code", None)
            if codigo in _CODIGOS_TRANSITORIOS:
                raise TutorIAError(
                    "Los modelos de Gemini están temporalmente saturados (código 503). "
                    "Intenta nuevamente en unos segundos."
                ) from ultimo_api_error
            raise TutorIAError(
                f"El servicio de Gemini devolvió un error (código {codigo or 'desconocido'})."
            ) from ultimo_api_error

        texto = (getattr(respuesta, "text", None) or "").strip()
        if not texto:
            raise TutorIAError("El Tutor IA devolvió una respuesta vacía. Intenta reformular o reintentar.")
        return texto

    def _generar_texto(self, contents: Any) -> str:
        """Invoca `generar_contenido` con el prompt pedagógico de profesor."""
        config = types.GenerateContentConfig(
            system_instruction=_PROMPT_SISTEMA_PROFESOR,
            temperature=0.35,
        )
        return self.generar_contenido(contents, config)

    def explicar_estado(self, resultado: dict[str, Any]) -> str:
        """Genera una explicación didáctica completa del estado actual de esfuerzos y falla."""
        estado_json = self._serializar_estado(resultado)
        prompt = (
            "Analiza el siguiente estado de esfuerzos ya calculado por Python y explícaselo a un "
            "estudiante de ingeniería de forma clara, intuitiva y estructurada:\n\n"
            f"```json\n{estado_json}\n```\n\n"
            "Incluye exactamente estas secciones:\n"
            "1. **Sentido físico del estado de carga:** interpreta los signos de $\\sigma_x$, $\\sigma_y$ "
            "(tracción/compresión) y $\\tau_{xy}$.\n"
            "2. **Lectura del Círculo de Mohr y planos principales:** explica qué representan el centro "
            "$\\sigma_{\\text{prom}}$, el radio $R$, los esfuerzos principales $\\sigma_1, \\sigma_2$, "
            "$\\tau_{\\max,\\text{plano}}$ y $\\tau_{\\max,\\text{abs}}$ (destacando el rol de "
            "$\\sigma_3 = 0$ si $\\sigma_1$ y $\\sigma_2$ tienen el mismo signo o si es hidrostático).\n"
            "3. **Interpretación del plano rotado $\\theta$:** comenta cómo cambian $\\sigma_{x'}, \\sigma_{y'}, "
            "\\tau_{x'y'}$ respecto al elemento original.\n"
            "4. **Diagnóstico de diseño estático:** si `falla` está presente, explica por qué el componente "
            "es seguro o falla según Von Mises y Tresca y cuál es más conservador aquí; si `falla` es `null`, "
            "explica brevemente por qué faltaría $S_y$ para dictaminar fluencia.\n"
            "5. **Errores comunes de examen:** señala 2 o 3 equivocaciones típicas que cometen los "
            "estudiantes en este caso."
        )
        return self._generar_texto(prompt)

    def explicar_cilindro(self, resultado_cilindro: dict[str, Any]) -> str:
        """Genera una explicación didáctica sobre cilindros a presión (pared delgada / Lamé)."""
        estado_json = self._serializar_estado(resultado_cilindro)
        prompt = (
            "Analiza el siguiente resultado de un recipiente cilíndrico a presión ya calculado por "
            "Python y explícaselo a un estudiante de ingeniería de forma clara y estructurada:\n\n"
            f"```json\n{estado_json}\n```\n\n"
            "Incluye exactamente estas secciones:\n"
            "1. **Clasificación pared delgada vs. pared gruesa (Lamé):** comenta la relación "
            "$r_i / t$ y por qué se aplicó `teoria_aplicada`.\n"
            "2. **Distribución de esfuerzos a través del espesor:** interpreta los valores de "
            "$\\sigma_\\theta$, $\\sigma_r$, $\\sigma_z$ y $\\tau_{\\theta z}$ entre la pared interna "
            "$r_i$ y la pared externa $r_o$ (señalando si $\\sigma_r$ es compresión en $r_i$).\n"
            "3. **Punto crítico y conexión con el Círculo de Mohr:** explica por qué `punto_critico` "
            "ocurre en esa ubicación y cómo se representa en el Círculo de Mohr.\n"
            "4. **Diagnóstico de falla estática 3D:** si `falla_3d` está presente, explica los "
            "factores de seguridad por Von Mises y Tresca; si es `null`, indica qué faltaría $S_y$.\n"
            "5. **Errores comunes de examen:** menciona 2 o 3 equivocaciones frecuentes (ej. usar "
            "pared delgada con $r_i/t < 10$, olvidar $\\sigma_r = -p_i$ en $r_i$ o extremos abiertos)."
        )
        return self._generar_texto(prompt)

    def explicar_viga(self, resultado_viga: dict[str, Any]) -> str:
        """Genera una explicación didáctica sobre vigas/ejes con ecuaciones de singularidad."""
        estado_json = self._serializar_estado(resultado_viga)
        prompt = (
            "Analiza el siguiente resultado de viga/eje y esfuerzos combinados ya calculado por "
            "Python y explícaselo a un estudiante de ingeniería de forma clara y estructurada:\n\n"
            f"```json\n{estado_json}\n```\n\n"
            "Incluye exactamente estas secciones:\n"
            "1. **Equilibrio y reacciones:** comenta las reacciones calculadas en los apoyos.\n"
            "2. **Lectura física de las ecuaciones de singularidad (Macaulay):** explica cómo "
            "varían $V(x)$, $M(x)$, $N(x)$ y $T(x)$ y qué significan los saltos y pendientes.\n"
            "3. **Por qué $(x_{\\text{crit}}, y_{\\text{crit}})$ es el punto crítico:** compara "
            "fibra extrema, eje neutro y unión alma–patín (si es perfil I) o combinación "
            "cortante + torsión (si es eje circular), e interpreta $(\\sigma_x, \\tau_{xy})$.\n"
            "4. **Diagnóstico de falla estática (Von Mises vs Tresca):** interpreta los factores "
            "de seguridad del Círculo de Mohr resultante o indica qué faltaría $S_y$ si es `null`.\n"
            "5. **Errores comunes de examen:** menciona 2 o 3 equivocaciones frecuentes (ej. signos "
            "de momentos concentrados en Macaulay, olvidar el punto alma–patín en perfiles I o "
            "evaluar solo $M_{\\max}$ ignorando cortante/torsión)."
        )
        return self._generar_texto(prompt)

    def explicar_combinado_3d(self, resultado_3d: dict[str, Any]) -> str:
        """Genera una explicación didáctica del análisis vectorial 3D y esfuerzos en el punto H."""
        estado_json = self._serializar_estado(resultado_3d)
        prompt = (
            "Analiza el siguiente resultado de Esfuerzos Combinados en 3D ya calculado de forma "
            "determinista por Python y explícaselo a un estudiante de ingeniería:\n\n"
            f"```json\n{estado_json}\n```\n\n"
            "Incluye exactamente estas secciones:\n"
            "1. **Descomposición vectorial 3D y momento en el corte:** explica el vector fuerza "
            "$\\vec{F}$, el vector posición $\\vec{r}$ desde el centroide del corte hasta el punto de "
            "aplicación y cómo se obtiene $\\vec{M} = \\sum (\\vec{r}_i \\times \\vec{F}_i)$.\n"
            "2. **Fuerzas internas en la base local del corte:** interpreta la carga axial $F_a$, "
            "los cortantes transversales $(V_1, V_2)$, el par torsor $T$ y los momentos flectores $(M_1, M_2)$.\n"
            "3. **Esfuerzos en el punto evaluado $H$:** justifica los signos de $\\sigma$ (axial $\\pm$ flexión) "
            "y cómo se superponen vectorialmente los cortantes por torsión y cortante transversal para obtener $\\tau$.\n"
            "4. **Círculo de Mohr 2D y seguridad estática (Von Mises vs Tresca):** interpreta $\\sigma_1, \\sigma_2, "
            "\\tau_{\\max}$ y los factores de seguridad (o menciona qué faltaría $S_y$ si es `null`).\n"
            "5. **Errores comunes de examen:** menciona 2 o 3 equivocaciones frecuentes (ej. tomar $\\vec{r}$ "
            "en sentido contrario al producto $\\vec{r}\\times\\vec{F}$, olvidar la regla de la mano derecha para "
            "el signo de flexión/torsión, o sumar cortantes sin verificar si coinciden en el mismo eje)."
        )
        return self._generar_texto(prompt)

    def responder_pregunta(
        self,
        resultado: dict[str, Any],
        pregunta: str,
        historial: list[dict[str, str]] | None = None,
    ) -> str:
        """Responde una duda puntual del estudiante anclada en el ejercicio actual y el historial."""
        pregunta_limpia = (pregunta or "").strip()
        if not pregunta_limpia:
            raise ValueError("La pregunta para el Tutor IA no puede estar vacía.")

        estado_json = self._serializar_estado(resultado)
        contenidos: list[types.Content] = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=(
                            "Contexto determinista actual del ejercicio (calculado en Python; úsalo como "
                            "única fuente de verdad numérica para responder):\n"
                            f"```json\n{estado_json}\n```"
                        )
                    )
                ],
            ),
            types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text="Entendido. Usaré exactamente estos valores deterministas como referencia para responder al estudiante."
                    )
                ],
            ),
        ]

        if historial:
            for turno in historial[-10:]:
                contenido_turno = (turno.get("content") or "").strip()
                if not contenido_turno:
                    continue
                rol = "model" if turno.get("role") == "assistant" else "user"
                contenidos.append(
                    types.Content(
                        role=rol,
                        parts=[types.Part.from_text(text=contenido_turno)],
                    )
                )

        contenidos.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=pregunta_limpia)],
            )
        )
        return self._generar_texto(contenidos)
