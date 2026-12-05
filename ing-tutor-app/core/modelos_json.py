"""Serialización y carga portátil (.json) de modelos paramétricos sin usar IA (0 tokens)."""

from __future__ import annotations

import json
from typing import Any

VERSION_MODELO_JSON: int = 1
MODULOS_MODELO_VALIDOS: tuple[str, ...] = (
    "mohr_2d",
    "recipiente_presion",
    "viga_eje",
    "combinado_3d",
)


def serializar_modelo_json(
    modulo: str,
    parametros: dict[str, Any],
    nombre: str | None = None,
) -> str:
    """Serializa la configuración completa de un módulo en JSON UTF-8 validado."""
    modulo_limpio = str(modulo or "").strip()
    if modulo_limpio not in MODULOS_MODELO_VALIDOS:
        raise ValueError(
            f"Módulo de modelo inválido '{modulo}'. Permitidos: {MODULOS_MODELO_VALIDOS}."
        )
    if not isinstance(parametros, dict):
        raise ValueError("'parametros' debe ser un diccionario.")

    carga_util = {
        "version": VERSION_MODELO_JSON,
        "modulo": modulo_limpio,
        "nombre": (nombre or "").strip() or f"modelo_{modulo_limpio}",
        "parametros": parametros,
    }
    try:
        return json.dumps(carga_util, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"No se pudo serializar el modelo a JSON válido: {exc}") from exc


def cargar_modelo_json(
    contenido: bytes | str,
    modulo_esperado: str | None = None,
) -> dict[str, Any]:
    """Lee y valida un archivo .json de modelo guardado por el usuario."""
    if isinstance(contenido, bytes):
        try:
            texto = contenido.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("El archivo .json no está codificado en UTF-8 válido.") from exc
    elif isinstance(contenido, str):
        texto = contenido
    else:
        raise ValueError("El contenido del modelo debe ser bytes o str.")

    if not texto.strip():
        raise ValueError("El archivo .json está vacío.")

    try:
        datos = json.loads(texto)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON inválido en el modelo cargado: {exc.msg}.") from exc

    if not isinstance(datos, dict):
        raise ValueError("La raíz del archivo .json debe ser un objeto JSON.")

    version = datos.get("version")
    if version != VERSION_MODELO_JSON:
        raise ValueError(
            f"Versión de modelo no soportada ({version!r}). Se esperaba versión {VERSION_MODELO_JSON}."
        )

    modulo = str(datos.get("modulo", "")).strip()
    if modulo not in MODULOS_MODELO_VALIDOS:
        raise ValueError(
            f"Módulo desconocido en el archivo ({modulo!r}). Permitidos: {MODULOS_MODELO_VALIDOS}."
        )

    if modulo_esperado is not None and modulo != modulo_esperado:
        raise ValueError(
            f"Este archivo pertenece al módulo '{modulo}', no al módulo activo '{modulo_esperado}'."
        )

    parametros = datos.get("parametros")
    if not isinstance(parametros, dict):
        raise ValueError("El campo 'parametros' del archivo .json debe ser un diccionario.")

    return {
        "version": VERSION_MODELO_JSON,
        "modulo": modulo,
        "nombre": str(datos.get("nombre") or f"modelo_{modulo}"),
        "parametros": parametros,
    }
