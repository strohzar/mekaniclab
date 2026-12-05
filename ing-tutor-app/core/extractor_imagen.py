"""Extractor multimodal de ejercicios de Mecánica de Materiales desde imágenes.

Regla de oro de la arquitectura:
- La IA únicamente lee la foto o captura del libro y devuelve un JSON estructurado.
- La IA NO calcula esfuerzos principales, radios, reacciones ni factores de seguridad.
- Toda conversión de unidades y normalización previa a la confirmación en Streamlit
  se ejecuta de forma 100% determinista en Python.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Optional

from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError

from core.mohr import _normalizar_angulo_90
from core.tutor_ia import (
    TutorIA,
    TutorIAError,
)

MODELO_EXTRACTOR_POR_DEFECTO: str = "gemini-3.8-flash"
MODELOS_RESPALDO_EXTRACTOR: tuple[str, ...] = (
    "gemini-3.7-flash",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
)
MAX_DIMENSION_PX: int = 1400
CALIDAD_COMPRESION: int = 82
FORMATO_COMPRESION_DEFECTO: str = "WEBP"

MIME_TYPES_PERMITIDOS: frozenset[str] = frozenset({"image/png", "image/jpeg", "image/webp"})
TAMANO_MAX_BYTES: int = 15 * 1024 * 1024
MAX_IMAGENES: int = 6
TAMANO_TOTAL_MAX_BYTES: int = 30 * 1024 * 1024

_EXTENSION_A_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_CONVERSIONES_ESFUERZO: dict[str, tuple[str, float]] = {
    "mpa": ("MPa", 1.0),
    "n/mm2": ("MPa", 1.0),
    "n/mm^2": ("MPa", 1.0),
    "n/mm²": ("MPa", 1.0),
    "kpa": ("MPa", 1e-3),
    "pa": ("MPa", 1e-6),
    "gpa": ("MPa", 1e3),
    "ksi": ("ksi", 1.0),
    "psi": ("ksi", 1e-3),
}

_CONVERSIONES_LONGITUD_A_MM: dict[str, float] = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
    "inch": 25.4,
    "pulg": 25.4,
    "ft": 304.8,
}

_CONVERSIONES_LONGITUD_A_IN: dict[str, float] = {
    "in": 1.0,
    "inch": 1.0,
    "pulg": 1.0,
    "ft": 12.0,
    "mm": 1.0 / 25.4,
    "cm": 1.0 / 2.54,
    "m": 1000.0 / 25.4,
}

_PROMPT_SISTEMA_EXTRACTOR: str = """Eres un asistente especializado en transcribir enunciados y diagramas de libros de Mecánica de Materiales y Diseño Mecánico (Beer & Johnston, Hibbeler, Shigley) a un esquema JSON estricto.

REGLAS OBLIGATORIAS:
1. SOLO EXTRAE DATOS VISIBLES EN LA IMAGEN. NUNCA calcules resultados finales (no calcules σ1, σ2, R, τ_max, reacciones, momentos máximos ni factores de seguridad).
2. Clasifica `tipo_problema`:
   - "mohr_2d": elemento diferencial en esfuerzo plano (σx, σy, τxy, ángulo θ opcional, o diagrama de transformación de esfuerzos).
   - "cilindro_presion": recipiente cilíndrico de pared delgada o gruesa sometido a presión interna/externa (y cargas combinadas opcionales).
   - "viga_eje": viga o eje con apoyos, cargas puntuales/distribuidas, momentos o torque.
   - "combinado_3d": poste acodado, ménsula en L o barra espacial en 3D con cargas no coplanares o en dirección D->E y evaluación de esfuerzos en un punto H de una sección de corte.
   - "desconocido": si la imagen no corresponde a ninguno o es completamente ilegible.
3. CONVENCIÓN DE SIGNOS PARA `mohr_2d` (Hibbeler / Shigley):
   - σx, σy > 0 si las flechas salen del elemento (tracción); < 0 si entran al elemento (compresión).
   - τxy > 0 si en la cara derecha (+x) la flecha cortante apunta hacia arriba (sentido antihorario en caras x); < 0 si apunta hacia abajo (sentido horario en caras x).
   - θ > 0 si el eje x' está rotado en sentido antihorario respecto a x; < 0 si está rotado en sentido horario.
   - Explica brevemente en `notas_signos` cómo interpretaste las flechas visibles.
4. PARA `combinado_3d`:
   - Identifica el eje normal saliente del tramo cortado ("+x", "+y", "+z", "-x", "-y" o "-z"), `origen_corte` [x, y, z] del centroide del corte, `seccion_tipo` ("circular_maciza", "circular_hueca" o "rectangular"), dimensiones de sección y la posición del punto H (`punto_h_posicion`, `punto_h_angulo_deg` o `punto_h_c1`/`punto_h_c2`).
   - Cada carga en `cargas` puede venir en `modo: "direccion"` (con `magnitud`, `punto_aplicacion` D=[xD,yD,zD] y `punto_destino` E=[xE,yE,zE]), `modo: "componentes"` (`componentes: [Fx, Fy, Fz]` y `punto_aplicacion` o brazo `r`), o `modo: "momento"`.
5. Si algún valor numérico o símbolo es borroso, está cortado o falta en la imagen, deja ese campo en `null` y descríbelo claramente en `dudas_o_ilegibles`.
6. Responde únicamente con JSON válido acorde al esquema."""


class ExtractorImagenError(TutorIAError):
    """Error controlado durante la validación o extracción multimodal de la imagen."""


class MaterialExtraido(BaseModel):
    """Propiedades básicas del material leídas del enunciado."""

    nombre: Optional[str] = None
    sy: Optional[float] = None


class DatosMohr2DExtraidos(BaseModel):
    """Estado de esfuerzos 2D leído de la figura/enunciado."""

    sigma_x: Optional[float] = None
    sigma_y: Optional[float] = None
    tau_xy: Optional[float] = None
    theta_deg: Optional[float] = None
    notas_signos: Optional[str] = None


class DatosCilindroExtraidos(BaseModel):
    """Datos geométricos y de carga de un recipiente cilíndrico o esférico."""

    geometria: Optional[Literal["cilindro", "esfera"]] = None
    radio_interno: Optional[float] = None
    radio_externo: Optional[float] = None
    espesor: Optional[float] = None
    unidad_longitud: Optional[str] = None
    presion_interna: Optional[float] = None
    presion_externa: Optional[float] = None
    carga_axial: Optional[float] = None
    torque: Optional[float] = None
    extremos_cerrados: Optional[bool] = None


class CargaVigaExtraida(BaseModel):
    """Carga puntual, distribuida, momento, axial o torque leída de la imagen."""

    tipo: Literal["puntual", "distribuida", "momento", "axial", "torque"]
    valor: Optional[float] = None
    valor_fin: Optional[float] = None
    x_inicio: Optional[float] = None
    x_fin: Optional[float] = None


class DatosVigaEjeExtraidos(BaseModel):
    """Datos estructurales de una viga o eje."""

    longitud: Optional[float] = None
    unidad_longitud: Optional[str] = None
    seccion_tipo: Optional[str] = None
    tipo_apoyo_sugerido: Optional[Literal["simplemente_apoyada", "empotrada_izq", "empotrada_der"]] = None
    apoyos_x: list[float] = Field(default_factory=list)
    cargas_estructuradas: list[CargaVigaExtraida] = Field(default_factory=list)
    dim_b: Optional[float] = None
    dim_h: Optional[float] = None
    dim_d: Optional[float] = None
    descripcion_apoyos: Optional[str] = None
    descripcion_cargas: Optional[str] = None


class Carga3DExtraida(BaseModel):
    """Carga puntual 3D (por componentes o por puntos D -> E) o momento par extraído."""

    etiqueta: Optional[str] = None
    modo: Literal["componentes", "direccion", "momento"] = "componentes"
    componentes: Optional[list[float]] = None
    magnitud: Optional[float] = None
    punto_aplicacion: Optional[list[float]] = None
    punto_destino: Optional[list[float]] = None
    r: Optional[list[float]] = None


class DatosCombinado3DExtraidos(BaseModel):
    """Datos geométricos y de cargas espaciales para Esfuerzos Combinados 3D."""

    eje_corte: Optional[Literal["+x", "+y", "+z", "-x", "-y", "-z"]] = None
    origen_corte: Optional[list[float]] = None
    unidad_coordenadas: Optional[str] = None
    unidad_fuerza: Optional[str] = None
    seccion_tipo: Optional[
        Literal["circular_maciza", "circular_hueca", "rectangular", "perfil_i", "perfil_t"]
    ] = None
    unidad_seccion: Optional[str] = None
    diametro: Optional[float] = None
    diametro_int: Optional[float] = None
    ancho_b1: Optional[float] = None
    alto_b2: Optional[float] = None
    cargas: list[Carga3DExtraida] = Field(default_factory=list)
    punto_h_etiqueta: Optional[str] = None
    punto_h_posicion: Optional[str] = None
    punto_h_angulo_deg: Optional[float] = None
    punto_h_c1: Optional[float] = None
    punto_h_c2: Optional[float] = None
    notas_ejes: Optional[str] = None


class ExtraccionEjercicioSchema(BaseModel):
    """Esquema JSON estricto devuelto por Gemini para la captura del ejercicio."""

    tipo_problema: Literal["mohr_2d", "cilindro_presion", "viga_eje", "combinado_3d", "desconocido"]
    enunciado_resumen: str = ""
    unidad_esfuerzo_original: Optional[str] = None
    confianza: Literal["alta", "media", "baja"] = "media"
    dudas_o_ilegibles: list[str] = Field(default_factory=list)
    material: Optional[MaterialExtraido] = None
    mohr_2d: Optional[DatosMohr2DExtraidos] = None
    cilindro_presion: Optional[DatosCilindroExtraidos] = None
    viga_eje: Optional[DatosVigaEjeExtraidos] = None
    combinado_3d: Optional[DatosCombinado3DExtraidos] = None


def detectar_mime_type(nombre_archivo: str = "", mime_type: str | None = None) -> str:
    """Determina y valida el tipo MIME soportado a partir del MIME o extensión del archivo."""
    if mime_type:
        candidato = mime_type.strip().lower()
        if candidato == "image/jpg":
            candidato = "image/jpeg"
        if candidato in MIME_TYPES_PERMITIDOS:
            return candidato
        raise ValueError(
            f"Formato de imagen no soportado ('{mime_type}'). Usa PNG, JPG/JPEG o WEBP."
        )

    extension = Path(nombre_archivo).suffix.lower() if nombre_archivo else ""
    if extension in _EXTENSION_A_MIME:
        return _EXTENSION_A_MIME[extension]

    raise ValueError(
        "No se pudo determinar un formato de imagen soportado. Sube un archivo PNG, JPG/JPEG o WEBP."
    )


def validar_imagen_bytes(
    imagen_bytes: bytes,
    nombre_archivo: str = "",
    mime_type: str | None = None,
) -> str:
    """Valida que los bytes correspondan a una imagen no vacía dentro del tamaño permitido."""
    if not isinstance(imagen_bytes, (bytes, bytearray)) or len(imagen_bytes) == 0:
        raise ValueError("El archivo de imagen está vacío.")
    if len(imagen_bytes) > TAMANO_MAX_BYTES:
        mb = len(imagen_bytes) / (1024 * 1024)
        raise ValueError(f"La imagen supera el límite de 15 MB ({mb:.1f} MB).")
    return detectar_mime_type(nombre_archivo=nombre_archivo, mime_type=mime_type)


def optimizar_imagen_bytes(
    imagen_bytes: bytes,
    mime_type: str,
    max_dim: int = MAX_DIMENSION_PX,
    formato: str = FORMATO_COMPRESION_DEFECTO,
    calidad: int = CALIDAD_COMPRESION,
) -> tuple[bytes, str]:
    """Redimensiona a máx. `max_dim` px y comprime en WEBP/JPEG para reducir costo multimodal."""
    formato_norm = formato.strip().upper()
    if formato_norm == "JPG":
        formato_norm = "JPEG"
    if formato_norm not in ("WEBP", "JPEG"):
        raise ValueError("El formato de compresión debe ser 'WEBP' o 'JPEG'.")

    try:
        with Image.open(io.BytesIO(imagen_bytes)) as img_abierta:
            img = ImageOps.exif_transpose(img_abierta)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                fondo = Image.new("RGB", rgba.size, (255, 255, 255))
                fondo.paste(rgba, mask=rgba.split()[3])
                img = fondo
            elif img.mode != "RGB":
                img = img.convert("RGB")

            if max(img.size) > int(max_dim):
                img.thumbnail((int(max_dim), int(max_dim)), Image.Resampling.LANCZOS)

            salida = io.BytesIO()
            if formato_norm == "WEBP":
                img.save(salida, format="WEBP", quality=int(calidad), method=4)
                mime_salida = "image/webp"
            else:
                img.save(salida, format="JPEG", quality=int(calidad), optimize=True)
                mime_salida = "image/jpeg"
            return salida.getvalue(), mime_salida
    except (UnidentifiedImageError, OSError):
        # Si los bytes no son decodificables por Pillow (p. ej. mocks), conservar bytes originales.
        return bytes(imagen_bytes), mime_type


def calcular_hash_imagenes(
    imagenes: Sequence[tuple[bytes, str, str | None]],
    contexto_usuario: str = "",
    modelo: str = MODELO_EXTRACTOR_POR_DEFECTO,
) -> str:
    """Calcula un hash SHA-256 determinista sobre el modelo, contexto y bytes de las imágenes."""
    hasher = hashlib.sha256()
    modelo_bytes = modelo.strip().encode("utf-8")
    hasher.update(len(modelo_bytes).to_bytes(4, "big"))
    hasher.update(modelo_bytes)

    ctx_bytes = (contexto_usuario or "").strip().encode("utf-8")
    hasher.update(len(ctx_bytes).to_bytes(4, "big"))
    hasher.update(ctx_bytes)

    hasher.update(len(imagenes).to_bytes(4, "big"))
    for imagen_bytes, _nombre, _mime in imagenes:
        datos = bytes(imagen_bytes)
        hasher.update(len(datos).to_bytes(8, "big"))
        hasher.update(datos)
    return hasher.hexdigest()


def convertir_unidad_esfuerzo(
    valor: float | None,
    unidad_original: str | None,
) -> tuple[float | None, str, str | None]:
    """Convierte determinísticamente esfuerzos a `MPa` o `ksi` para la app."""
    clave = (unidad_original or "").strip().lower().replace(" ", "")
    if clave in _CONVERSIONES_ESFUERZO:
        unidad_app, factor = _CONVERSIONES_ESFUERZO[clave]
        if valor is None:
            return None, unidad_app, None
        nota = None
        if factor != 1.0:
            nota = f"Conversión automática aplicada: {valor:g} {unidad_original} → {valor * factor:g} {unidad_app}."
        return float(valor * factor), unidad_app, nota

    aviso = (
        "No se reconoció la unidad de esfuerzo original; se asumió 'MPa' sin escalar valores. "
        "Verifica las unidades antes de calcular."
    )
    return (None if valor is None else float(valor)), "MPa", aviso


def convertir_unidad_longitud(
    valor: float | None,
    unidad_longitud: str | None,
    unidades_app: str,
) -> tuple[float | None, str, str | None]:
    """Convierte determinísticamente longitudes a `mm` (para MPa) o `in` (para ksi)."""
    destino = "mm" if unidades_app == "MPa" else "in"
    tabla = _CONVERSIONES_LONGITUD_A_MM if destino == "mm" else _CONVERSIONES_LONGITUD_A_IN
    clave = (unidad_longitud or "").strip().lower().rstrip(".")
    if not clave:
        return (None if valor is None else float(valor)), destino, None
    if clave in tabla:
        factor = tabla[clave]
        if valor is None:
            return None, destino, None
        nota = None
        if abs(factor - 1.0) > 1e-12:
            nota = f"Conversión automática de longitud: {valor:g} {unidad_longitud} → {valor * factor:g} {destino}."
        return float(valor * factor), destino, nota
    aviso = (
        f"No se reconoció la unidad de longitud '{unidad_longitud}'; se asumió '{destino}' sin escalar."
    )
    return (None if valor is None else float(valor)), destino, aviso


def _limpiar_json_respuesta(texto_crudo: str) -> str:
    """Elimina envoltorios Markdown (```json ... ```) si el modelo los incluye."""
    limpio = texto_crudo.strip()
    coincidencia = re.match(r"^```(?:json)?\s*(.*?)\s*```$", limpio, flags=re.DOTALL | re.IGNORECASE)
    if coincidencia:
        return coincidencia.group(1).strip()
    return limpio


def normalizar_extraccion(
    datos: dict[str, Any] | ExtraccionEjercicioSchema,
    modelo_usado: str | None = None,
    num_imagenes: int = 1,
) -> dict[str, Any]:
    """Valida el esquema extraído y normaliza valores y advertencias en Python."""
    try:
        esquema = (
            datos
            if isinstance(datos, ExtraccionEjercicioSchema)
            else ExtraccionEjercicioSchema.model_validate(datos)
        )
    except ValidationError as exc:
        raise ExtractorImagenError(
            "La respuesta de la IA no cumplió con el esquema JSON esperado para el ejercicio."
        ) from exc

    advertencias: list[str] = [
        duda.strip() for duda in esquema.dudas_o_ilegibles if isinstance(duda, str) and duda.strip()
    ]
    campos_faltantes: list[str] = []

    _, unidades_app, aviso_unidad = convertir_unidad_esfuerzo(
        None,
        esquema.unidad_esfuerzo_original,
    )
    if (
        esquema.unidad_esfuerzo_original is None
        and esquema.tipo_problema == "combinado_3d"
        and esquema.combinado_3d is not None
    ):
        txt_u3d = " ".join(
            str(x or "").lower()
            for x in (
                esquema.combinado_3d.unidad_fuerza,
                esquema.combinado_3d.unidad_coordenadas,
                esquema.combinado_3d.unidad_seccion,
            )
        )
        if any(tok in txt_u3d for tok in ("kip", "lb", "in", "ft", "pulg", "inch", "ksi", "psi")):
            unidades_app = "ksi"
            aviso_unidad = None
    if aviso_unidad:
        advertencias.append(aviso_unidad)

    notas_conversion: list[str] = []

    material_dict: dict[str, Any] = {"nombre": None, "sy": None}
    if esquema.material is not None:
        material_dict["nombre"] = (esquema.material.nombre or "").strip() or None
        sy_raw = esquema.material.sy
        if sy_raw is not None:
            sy_conv, _, nota_sy = convertir_unidad_esfuerzo(sy_raw, esquema.unidad_esfuerzo_original)
            if sy_conv is not None and sy_conv <= 0.0:
                advertencias.append(
                    f"Se descartó un límite de fluencia Sy no positivo leído de la imagen ({sy_raw})."
                )
            else:
                material_dict["sy"] = sy_conv
                if nota_sy and nota_sy not in notas_conversion:
                    notas_conversion.append(nota_sy)

    mohr_dict: dict[str, Any] | None = None
    if esquema.mohr_2d is not None or esquema.tipo_problema == "mohr_2d":
        src = esquema.mohr_2d or DatosMohr2DExtraidos()
        valores_norm: dict[str, float | None] = {}
        etiquetas = {
            "sigma_x": "σx",
            "sigma_y": "σy",
            "tau_xy": "τxy",
        }
        for campo in ("sigma_x", "sigma_y", "tau_xy"):
            val_raw = getattr(src, campo)
            if val_raw is None:
                valores_norm[campo] = None
                campos_faltantes.append(campo)
            else:
                val_conv, _, nota_conv = convertir_unidad_esfuerzo(
                    val_raw,
                    esquema.unidad_esfuerzo_original,
                )
                valores_norm[campo] = val_conv
                if nota_conv and nota_conv not in notas_conversion:
                    notas_conversion.append(nota_conv)

        theta_raw = src.theta_deg
        if theta_raw is None:
            theta_norm = 0.0
        elif abs(float(theta_raw)) > 90.0:
            theta_norm = _normalizar_angulo_90(float(theta_raw))
            advertencias.append(
                f"El ángulo θ = {float(theta_raw):g}° se normalizó a {theta_norm:g}° "
                "(equivalente módulo 180° en el rango (-90°, 90°] del control deslizante)."
            )
        else:
            theta_norm = float(theta_raw)

        if campos_faltantes and esquema.tipo_problema == "mohr_2d":
            faltantes_legibles = ", ".join(etiquetas[c] for c in campos_faltantes)
            advertencias.append(
                f"Faltaron o no fueron legibles estos esfuerzos: {faltantes_legibles}. "
                "Revisa e ingrésalos manualmente antes de confirmar."
            )

        mohr_dict = {
            "sigma_x": valores_norm["sigma_x"],
            "sigma_y": valores_norm["sigma_y"],
            "tau_xy": valores_norm["tau_xy"],
            "theta_deg": theta_norm,
            "notas_signos": (src.notas_signos or "").strip() or None,
        }

    cilindro_dict: dict[str, Any] | None = None
    if esquema.cilindro_presion is not None or esquema.tipo_problema == "cilindro_presion":
        src_cil = esquema.cilindro_presion or DatosCilindroExtraidos()
        ri_norm, u_len_norm, nota_ri = convertir_unidad_longitud(
            src_cil.radio_interno, src_cil.unidad_longitud, unidades_app
        )
        ro_norm, _, nota_ro = convertir_unidad_longitud(
            src_cil.radio_externo, src_cil.unidad_longitud, unidades_app
        )
        t_norm, _, nota_t = convertir_unidad_longitud(
            src_cil.espesor, src_cil.unidad_longitud, unidades_app
        )
        for nota in (nota_ri, nota_ro, nota_t):
            if nota and nota not in notas_conversion:
                notas_conversion.append(nota)

        pi_norm, _, nota_pi = convertir_unidad_esfuerzo(
            src_cil.presion_interna, esquema.unidad_esfuerzo_original
        )
        po_norm, _, nota_po = convertir_unidad_esfuerzo(
            src_cil.presion_externa, esquema.unidad_esfuerzo_original
        )
        for nota in (nota_pi, nota_po):
            if nota and nota not in notas_conversion:
                notas_conversion.append(nota)

        if ri_norm is not None:
            if ro_norm is None and t_norm is not None and t_norm > 0.0:
                ro_norm = float(ri_norm + t_norm)
            elif t_norm is None and ro_norm is not None and ro_norm > ri_norm:
                t_norm = float(ro_norm - ri_norm)

        if esquema.tipo_problema == "cilindro_presion":
            if ri_norm is None:
                campos_faltantes.append("radio_interno")
            if t_norm is None and ro_norm is None:
                campos_faltantes.append("espesor")
            if pi_norm is None and po_norm is None:
                campos_faltantes.append("presion_interna")
            if campos_faltantes:
                advertencias.append(
                    "Faltaron datos del cilindro ("
                    + ", ".join(campos_faltantes)
                    + "). Revísalos o ingrésalos antes de confirmar."
                )

        cilindro_dict = {
            "geometria": src_cil.geometria if src_cil.geometria in ("cilindro", "esfera") else "cilindro",
            "radio_interno": ri_norm,
            "radio_externo": ro_norm,
            "espesor": t_norm,
            "unidad_longitud": u_len_norm,
            "presion_interna": pi_norm if pi_norm is not None else 0.0,
            "presion_externa": po_norm if po_norm is not None else 0.0,
            "carga_axial": float(src_cil.carga_axial) if src_cil.carga_axial is not None else 0.0,
            "torque": float(src_cil.torque) if src_cil.torque is not None else 0.0,
            "extremos_cerrados": True if src_cil.extremos_cerrados is None else bool(src_cil.extremos_cerrados),
        }

    combinado_3d_dict: dict[str, Any] | None = None
    if esquema.combinado_3d is not None or esquema.tipo_problema == "combinado_3d":
        src_3d = esquema.combinado_3d or DatosCombinado3DExtraidos()
        u_coord_raw = (src_3d.unidad_coordenadas or "").strip().lower()
        u_sec_raw = src_3d.unidad_seccion or src_3d.unidad_coordenadas
        u_f_raw = (src_3d.unidad_fuerza or "").strip().lower()

        if unidades_app == "MPa":
            u_coord_dest = "m"
            factor_coord = (
                _CONVERSIONES_LONGITUD_A_MM[u_coord_raw] / 1000.0
                if u_coord_raw in _CONVERSIONES_LONGITUD_A_MM
                else 1.0
            )
            u_fuerza_dest = "kN"
            factor_fuerza = 1e-3 if u_f_raw in ("n", "newton", "newtons") else (1e3 if u_f_raw == "mn" else 1.0)
        else:
            u_coord_dest = "in"
            factor_coord = (
                _CONVERSIONES_LONGITUD_A_IN[u_coord_raw]
                if u_coord_raw in _CONVERSIONES_LONGITUD_A_IN
                else 1.0
            )
            u_fuerza_dest = "kip"
            factor_fuerza = 1e-3 if u_f_raw in ("lb", "lbf") else 1.0

        def _conv_vec3(vec: list[float] | None, factor: float, fallback: list[float] | None = None) -> list[float] | None:
            if vec is None or len(vec) != 3:
                return fallback
            return [round(float(v) * factor, 6) for v in vec]

        d_norm, u_sec_norm, nota_d = convertir_unidad_longitud(src_3d.diametro, u_sec_raw, unidades_app)
        di_norm, _, nota_di = convertir_unidad_longitud(src_3d.diametro_int, u_sec_raw, unidades_app)
        b1_norm, _, nota_b1 = convertir_unidad_longitud(src_3d.ancho_b1, u_sec_raw, unidades_app)
        b2_norm, _, nota_b2 = convertir_unidad_longitud(src_3d.alto_b2, u_sec_raw, unidades_app)
        c1_norm, _, _ = convertir_unidad_longitud(src_3d.punto_h_c1, u_sec_raw, unidades_app)
        c2_norm, _, _ = convertir_unidad_longitud(src_3d.punto_h_c2, u_sec_raw, unidades_app)
        for nota in (nota_d, nota_di, nota_b1, nota_b2):
            if nota and nota not in notas_conversion:
                notas_conversion.append(nota)

        origen_norm = _conv_vec3(src_3d.origen_corte, factor_coord, [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0]
        cargas_3d_norm: list[dict[str, Any]] = []
        for idx, cg in enumerate(src_3d.cargas, start=1):
            etq = (cg.etiqueta or "").strip() or f"F{idx}"
            if cg.modo == "direccion":
                cargas_3d_norm.append(
                    {
                        "etiqueta": etq,
                        "modo": "direccion",
                        "magnitud": round(float(cg.magnitud) * factor_fuerza, 6) if cg.magnitud is not None else 0.0,
                        "punto_aplicacion": _conv_vec3(cg.punto_aplicacion, factor_coord, [0.0, 0.0, 0.0]),
                        "punto_destino": _conv_vec3(cg.punto_destino, factor_coord, [0.0, 0.0, -1.0]),
                        "r": _conv_vec3(cg.r, factor_coord, None),
                    }
                )
            elif cg.modo == "momento":
                f_mom = factor_fuerza * factor_coord
                cargas_3d_norm.append(
                    {
                        "etiqueta": etq,
                        "modo": "momento",
                        "componentes": _conv_vec3(cg.componentes, f_mom, [0.0, 0.0, 0.0]),
                    }
                )
            else:
                cargas_3d_norm.append(
                    {
                        "etiqueta": etq,
                        "modo": "componentes",
                        "componentes": _conv_vec3(cg.componentes, factor_fuerza, [0.0, 0.0, 0.0]),
                        "punto_aplicacion": _conv_vec3(cg.punto_aplicacion, factor_coord, None),
                        "r": _conv_vec3(cg.r, factor_coord, None),
                    }
                )

        if esquema.tipo_problema == "combinado_3d" and not cargas_3d_norm:
            campos_faltantes.append("cargas_3d")
            advertencias.append(
                "No se detectaron fuerzas 3D legibles. Revisa o ingresa las cargas manualmente antes de confirmar."
            )

        combinado_3d_dict = {
            "eje_corte": src_3d.eje_corte or "+y",
            "origen_corte": origen_norm,
            "unidad_coordenadas": u_coord_dest,
            "unidad_fuerza": u_fuerza_dest,
            "seccion_tipo": src_3d.seccion_tipo or "circular_maciza",
            "unidad_seccion": u_sec_norm,
            "diametro": d_norm,
            "diametro_int": di_norm,
            "ancho_b1": b1_norm,
            "alto_b2": b2_norm,
            "cargas": cargas_3d_norm,
            "punto_h_etiqueta": (src_3d.punto_h_etiqueta or "").strip() or "H",
            "punto_h_posicion": src_3d.punto_h_posicion,
            "punto_h_angulo_deg": float(src_3d.punto_h_angulo_deg) if src_3d.punto_h_angulo_deg is not None else None,
            "punto_h_c1": c1_norm,
            "punto_h_c2": c2_norm,
            "notas_ejes": (src_3d.notas_ejes or "").strip() or None,
        }

    advertencias.extend(notas_conversion)
    if esquema.confianza == "baja":
        advertencias.append(
            "La confianza de lectura es baja. Verifica cuidadosamente cada signo y magnitud."
        )

    return {
        "tipo_problema": esquema.tipo_problema,
        "enunciado_resumen": esquema.enunciado_resumen.strip(),
        "confianza": esquema.confianza,
        "unidad_original": esquema.unidad_esfuerzo_original,
        "unidades_app": unidades_app,
        "advertencias": advertencias,
        "campos_faltantes": campos_faltantes,
        "material": material_dict,
        "mohr_2d": mohr_dict,
        "cilindro_presion": cilindro_dict,
        "viga_eje": esquema.viga_eje.model_dump() if esquema.viga_eje else None,
        "combinado_3d": combinado_3d_dict,
        "modelo_usado": modelo_usado,
        "num_imagenes": int(num_imagenes),
    }


def preparar_estado_mohr_para_ui(extraccion: dict[str, Any]) -> dict[str, Any]:
    """Prepara las claves editables de revisión para el módulo Mohr 2D en Streamlit."""
    unidades = extraccion.get("unidades_app") if extraccion.get("unidades_app") in ("MPa", "ksi") else "MPa"
    mohr = extraccion.get("mohr_2d") or {}
    material = extraccion.get("material") or {}
    sy_val = material.get("sy")
    usar_sy = sy_val is not None and float(sy_val) > 0.0
    sy_default = float(sy_val) if usar_sy else (250.0 if unidades == "MPa" else 36.0)

    return {
        "unidades": unidades,
        "sigma_x": float(mohr["sigma_x"]) if mohr.get("sigma_x") is not None else 0.0,
        "sigma_y": float(mohr["sigma_y"]) if mohr.get("sigma_y") is not None else 0.0,
        "tau_xy": float(mohr["tau_xy"]) if mohr.get("tau_xy") is not None else 0.0,
        "theta_deg": float(mohr["theta_deg"]) if mohr.get("theta_deg") is not None else 0.0,
        "usar_sy": usar_sy,
        "sy": sy_default,
    }


def preparar_estado_cilindro_para_ui(extraccion: dict[str, Any]) -> dict[str, Any]:
    """Prepara los valores editables de revisión para el módulo de Cilindros en Streamlit."""
    unidades = extraccion.get("unidades_app") if extraccion.get("unidades_app") in ("MPa", "ksi") else "MPa"
    cil = extraccion.get("cilindro_presion") or {}
    material = extraccion.get("material") or {}
    sy_val = material.get("sy")
    usar_sy = sy_val is not None and float(sy_val) > 0.0
    sy_default = float(sy_val) if usar_sy else (250.0 if unidades == "MPa" else 42.0)

    ri_val = float(cil["radio_interno"]) if cil.get("radio_interno") is not None and float(cil["radio_interno"]) > 0.0 else (100.0 if unidades == "MPa" else 4.0)
    t_raw = cil.get("espesor")
    ro_raw = cil.get("radio_externo")
    if t_raw is not None and float(t_raw) > 0.0:
        t_val = float(t_raw)
    elif ro_raw is not None and float(ro_raw) > ri_val:
        t_val = float(ro_raw) - ri_val
    else:
        t_val = 10.0 if unidades == "MPa" else 1.0
    ro_val = ri_val + t_val

    return {
        "geometria": cil.get("geometria") if cil.get("geometria") in ("cilindro", "esfera") else "cilindro",
        "unidades": unidades,
        "unidad_longitud": "mm" if unidades == "MPa" else "in",
        "r_i": ri_val,
        "r_o": ro_val,
        "espesor": t_val,
        "p_i": float(cil["presion_interna"]) if cil.get("presion_interna") is not None else 0.0,
        "p_o": float(cil["presion_externa"]) if cil.get("presion_externa") is not None else 0.0,
        "carga_axial": float(cil["carga_axial"]) if cil.get("carga_axial") is not None else 0.0,
        "torque": float(cil["torque"]) if cil.get("torque") is not None else 0.0,
        "extremos_cerrados": True if cil.get("extremos_cerrados") is None else bool(cil["extremos_cerrados"]),
        "usar_sy": usar_sy,
        "sy": sy_default,
    }


def preparar_estado_viga_para_ui(extraccion: dict[str, Any]) -> dict[str, Any]:
    """Prepara los valores editables iniciales para el módulo de Vigas y Ejes."""
    unidades = extraccion.get("unidades_app") if extraccion.get("unidades_app") in ("MPa", "ksi") else "MPa"
    vig = extraccion.get("viga_eje") or {}
    material = extraccion.get("material") or {}
    sy_val = material.get("sy")
    usar_sy = sy_val is not None and float(sy_val) > 0.0
    sy_default = float(sy_val) if usar_sy else (250.0 if unidades == "MPa" else 36.0)

    long_raw = vig.get("longitud")
    longitud = float(long_raw) if long_raw is not None and float(long_raw) > 0.0 else (4.0 if unidades == "MPa" else 10.0)
    u_len = vig.get("unidad_longitud") or ("m" if unidades == "MPa" else "ft")

    sec_raw = (vig.get("seccion_tipo") or "").strip().lower()
    if any(tok in sec_raw for tok in ("huec", "tub", "hollow")):
        sec_tipo = "circular_hueca"
    elif any(tok in sec_raw for tok in ("circ", "eje", "shaft", "rod", "redond")):
        sec_tipo = "circular_maciza"
    elif any(tok in sec_raw for tok in ("perfil_t", "perfil t", "viga t", "t-beam", "seccion t", "sección t")):
        sec_tipo = "perfil_t"
    elif (
        any(tok in sec_raw for tok in ("perfil i", "viga i", "i-beam", "wide", "ipe", "hea", "heb"))
        or re.search(r"\b(i|w\d+x\d+)\b", sec_raw) is not None
    ):
        sec_tipo = "perfil_i"
    else:
        sec_tipo = "rectangular"

    apoyo_sug = vig.get("tipo_apoyo_sugerido") or "simplemente_apoyada"
    apoyos_x = vig.get("apoyos_x") or []
    x_a = float(apoyos_x[0]) if len(apoyos_x) >= 1 else 0.0
    x_b = float(apoyos_x[1]) if len(apoyos_x) >= 2 else longitud

    cargas_raw = vig.get("cargas_estructuradas") or []
    cargas_ui: list[dict[str, Any]] = []
    for cg in cargas_raw:
        if isinstance(cg, dict) and cg.get("tipo"):
            cargas_ui.append(
                {
                    "tipo": cg["tipo"],
                    "valor": float(cg["valor"]) if cg.get("valor") is not None else -10.0,
                    "valor_fin": float(cg["valor_fin"]) if cg.get("valor_fin") is not None else None,
                    "x_inicio": float(cg["x_inicio"]) if cg.get("x_inicio") is not None else 0.0,
                    "x_fin": float(cg["x_fin"]) if cg.get("x_fin") is not None else longitud,
                }
            )
    if not cargas_ui:
        cargas_ui = [
            {
                "tipo": "puntual",
                "valor": -20.0 if unidades == "MPa" else -10.0,
                "valor_fin": None,
                "x_inicio": 0.5 * longitud,
                "x_fin": 0.5 * longitud,
            }
        ]

    dim_b = float(vig["dim_b"]) if vig.get("dim_b") is not None and float(vig["dim_b"]) > 0 else (100.0 if unidades == "MPa" else 4.0)
    dim_h = float(vig["dim_h"]) if vig.get("dim_h") is not None and float(vig["dim_h"]) > 0 else (200.0 if unidades == "MPa" else 8.0)
    dim_d = float(vig["dim_d"]) if vig.get("dim_d") is not None and float(vig["dim_d"]) > 0 else (50.0 if unidades == "MPa" else 2.4)
    dim_do = max(dim_d, 60.0 if unidades == "MPa" else 4.0)
    dim_di = 40.0 if unidades == "MPa" else 2.5
    if dim_di >= dim_do:
        dim_di = round(0.6 * dim_do, 2)
    dim_bf = max(dim_b, 120.0 if unidades == "MPa" else 5.0)
    dim_tf = 15.0 if unidades == "MPa" else 0.5
    if dim_h <= 2.0 * dim_tf:
        dim_tf = max(0.25, round(0.1 * dim_h, 2))
    dim_tw = 6.0 if unidades == "MPa" else 0.3
    if dim_bf <= dim_tw:
        dim_tw = max(0.2, round(0.1 * dim_bf, 2))

    return {
        "unidades": unidades,
        "longitud": longitud,
        "unidad_longitud": u_len,
        "seccion_tipo": sec_tipo,
        "apoyo_modo": apoyo_sug,
        "x_a": min(max(x_a, 0.0), longitud),
        "x_b": min(max(x_b, 0.0), longitud),
        "dim_b": dim_b,
        "dim_h": dim_h,
        "dim_d": dim_d,
        "dim_do": dim_do,
        "dim_di": dim_di,
        "dim_bf": dim_bf,
        "dim_tf": dim_tf,
        "dim_tw": dim_tw,
        "cargas": cargas_ui,
        "usar_sy": usar_sy,
        "sy": sy_default,
    }


def preparar_estado_combinado_3d_para_ui(extraccion: dict[str, Any]) -> dict[str, Any]:
    """Prepara los valores editables de revisión para Esfuerzos Combinados 3D en Streamlit."""
    unidades = extraccion.get("unidades_app") if extraccion.get("unidades_app") in ("MPa", "ksi") else "ksi"
    c3d = extraccion.get("combinado_3d") or {}
    material = extraccion.get("material") or {}
    sy_val = material.get("sy")
    usar_sy = sy_val is not None and float(sy_val) > 0.0
    sy_default = float(sy_val) if usar_sy else (250.0 if unidades == "MPa" else 36.0)

    sec_raw = str(c3d.get("seccion_tipo") or "circular_maciza").lower()
    if sec_raw in ("circular_maciza", "circular_hueca", "rectangular", "perfil_i", "perfil_t"):
        sec_tipo = sec_raw
    else:
        sec_tipo = "circular_maciza"

    eje_corte = c3d.get("eje_corte") if c3d.get("eje_corte") in ("+x", "+y", "+z", "-x", "-y", "-z") else "+y"
    origen = c3d.get("origen_corte") or [0.0, 0.0, 0.0]
    if len(origen) != 3:
        origen = [0.0, 0.0, 0.0]

    dim_d = float(c3d["diametro"]) if c3d.get("diametro") is not None and float(c3d["diametro"]) > 0 else (60.0 if unidades == "MPa" else 2.4)
    dim_do = max(dim_d, 60.0 if unidades == "MPa" else 3.0)
    dim_di = (
        float(c3d["diametro_int"])
        if c3d.get("diametro_int") is not None and 0 < float(c3d["diametro_int"]) < dim_do
        else round(0.6 * dim_do, 2)
    )
    dim_b1 = float(c3d["ancho_b1"]) if c3d.get("ancho_b1") is not None and float(c3d["ancho_b1"]) > 0 else (50.0 if unidades == "MPa" else 2.0)
    dim_b2 = float(c3d["alto_b2"]) if c3d.get("alto_b2") is not None and float(c3d["alto_b2"]) > 0 else (100.0 if unidades == "MPa" else 4.0)
    dim_h = max(dim_b2, 180.0 if unidades == "MPa" else 8.0)
    dim_bf = max(dim_b1, 120.0 if unidades == "MPa" else 5.0)
    dim_tf = 15.0 if unidades == "MPa" else 0.5
    if dim_h <= 2.0 * dim_tf:
        dim_tf = max(0.05, round(0.1 * dim_h, 3))
    dim_tw = 8.0 if unidades == "MPa" else 0.3
    if dim_bf <= dim_tw:
        dim_tw = max(0.05, round(0.1 * dim_bf, 3))

    cargas_raw = c3d.get("cargas") or []
    cargas_ui: list[dict[str, Any]] = []
    for idx, cg in enumerate(cargas_raw, start=1):
        if isinstance(cg, dict):
            cargas_ui.append(dict(cg))
    if not cargas_ui:
        cargas_ui = [
            {
                "etiqueta": "F1",
                "modo": "componentes",
                "componentes": [0.0, -1.0, 0.0],
                "punto_aplicacion": [0.5 if unidades == "MPa" else 6.0, float(origen[1]) + (0.8 if unidades == "MPa" else 8.0), 0.0],
            }
        ]

    pos_raw = c3d.get("punto_h_posicion")
    ang_raw = c3d.get("punto_h_angulo_deg")
    c1_raw = c3d.get("punto_h_c1")
    c2_raw = c3d.get("punto_h_c2")
    if c1_raw is not None and c2_raw is not None:
        ph_modo = "coordenadas"
    elif ang_raw is not None and sec_tipo in ("circular_maciza", "circular_hueca"):
        ph_modo = "angulo"
    else:
        ph_modo = "preset"

    if sec_tipo in ("circular_maciza", "circular_hueca"):
        pos_def = pos_raw or "borde_e1_pos"
    elif sec_tipo == "rectangular":
        pos_def = pos_raw or "centro_borde_e1_pos"
    elif sec_tipo == "perfil_i":
        pos_def = pos_raw or "union_alma_patin_sup"
    else:
        pos_def = pos_raw or "union_alma_patin"

    return {
        "unidades": unidades,
        "eje_corte": eje_corte,
        "origen_corte": [float(v) for v in origen],
        "seccion_tipo": sec_tipo,
        "dim_d": dim_d,
        "dim_do": dim_do,
        "dim_di": dim_di,
        "dim_b1": dim_b1,
        "dim_b2": dim_b2,
        "dim_h": dim_h,
        "dim_bf": dim_bf,
        "dim_tf": dim_tf,
        "dim_tw": dim_tw,
        "punto_h_modo": ph_modo,
        "punto_h_etiqueta": str(c3d.get("punto_h_etiqueta") or "H"),
        "punto_h_posicion": str(pos_def),
        "punto_h_angulo_deg": float(ang_raw) if ang_raw is not None else 0.0,
        "punto_h_c1": float(c1_raw) if c1_raw is not None else 0.0,
        "punto_h_c2": float(c2_raw) if c2_raw is not None else 0.0,
        "cargas": cargas_ui,
        "usar_sy": usar_sy,
        "sy": sy_default,
    }


class ExtractorImagen:
    """Lector multimodal ligero que extrae parámetros reutilizando `TutorIA`."""

    def __init__(
        self,
        modelo: str = MODELO_EXTRACTOR_POR_DEFECTO,
        api_key: str | None = None,
        cliente: Any | None = None,
        modelos_respaldo: tuple[str, ...] = MODELOS_RESPALDO_EXTRACTOR,
        reintentos_transitorios: int = 1,
        espera_reintento: float = 0.8,
        max_dimension_px: int = MAX_DIMENSION_PX,
        formato_compresion: str = FORMATO_COMPRESION_DEFECTO,
        calidad_compresion: int = CALIDAD_COMPRESION,
    ) -> None:
        self._tutor = TutorIA(
            modelo=modelo,
            api_key=api_key,
            cliente=cliente,
            modelos_respaldo=modelos_respaldo,
            reintentos_transitorios=reintentos_transitorios,
            espera_reintento=espera_reintento,
        )
        self.max_dimension_px = int(max_dimension_px)
        self.formato_compresion = formato_compresion
        self.calidad_compresion = int(calidad_compresion)

    @property
    def modelo(self) -> str:
        """Modelo principal configurado para extracción."""
        return self._tutor.modelo

    @property
    def ultimo_modelo_usado(self) -> str | None:
        """Último modelo que respondió exitosamente (útil si activó respaldo 503)."""
        return self._tutor.ultimo_modelo_usado

    def esta_disponible(self) -> bool:
        """Indica si hay cliente inyectado o GEMINI_API_KEY configurada."""
        return self._tutor.esta_disponible()

    def extraer_desde_imagenes(
        self,
        imagenes: Sequence[tuple[bytes, str, str | None]],
        contexto_usuario: str = "",
    ) -> dict[str, Any]:
        """Lee una o varias imágenes del mismo ejercicio y devuelve el diccionario normalizado."""
        if not imagenes:
            raise ValueError("Debes proporcionar al menos una imagen para leer el ejercicio.")
        if len(imagenes) > MAX_IMAGENES:
            raise ValueError(
                f"Puedes subir como máximo {MAX_IMAGENES} imágenes por lectura (recibidas: {len(imagenes)})."
            )

        partes: list[types.Part] = []
        tamano_total = 0
        for indice, (imagen_bytes, nombre_archivo, mime_type) in enumerate(imagenes, start=1):
            mime_valido = validar_imagen_bytes(
                imagen_bytes=imagen_bytes,
                nombre_archivo=nombre_archivo,
                mime_type=mime_type,
            )
            tamano_total += len(imagen_bytes)
            if tamano_total > TAMANO_TOTAL_MAX_BYTES:
                mb_total = tamano_total / (1024 * 1024)
                raise ValueError(
                    f"El tamaño conjunto de las imágenes supera el límite de 30 MB ({mb_total:.1f} MB)."
                )
            etiqueta = nombre_archivo.strip() or f"archivo_{indice}"
            bytes_opt, mime_opt = optimizar_imagen_bytes(
                imagen_bytes=imagen_bytes,
                mime_type=mime_valido,
                max_dim=self.max_dimension_px,
                formato=self.formato_compresion,
                calidad=self.calidad_compresion,
            )
            partes.append(types.Part.from_text(text=f"Imagen {indice} ({etiqueta}):"))
            partes.append(types.Part.from_bytes(data=bytes_opt, mime_type=mime_opt))

        contexto_limpio = (contexto_usuario or "").strip()
        instruccion_extra = (
            f"\nNota adicional del estudiante: {contexto_limpio}" if contexto_limpio else ""
        )
        alcance_imgs = (
            "Todas las imágenes adjuntas corresponden al mismo ejercicio (pueden complementar "
            "enunciado, diagrama, tabla de propiedades o unidades). Integra la información de "
            "todas ellas y extrae"
            if len(imagenes) > 1
            else "Lee cuidadosamente el diagrama y/o enunciado de la imagen y extrae"
        )
        prompt = (
            f"{alcance_imgs} únicamente los parámetros de entrada al esquema JSON solicitado. "
            "Recuerda: NO resuelvas ni calcules el ejercicio; deja en null cualquier dato que no "
            f"sea legible.{instruccion_extra}"
        )
        partes.append(types.Part.from_text(text=prompt))

        config = types.GenerateContentConfig(
            system_instruction=_PROMPT_SISTEMA_EXTRACTOR,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=ExtraccionEjercicioSchema,
        )

        texto_json = self._tutor.generar_contenido(partes, config)
        json_limpio = _limpiar_json_respuesta(texto_json)
        try:
            datos_crudos = json.loads(json_limpio)
        except json.JSONDecodeError as exc:
            raise ExtractorImagenError(
                "No se pudo interpretar la respuesta de la imagen como JSON válido."
            ) from exc

        return normalizar_extraccion(
            datos_crudos,
            modelo_usado=self._tutor.ultimo_modelo_usado,
            num_imagenes=len(imagenes),
        )

    def extraer_desde_bytes(
        self,
        imagen_bytes: bytes,
        nombre_archivo: str = "",
        mime_type: str | None = None,
        contexto_usuario: str = "",
    ) -> dict[str, Any]:
        """Lee una única imagen del ejercicio y devuelve el diccionario normalizado sin calcular."""
        return self.extraer_desde_imagenes(
            [(imagen_bytes, nombre_archivo, mime_type)],
            contexto_usuario=contexto_usuario,
        )
