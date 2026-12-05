"""Núcleo de cálculo determinista y tutoría IA para Mecánica de Materiales."""

from core.cilindros import calcular_cilindro_presion
from core.combinados_3d import (
    calcular_combinados_3d,
    construir_geometria_tramos_3d,
    obtener_base_local,
)
from core.extractor_imagen import (
    MAX_DIMENSION_PX,
    MAX_IMAGENES,
    MODELO_EXTRACTOR_POR_DEFECTO,
    MODELOS_RESPALDO_EXTRACTOR,
    TAMANO_TOTAL_MAX_BYTES,
    ExtraccionEjercicioSchema,
    ExtractorImagen,
    ExtractorImagenError,
    calcular_hash_imagenes,
    normalizar_extraccion,
    optimizar_imagen_bytes,
    preparar_estado_cilindro_para_ui,
    preparar_estado_combinado_3d_para_ui,
    preparar_estado_mohr_para_ui,
    preparar_estado_viga_para_ui,
    validar_imagen_bytes,
)
from core.modelos_json import (
    MODULOS_MODELO_VALIDOS,
    VERSION_MODELO_JSON,
    cargar_modelo_json,
    serializar_modelo_json,
)
from core.mohr import (
    calcular_criterios_falla,
    calcular_esfuerzos_rotados,
    calcular_mohr_2d,
    generar_puntos_circulo,
)
from core.tutor_ia import (
    MODELO_POR_DEFECTO,
    TutorIA,
    TutorIAError,
    TutorIANoConfiguradoError,
    api_key_configurada,
    obtener_api_key,
)
from core.vigas import calcular_propiedades_seccion, calcular_viga_singularidad

__all__ = [
    "calcular_cilindro_presion",
    "calcular_combinados_3d",
    "construir_geometria_tramos_3d",
    "obtener_base_local",
    "calcular_propiedades_seccion",
    "calcular_viga_singularidad",
    "calcular_mohr_2d",
    "calcular_esfuerzos_rotados",
    "calcular_criterios_falla",
    "generar_puntos_circulo",
    "MODELO_POR_DEFECTO",
    "TutorIA",
    "TutorIAError",
    "TutorIANoConfiguradoError",
    "api_key_configurada",
    "obtener_api_key",
    "ExtractorImagen",
    "ExtractorImagenError",
    "ExtraccionEjercicioSchema",
    "MAX_DIMENSION_PX",
    "MAX_IMAGENES",
    "MODELO_EXTRACTOR_POR_DEFECTO",
    "MODELOS_RESPALDO_EXTRACTOR",
    "TAMANO_TOTAL_MAX_BYTES",
    "calcular_hash_imagenes",
    "normalizar_extraccion",
    "optimizar_imagen_bytes",
    "preparar_estado_cilindro_para_ui",
    "preparar_estado_combinado_3d_para_ui",
    "preparar_estado_mohr_para_ui",
    "preparar_estado_viga_para_ui",
    "validar_imagen_bytes",
    "MODULOS_MODELO_VALIDOS",
    "VERSION_MODELO_JSON",
    "cargar_modelo_json",
    "serializar_modelo_json",
]
