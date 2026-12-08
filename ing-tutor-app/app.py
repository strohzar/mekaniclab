"""Aplicación web educativa en Mecánica de Materiales y Diseño Mecánico."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Asegurar que la raíz ing-tutor-app esté en sys.path al lanzar desde cualquier directorio.
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.cilindros import calcular_cilindro_presion, evaluar_radio_recipiente  # noqa: E402
from core.combinados_3d import (  # noqa: E402
    analizar_pieza_3d,
    calcular_combinados_3d,
    construir_geometria_tramos_3d,
    generar_candidatos_seccion_3d,
    obtener_base_local,
)
from core.extractor_imagen import (  # noqa: E402
    MAX_IMAGENES,
    MODELO_EXTRACTOR_POR_DEFECTO,
    ExtractorImagen,
    ExtractorImagenError,
    calcular_hash_imagenes,
    preparar_estado_cilindro_para_ui,
    preparar_estado_combinado_3d_para_ui,
    preparar_estado_mohr_para_ui,
    preparar_estado_viga_para_ui,
)
from core.materiales import (  # noqa: E402
    PRESETS_CONCENTRADORES,
    listar_nombres_materiales,
    obtener_material,
)
from core.modelos_json import cargar_modelo_json, serializar_modelo_json  # noqa: E402
from core.mohr import calcular_mohr_2d  # noqa: E402
from core.tutor_ia import MODELO_POR_DEFECTO, TutorIA, TutorIAError  # noqa: E402
from core.unidades import (  # noqa: E402
    UNIDADES_CARGA_DIST,
    UNIDADES_ESFUERZO,
    UNIDADES_FUERZA,
    UNIDADES_LONGITUD,
    UNIDADES_MOMENTO,
    convertir_carga_distribuida,
    convertir_esfuerzo,
    convertir_fuerza,
    convertir_longitud,
    convertir_momento,
    unidades_canonicas_modulo,
)
from core.vigas import calcular_viga_singularidad, convertir_poleas_a_cargas  # noqa: E402
from ui.graficos import (  # noqa: E402
    crear_esquema_elemento_plano_editable,
    crear_grafico_circulo_mohr,
    crear_grafico_dcl_viga,
    crear_grafico_diagramas_v_m,
    crear_grafico_distribucion_cilindro,
    crear_grafico_elemento_diferencial,
    crear_grafico_envolvente_falla,
    crear_grafico_seccion_viga,
)
from ui.graficos_3d import (  # noqa: E402
    crear_grafico_esquema_3d,
    crear_grafico_seccion_3d,
)
from ui.selector_visual import (  # noqa: E402
    TARJETAS_PLANTILLAS_3D,
    TARJETAS_RECIPIENTES,
    TARJETAS_SECCIONES,
    crear_esquema_recipiente_acotado,
    crear_vista_previa_pieza_3d,
    renderizar_selector_tarjetas_svg,
)
from ui.tutoriales import renderizar_modulo_tutoriales  # noqa: E402

MODULO_MOHR = "Esfuerzos y Falla Estática (Mohr 2D)"
MODULO_CILINDROS = "Recipientes a Presión (Cilindro / Esfera)"
MODULO_VIGAS = "Vigas, Ejes y Esfuerzos Combinados (Singularidad)"
MODULO_3D = "Esfuerzos Combinados 3D (Postes / Ménsulas)"
MODULO_TUTORIALES = "Tutoriales paso a paso"
MODULO_RUTA = "Hoja de ruta de módulos"

_PESTANAS_MODULO: list[str] = [
    "📐 Modelador y Cálculo (0 tokens)",
    "📷 Importar desde Foto (Opcional · IA)",
    "🎓 Tutor IA y Chat (Opcional · IA)",
]

PRESETS_VIGAS: dict[str, dict[str, Any]] = {
    "beer_puntual": {
        "nombre": "Beer & Johnston — Apoyada puntual (MPa)",
        "vig_unidades": "MPa",
        "vig_longitud": 4.0,
        "vig_apoyo_modo": "simplemente_apoyada",
        "vig_xa": 0.0,
        "vig_xb": 4.0,
        "vig_sec_tipo": "rectangular",
        "vig_b": 100.0,
        "vig_h": 200.0,
        "vig_d": 50.0,
        "vig_do": 60.0,
        "vig_di": 40.0,
        "vig_bf": 120.0,
        "vig_tf": 15.0,
        "vig_tw": 6.0,
        "vig_usar_sy": True,
        "vig_sy": 250.0,
        "vig_cargas_tabla": [
            {"tipo": "puntual", "valor": -20.0, "valor_fin": None, "x_inicio": 2.0, "x_fin": 2.0},
        ],
    },
    "shigley_voladizo": {
        "nombre": "Shigley — Voladizo distribuido (ksi)",
        "vig_unidades": "ksi",
        "vig_longitud": 10.0,
        "vig_apoyo_modo": "empotrada_izq",
        "vig_xa": 0.0,
        "vig_xb": 10.0,
        "vig_sec_tipo": "rectangular",
        "vig_b": 4.0,
        "vig_h": 8.0,
        "vig_d": 3.0,
        "vig_do": 4.0,
        "vig_di": 2.5,
        "vig_bf": 5.0,
        "vig_tf": 0.5,
        "vig_tw": 0.3,
        "vig_usar_sy": True,
        "vig_sy": 36.0,
        "vig_cargas_tabla": [
            {"tipo": "distribuida", "valor": -2.0, "valor_fin": -2.0, "x_inicio": 0.0, "x_fin": 10.0},
        ],
    },
    "perfil_i_union": {
        "nombre": "Perfil I — Crítico unión alma-patín (MPa)",
        "vig_unidades": "MPa",
        "vig_longitud": 1.0,
        "vig_apoyo_modo": "simplemente_apoyada",
        "vig_xa": 0.0,
        "vig_xb": 1.0,
        "vig_sec_tipo": "perfil_i",
        "vig_b": 100.0,
        "vig_h": 200.0,
        "vig_d": 50.0,
        "vig_do": 60.0,
        "vig_di": 40.0,
        "vig_bf": 120.0,
        "vig_tf": 15.0,
        "vig_tw": 6.0,
        "vig_usar_sy": True,
        "vig_sy": 250.0,
        "vig_cargas_tabla": [
            {"tipo": "puntual", "valor": -200.0, "valor_fin": None, "x_inicio": 0.5, "x_fin": 0.5},
        ],
    },
    "eje_combinado": {
        "nombre": "Shigley — Eje flexión+torsión+axial (MPa)",
        "vig_unidades": "MPa",
        "vig_longitud": 1.0,
        "vig_apoyo_modo": "simplemente_apoyada",
        "vig_xa": 0.0,
        "vig_xb": 1.0,
        "vig_sec_tipo": "circular_maciza",
        "vig_b": 100.0,
        "vig_h": 200.0,
        "vig_d": 50.0,
        "vig_do": 60.0,
        "vig_di": 40.0,
        "vig_bf": 120.0,
        "vig_tf": 15.0,
        "vig_tw": 6.0,
        "vig_usar_sy": True,
        "vig_sy": 350.0,
        "vig_cargas_tabla": [
            {"tipo": "puntual", "valor": -10.0, "valor_fin": None, "x_inicio": 0.5, "x_fin": 0.5},
            {"tipo": "torque", "valor": 1.5, "valor_fin": None, "x_inicio": 1.0, "x_fin": 1.0},
            {"tipo": "axial", "valor": 20.0, "valor_fin": None, "x_inicio": 1.0, "x_fin": 1.0},
        ],
    },
    "beer_perfil_t": {
        "nombre": "Viga T asimétrica (MPa)",
        "vig_unidades": "MPa",
        "vig_longitud": 4.0,
        "vig_apoyo_modo": "simplemente_apoyada",
        "vig_xa": 0.0,
        "vig_xb": 4.0,
        "vig_sec_tipo": "perfil_t",
        "vig_b": 100.0,
        "vig_h": 180.0,
        "vig_d": 50.0,
        "vig_do": 60.0,
        "vig_di": 40.0,
        "vig_bf": 140.0,
        "vig_tf": 20.0,
        "vig_tw": 16.0,
        "vig_usar_sy": True,
        "vig_sy": 250.0,
        "vig_cargas_tabla": [
            {"tipo": "puntual", "valor": -30.0, "valor_fin": None, "x_inicio": 2.0, "x_fin": 2.0},
        ],
    },
    "eje_poleas": {
        "nombre": "Shigley — Eje con 2 poleas (MPa)",
        "vig_unidades": "MPa",
        "vig_longitud": 1.2,
        "vig_apoyo_modo": "simplemente_apoyada",
        "vig_apoyo_a_tipo": "pasador",
        "vig_apoyo_b_tipo": "rodillo",
        "vig_xa": 0.0,
        "vig_xb": 1.2,
        "vig_sec_tipo": "circular_maciza",
        "vig_b": 100.0,
        "vig_h": 200.0,
        "vig_d": 50.0,
        "vig_do": 60.0,
        "vig_di": 40.0,
        "vig_bf": 120.0,
        "vig_tf": 15.0,
        "vig_tw": 6.0,
        "vig_usar_sy": True,
        "vig_sy": 320.0,
        "vig_cargas_tabla": [],
        "vig_poleas": [
            {
                "etiqueta": "Polea C",
                "modo": "correa",
                "x": 0.4,
                "diametro": 200.0,
                "t1": 6.0,
                "t2": 2.0,
                "direccion_fuerza": "-y",
                "sentido_torque": 1,
            },
            {
                "etiqueta": "Polea D",
                "modo": "correa",
                "x": 0.9,
                "diametro": 300.0,
                "t1": 4.5,
                "t2": 1.8333,
                "direccion_fuerza": "-y",
                "sentido_torque": -1,
            },
        ],
    },
}

PRESETS_CILINDROS: dict[str, dict[str, Any]] = {
    "beer_delgada": {
        "nombre": "Beer & Johnston — Cilindro pared delgada (MPa)",
        "cil_geometria": "cilindro",
        "cil_unidades": "MPa",
        "cil_modo_teoria": "auto",
        "cil_ri": 200.0,
        "cil_espesor": 10.0,
        "cil_pi": 4.0,
        "cil_po": 0.0,
        "cil_cerrados": True,
        "cil_axial": 0.0,
        "cil_torque": 0.0,
        "cil_usar_sy": True,
        "cil_sy": 250.0,
    },
    "shigley_lame": {
        "nombre": "Shigley — Cilindro Lamé gruesa (ksi)",
        "cil_geometria": "cilindro",
        "cil_unidades": "ksi",
        "cil_modo_teoria": "auto",
        "cil_ri": 4.0,
        "cil_espesor": 2.0,
        "cil_pi": 10.0,
        "cil_po": 0.0,
        "cil_cerrados": True,
        "cil_axial": 0.0,
        "cil_torque": 0.0,
        "cil_usar_sy": True,
        "cil_sy": 42.0,
    },
    "combinado_torsion": {
        "nombre": "Cilindro con torsión y axial (MPa)",
        "cil_geometria": "cilindro",
        "cil_unidades": "MPa",
        "cil_modo_teoria": "auto",
        "cil_ri": 50.0,
        "cil_espesor": 10.0,
        "cil_pi": 12.0,
        "cil_po": 0.0,
        "cil_cerrados": True,
        "cil_axial": 80.0,
        "cil_torque": 8000.0,
        "cil_usar_sy": True,
        "cil_sy": 300.0,
    },
    "esfera_delgada": {
        "nombre": "Esfera pared delgada (MPa)",
        "cil_geometria": "esfera",
        "cil_unidades": "MPa",
        "cil_modo_teoria": "auto",
        "cil_ri": 500.0,
        "cil_espesor": 10.0,
        "cil_pi": 2.4,
        "cil_po": 0.0,
        "cil_cerrados": True,
        "cil_axial": 0.0,
        "cil_torque": 0.0,
        "cil_usar_sy": True,
        "cil_sy": 250.0,
    },
    "esfera_gruesa_lame": {
        "nombre": "Esfera Lamé pared gruesa (ksi)",
        "cil_geometria": "esfera",
        "cil_unidades": "ksi",
        "cil_modo_teoria": "auto",
        "cil_ri": 4.0,
        "cil_espesor": 2.0,
        "cil_pi": 12.0,
        "cil_po": 0.0,
        "cil_cerrados": True,
        "cil_axial": 0.0,
        "cil_torque": 0.0,
        "cil_usar_sy": True,
        "cil_sy": 42.0,
    },
}

PRESETS: dict[str, dict[str, Any]] = {
    "beer_johnston": {
        "nombre": "Beer & Johnston (MPa)",
        "unidades": "MPa",
        "sigma_x": 50.0,
        "sigma_y": -10.0,
        "tau_xy": 40.0,
        "theta_deg": 30.0,
        "usar_sy": True,
        "sy": 250.0,
    },
    "shigley": {
        "nombre": "Shigley — Mismo signo (ksi)",
        "unidades": "ksi",
        "sigma_x": 12.0,
        "sigma_y": 6.0,
        "tau_xy": 4.0,
        "theta_deg": 0.0,
        "usar_sy": True,
        "sy": 42.0,
    },
    "cortante_puro": {
        "nombre": "Cortante puro — VM vs Tresca (MPa)",
        "unidades": "MPa",
        "sigma_x": 0.0,
        "sigma_y": 0.0,
        "tau_xy": 100.0,
        "theta_deg": 45.0,
        "usar_sy": True,
        "sy": 185.0,
    },
}

PRESETS_3D: dict[str, dict[str, Any]] = {
    "beer_p873_h": {
        "nombre": "Beer & Johnston P8.73 — Punto H (ksi)",
        "c3d_unidades": "ksi",
        "c3d_eje_corte": "+y",
        "c3d_ox": 0.0,
        "c3d_oy": 4.0,
        "c3d_oz": 0.0,
        "c3d_sec_tipo": "circular_maciza",
        "c3d_d": 2.4,
        "c3d_do": 3.0,
        "c3d_di": 1.8,
        "c3d_b1": 2.0,
        "c3d_b2": 4.0,
        "c3d_h": 8.0,
        "c3d_bf": 5.0,
        "c3d_tf": 0.5,
        "c3d_tw": 0.3,
        "c3d_h_etiqueta": "H",
        "c3d_h_modo": "preset",
        "c3d_h_posicion": "borde_e1_pos",
        "c3d_h_angulo": 0.0,
        "c3d_h_c1": 1.2,
        "c3d_h_c2": 0.0,
        "c3d_usar_sy": True,
        "c3d_sy": 36.0,
        "c3d_plantilla": "poste_l",
        "c3d_tpl_l1": 12.0,
        "c3d_tpl_eje1": "+y",
        "c3d_tpl_l2": 6.0,
        "c3d_tpl_eje2": "+x",
        "c3d_tpl_l3": 4.0,
        "c3d_tpl_eje3": "+z",
        "c3d_insp_auto_crit": False,
        "c3d_insp_tramo_idx": 0,
        "c3d_insp_frac": 4.0 / 12.0,
        "c3d_tramos": [
            {"etiqueta": "Poste vertical", "dx": 0.0, "dy": 12.0, "dz": 0.0},
            {"etiqueta": "Brazo horizontal", "dx": 6.0, "dy": 0.0, "dz": 0.0},
        ],
        "c3d_nodos_tramos": [[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [6.0, 12.0, 0.0]],
        "c3d_cargas": [
            {
                "etiqueta": "F (D->E)",
                "modo": "direccion",
                "magnitud": 2.8,
                "punto_aplicacion": [6.0, 12.0, 0.0],
                "punto_destino": [6.0, 0.0, -5.0],
            }
        ],
    },
    "beer_p873_k": {
        "nombre": "Beer & Johnston P8.73 — Punto K (ksi)",
        "c3d_unidades": "ksi",
        "c3d_eje_corte": "+y",
        "c3d_ox": 0.0,
        "c3d_oy": 4.0,
        "c3d_oz": 0.0,
        "c3d_sec_tipo": "circular_maciza",
        "c3d_d": 2.4,
        "c3d_do": 3.0,
        "c3d_di": 1.8,
        "c3d_b1": 2.0,
        "c3d_b2": 4.0,
        "c3d_h": 8.0,
        "c3d_bf": 5.0,
        "c3d_tf": 0.5,
        "c3d_tw": 0.3,
        "c3d_h_etiqueta": "K",
        "c3d_h_modo": "preset",
        "c3d_h_posicion": "borde_e2_pos",
        "c3d_h_angulo": 90.0,
        "c3d_h_c1": 0.0,
        "c3d_h_c2": 1.2,
        "c3d_usar_sy": True,
        "c3d_sy": 36.0,
        "c3d_plantilla": "poste_l",
        "c3d_tpl_l1": 12.0,
        "c3d_tpl_eje1": "+y",
        "c3d_tpl_l2": 6.0,
        "c3d_tpl_eje2": "+x",
        "c3d_tpl_l3": 4.0,
        "c3d_tpl_eje3": "+z",
        "c3d_insp_auto_crit": False,
        "c3d_insp_tramo_idx": 0,
        "c3d_insp_frac": 4.0 / 12.0,
        "c3d_tramos": [
            {"etiqueta": "Poste vertical", "dx": 0.0, "dy": 12.0, "dz": 0.0},
            {"etiqueta": "Brazo horizontal", "dx": 6.0, "dy": 0.0, "dz": 0.0},
        ],
        "c3d_nodos_tramos": [[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [6.0, 12.0, 0.0]],
        "c3d_cargas": [
            {
                "etiqueta": "F (D->E)",
                "modo": "direccion",
                "magnitud": 2.8,
                "punto_aplicacion": [6.0, 12.0, 0.0],
                "punto_destino": [6.0, 0.0, -5.0],
            }
        ],
    },
    "mensula_rect_mpa": {
        "nombre": "Ménsula rectangular 3D (MPa)",
        "c3d_unidades": "MPa",
        "c3d_eje_corte": "+x",
        "c3d_ox": 0.0,
        "c3d_oy": 0.0,
        "c3d_oz": 0.0,
        "c3d_sec_tipo": "rectangular",
        "c3d_d": 60.0,
        "c3d_do": 80.0,
        "c3d_di": 50.0,
        "c3d_b1": 50.0,
        "c3d_b2": 100.0,
        "c3d_h": 180.0,
        "c3d_bf": 140.0,
        "c3d_tf": 20.0,
        "c3d_tw": 16.0,
        "c3d_h_etiqueta": "H",
        "c3d_h_modo": "preset",
        "c3d_h_posicion": "centro_borde_e1_pos",
        "c3d_h_angulo": 0.0,
        "c3d_h_c1": 25.0,
        "c3d_h_c2": 0.0,
        "c3d_usar_sy": True,
        "c3d_sy": 250.0,
        "c3d_plantilla": "poste_l",
        "c3d_tpl_l1": 1.2,
        "c3d_tpl_eje1": "+x",
        "c3d_tpl_l2": 0.4,
        "c3d_tpl_eje2": "+z",
        "c3d_tpl_l3": 0.5,
        "c3d_tpl_eje3": "+y",
        "c3d_insp_auto_crit": False,
        "c3d_insp_tramo_idx": 0,
        "c3d_insp_frac": 0.0,
        "c3d_tramos": [
            {"etiqueta": "Tramo X", "dx": 1.2, "dy": 0.0, "dz": 0.0},
            {"etiqueta": "Brazo Z", "dx": 0.0, "dy": 0.0, "dz": 0.4},
        ],
        "c3d_nodos_tramos": [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.2, 0.0, 0.4]],
        "c3d_cargas": [
            {
                "etiqueta": "F1",
                "modo": "componentes",
                "componentes": [-2.0, -4.0, -3.0],
                "punto_aplicacion": [1.2, 0.0, 0.4],
            }
        ],
    },
    "mensula_perfil_t_mpa": {
        "nombre": "Ménsula Perfil T 3D (MPa)",
        "c3d_unidades": "MPa",
        "c3d_eje_corte": "+x",
        "c3d_ox": 0.0,
        "c3d_oy": 0.0,
        "c3d_oz": 0.0,
        "c3d_sec_tipo": "perfil_t",
        "c3d_d": 60.0,
        "c3d_do": 80.0,
        "c3d_di": 50.0,
        "c3d_b1": 50.0,
        "c3d_b2": 100.0,
        "c3d_h": 180.0,
        "c3d_bf": 140.0,
        "c3d_tf": 20.0,
        "c3d_tw": 16.0,
        "c3d_h_etiqueta": "H",
        "c3d_h_modo": "preset",
        "c3d_h_posicion": "union_alma_patin",
        "c3d_h_angulo": 0.0,
        "c3d_h_c1": 0.0,
        "c3d_h_c2": 0.0,
        "c3d_usar_sy": True,
        "c3d_sy": 250.0,
        "c3d_plantilla": "poste_l",
        "c3d_tpl_l1": 1.0,
        "c3d_tpl_eje1": "+x",
        "c3d_tpl_l2": 0.3,
        "c3d_tpl_eje2": "+z",
        "c3d_tpl_l3": 0.5,
        "c3d_tpl_eje3": "+y",
        "c3d_insp_auto_crit": False,
        "c3d_insp_tramo_idx": 0,
        "c3d_insp_frac": 0.0,
        "c3d_tramos": [
            {"etiqueta": "Viga X", "dx": 1.0, "dy": 0.0, "dz": 0.0},
            {"etiqueta": "Brazo Z", "dx": 0.0, "dy": 0.0, "dz": 0.3},
        ],
        "c3d_nodos_tramos": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.3]],
        "c3d_cargas": [
            {
                "etiqueta": "P1",
                "modo": "componentes",
                "componentes": [-20.0, 0.0, -30.0],
                "punto_aplicacion": [1.0, 0.0, 0.0],
            }
        ],
    },
}


def _inicializar_estado() -> None:
    """Inicializa los valores por defecto en st.session_state una sola vez."""
    defaults = PRESETS["beer_johnston"]
    claves = ("unidades", "sigma_x", "sigma_y", "tau_xy", "theta_deg", "usar_sy", "sy")
    for clave in claves:
        if clave not in st.session_state:
            st.session_state[clave] = defaults[clave]

    if "modulo_activo" not in st.session_state:
        st.session_state["modulo_activo"] = MODULO_MOHR
    for clave_flag in (
        "mohr_analisis_activo",
        "cil_analisis_activo",
        "vig_analisis_activo",
        "c3d_analisis_activo",
    ):
        if clave_flag not in st.session_state:
            st.session_state[clave_flag] = False

    for prefijo in ("tutor", "cil_tutor", "vig_tutor", "c3d_tutor"):
        if f"{prefijo}_explicacion" not in st.session_state:
            st.session_state[f"{prefijo}_explicacion"] = None
        if f"{prefijo}_explicacion_firma" not in st.session_state:
            st.session_state[f"{prefijo}_explicacion_firma"] = None
        if f"{prefijo}_chat_historial" not in st.session_state:
            st.session_state[f"{prefijo}_chat_historial"] = []
    if "extraccion_pendiente" not in st.session_state:
        st.session_state["extraccion_pendiente"] = None
    if "extraccion_confirmada_msg" not in st.session_state:
        st.session_state["extraccion_confirmada_msg"] = None
    if "extraccion_cache_msg" not in st.session_state:
        st.session_state["extraccion_cache_msg"] = None
    if "cache_extracciones_sha256" not in st.session_state:
        st.session_state["cache_extracciones_sha256"] = {}
    if "usuario_gemini_api_key" not in st.session_state:
        st.session_state["usuario_gemini_api_key"] = ""
    if "modelo_json_msg" not in st.session_state:
        st.session_state["modelo_json_msg"] = None

    defaults_cil = PRESETS_CILINDROS["beer_delgada"]
    for clave, valor in defaults_cil.items():
        if clave != "nombre" and clave not in st.session_state:
            st.session_state[clave] = valor

    defaults_vig = PRESETS_VIGAS["beer_puntual"]
    for clave, valor in defaults_vig.items():
        if clave != "nombre" and clave not in st.session_state:
            st.session_state[clave] = list(valor) if isinstance(valor, list) else valor
    if "vig_editor_version" not in st.session_state:
        st.session_state["vig_editor_version"] = 0

    defaults_3d = PRESETS_3D["beer_p873_h"]
    for clave, valor in defaults_3d.items():
        if clave != "nombre" and clave not in st.session_state:
            st.session_state[clave] = copy.deepcopy(valor) if isinstance(valor, list) else valor
    if "c3d_editor_version" not in st.session_state:
        st.session_state["c3d_editor_version"] = 0

    for prefijo in ("", "cil_", "vig_", "c3d_"):
        unidades_p = st.session_state.get(f"{prefijo}unidades", "MPa")
        sy_def = float(st.session_state.get(f"{prefijo}sy", 250.0 if unidades_p == "MPa" else 36.0))
        sut_def = 400.0 if unidades_p == "MPa" else 58.0
        defaults_diseno = {
            f"{prefijo}material_sel": "Personalizado",
            f"{prefijo}tipo_material": "ductil",
            f"{prefijo}syc": sy_def,
            f"{prefijo}usar_fragiles": False,
            f"{prefijo}sut": sut_def,
            f"{prefijo}suc": sut_def,
            f"{prefijo}usar_kt": False,
            f"{prefijo}kt_preset": "Sin concentrador (Kt = 1.00, Kts = 1.00)",
            f"{prefijo}kt": 1.0,
            f"{prefijo}kts": 1.0,
        }
        for clave, valor in defaults_diseno.items():
            if clave not in st.session_state:
                st.session_state[clave] = valor

    # Estado para inspectores libres y constructores fáciles
    extras_ui = {
        "cil_r_eval": float(st.session_state["cil_ri"]),
        "cil_r_eval_auto_crit": True,
        "cil_ultimo_clic_fig": None,
        "vig_q_tipo": "puntual",
        "vig_q_valor": -10.0,
        "vig_q_valor_fin": -10.0,
        "vig_q_x": 2.0,
        "vig_q_x_fin": 4.0,
        "vig_apoyo_a_tipo": "pasador",
        "vig_apoyo_b_tipo": "rodillo",
        "vig_poleas": [],
        "vig_pol_etq": "Polea C",
        "vig_pol_modo": "correa",
        "vig_pol_x": 0.5,
        "vig_pol_diam": 200.0,
        "vig_pol_t1": 5.0,
        "vig_pol_t2": 1.5,
        "vig_pol_ft": 4.0,
        "vig_pol_phi": 20.0,
        "vig_pol_dir": "-y",
        "vig_pol_sent": 1,
        "c3d_libre_eje": "+x",
        "c3d_libre_len": 1.0,
        "c3d_libre_etq": "",
        "c3d_ql_etq": "F1",
        "c3d_ql_nodo": -1,
        "c3d_ql_modo": "eje",
        "c3d_ql_eje": "-y",
        "c3d_ql_mag": 5.0,
        "c3d_ql_dx": 0.0,
        "c3d_ql_dy": 0.0,
        "c3d_ql_dz": 0.0,
        "c3d_ql_ex": 0.0,
        "c3d_ql_ey": 0.0,
        "c3d_ql_ez": -1.0,
        "c3d_ql_fx": 0.0,
        "c3d_ql_fy": -5.0,
        "c3d_ql_fz": 0.0,
        "c3d_insp_auto_crit": True,
        "c3d_ultimo_clic_sec": None,
    }
    for clave, valor in extras_ui.items():
        if clave not in st.session_state:
            st.session_state[clave] = copy.deepcopy(valor) if isinstance(valor, list) else valor

    # Selectores flexibles de unidades por magnitud (sin cambiar defaults existentes)
    for pref_u, sist_u in (
        ("", st.session_state.get("unidades", "MPa")),
        ("cil_", st.session_state.get("cil_unidades", "MPa")),
        ("vig_", st.session_state.get("vig_unidades", "MPa")),
        ("c3d_", st.session_state.get("c3d_unidades", "ksi")),
    ):
        _sincronizar_unidades_modulo(pref_u, str(sist_u), solo_si_faltan=True)
    # Por defecto al iniciar manualmente antes de pulsar un preset, dejar 3D listo para sugerir crítico #1
    if "c3d_insp_auto_crit_init" not in st.session_state:
        st.session_state["c3d_insp_auto_crit"] = True
        st.session_state["c3d_insp_auto_crit_init"] = True


def _obtener_api_key_sesion() -> str | None:
    """Devuelve la GEMINI_API_KEY pegada en sesión si es válida, o None para usar Secrets/.env."""
    limpia = str(st.session_state.get("usuario_gemini_api_key") or "").strip()
    if limpia in {"", "tu_clave_aqui", "your_api_key_here"}:
        return None
    return limpia


def _sincronizar_unidades_modulo(prefijo: str, sistema: str, solo_si_faltan: bool = False) -> None:
    """Fija los selectores de unidades del módulo a las unidades canónicas de `'MPa'` o `'ksi'`."""
    sist = "MPa" if sistema == "MPa" else "ksi"
    asignaciones: dict[str, str] = {}
    if prefijo == "":
        can = unidades_canonicas_modulo("mohr_2d", sist)
        asignaciones = {"mohr_u_esf": can["esfuerzo"], "u_mat": can["esfuerzo"]}
    elif prefijo == "cil_":
        can = unidades_canonicas_modulo("cilindro_presion", sist)
        asignaciones = {
            "cil_u_ri": can["longitud"],
            "cil_u_t": can["longitud"],
            "cil_u_p": can["esfuerzo"],
            "cil_u_f": can["fuerza"],
            "cil_u_tq": can["momento"],
            "cil_u_mat": can["esfuerzo"],
        }
    elif prefijo == "vig_":
        can = unidades_canonicas_modulo("viga_eje", sist)
        asignaciones = {
            "vig_u_len": can["longitud_viga"],
            "vig_u_xa": can["longitud_viga"],
            "vig_u_xb": can["longitud_viga"],
            "vig_u_sec": can["longitud_sec"],
            "vig_q_u_val": can["fuerza"],
            "vig_q_u_dist": can["distribuida"],
            "vig_q_u_mom": can["momento"],
            "vig_q_u_x": can["longitud_viga"],
            "vig_pol_u_x": can["longitud_viga"],
            "vig_pol_u_d": can["longitud_sec"],
            "vig_pol_u_f": can["fuerza"],
            "vig_u_mat": can["esfuerzo"],
        }
    elif prefijo == "c3d_":
        can = unidades_canonicas_modulo("combinado_3d", sist)
        asignaciones = {
            "c3d_u_tramo": can["longitud_tramo"],
            "c3d_u_sec": can["longitud_sec"],
            "c3d_ql_u_f": can["fuerza"],
            "c3d_ql_u_m": can["momento"],
            "c3d_ql_u_coord": can["longitud_tramo"],
            "c3d_u_mat": can["esfuerzo"],
        }
    for clave, valor in asignaciones.items():
        if not solo_si_faltan or clave not in st.session_state:
            st.session_state[clave] = valor


def _limpiar_tutor(prefijo: str = "tutor") -> None:
    """Callback para reiniciar la explicación y el historial del mini-chat."""
    st.session_state[f"{prefijo}_explicacion"] = None
    st.session_state[f"{prefijo}_explicacion_firma"] = None
    st.session_state[f"{prefijo}_chat_historial"] = []


def _precargar_revision_desde_extraccion(extraccion: dict[str, Any]) -> None:
    """Carga los valores extraídos en las claves editables de revisión previa."""
    estado_ui = preparar_estado_mohr_para_ui(extraccion)
    estado_cil = preparar_estado_cilindro_para_ui(extraccion)
    estado_vig = preparar_estado_viga_para_ui(extraccion)
    estado_3d = preparar_estado_combinado_3d_para_ui(extraccion)
    material = extraccion.get("material") or {}
    vig = extraccion.get("viga_eje") or {}

    st.session_state["rev_tipo_problema"] = extraccion.get("tipo_problema", "mohr_2d")
    st.session_state["rev_enunciado_resumen"] = extraccion.get("enunciado_resumen") or ""
    st.session_state["rev_material_nombre"] = material.get("nombre") or ""

    # Campos Mohr 2D
    st.session_state["rev_unidades"] = estado_ui["unidades"]
    st.session_state["rev_sigma_x"] = estado_ui["sigma_x"]
    st.session_state["rev_sigma_y"] = estado_ui["sigma_y"]
    st.session_state["rev_tau_xy"] = estado_ui["tau_xy"]
    st.session_state["rev_theta_deg"] = estado_ui["theta_deg"]
    st.session_state["rev_usar_sy"] = estado_ui["usar_sy"]
    st.session_state["rev_sy"] = estado_ui["sy"]

    # Campos Cilindro / Esfera a presión (Fase B / 1)
    st.session_state["rev_cil_geometria"] = estado_cil["geometria"]
    st.session_state["rev_cil_ri"] = estado_cil["r_i"]
    st.session_state["rev_cil_ro"] = estado_cil["r_o"]
    st.session_state["rev_cil_t"] = estado_cil["espesor"]
    st.session_state["rev_cil_unidad_len"] = estado_cil["unidad_longitud"]
    st.session_state["rev_cil_pi"] = estado_cil["p_i"]
    st.session_state["rev_cil_po"] = estado_cil["p_o"]
    st.session_state["rev_cil_axial"] = estado_cil["carga_axial"]
    st.session_state["rev_cil_torque"] = estado_cil["torque"]
    st.session_state["rev_cil_cerrados"] = estado_cil["extremos_cerrados"]

    # Campos Viga / Eje (Fase C)
    st.session_state["rev_vig_longitud"] = estado_vig["longitud"]
    st.session_state["rev_vig_unidad_len"] = estado_vig["unidad_longitud"]
    st.session_state["rev_vig_sec_tipo"] = estado_vig["seccion_tipo"]
    st.session_state["rev_vig_apoyo_modo"] = estado_vig["apoyo_modo"]
    st.session_state["rev_vig_xa"] = estado_vig["x_a"]
    st.session_state["rev_vig_xb"] = estado_vig["x_b"]
    st.session_state["rev_vig_b"] = estado_vig["dim_b"]
    st.session_state["rev_vig_h"] = estado_vig["dim_h"]
    st.session_state["rev_vig_d"] = estado_vig["dim_d"]
    st.session_state["rev_vig_cargas"] = estado_vig["cargas"]
    st.session_state["rev_vig_apoyos"] = vig.get("descripcion_apoyos") or ""
    st.session_state["rev_vig_cargas_txt"] = vig.get("descripcion_cargas") or ""

    # Campos Combinados 3D
    st.session_state["rev_c3d_eje_corte"] = estado_3d["eje_corte"]
    st.session_state["rev_c3d_ox"] = float(estado_3d["origen_corte"][0])
    st.session_state["rev_c3d_oy"] = float(estado_3d["origen_corte"][1])
    st.session_state["rev_c3d_oz"] = float(estado_3d["origen_corte"][2])
    st.session_state["rev_c3d_sec_tipo"] = estado_3d["seccion_tipo"]
    st.session_state["rev_c3d_d"] = estado_3d["dim_d"]
    st.session_state["rev_c3d_do"] = estado_3d["dim_do"]
    st.session_state["rev_c3d_di"] = estado_3d["dim_di"]
    st.session_state["rev_c3d_b1"] = estado_3d["dim_b1"]
    st.session_state["rev_c3d_b2"] = estado_3d["dim_b2"]
    st.session_state["rev_c3d_h"] = estado_3d["dim_h"]
    st.session_state["rev_c3d_bf"] = estado_3d["dim_bf"]
    st.session_state["rev_c3d_tf"] = estado_3d["dim_tf"]
    st.session_state["rev_c3d_tw"] = estado_3d["dim_tw"]
    st.session_state["rev_c3d_h_etq"] = estado_3d["punto_h_etiqueta"]
    st.session_state["rev_c3d_h_modo"] = estado_3d["punto_h_modo"]
    st.session_state["rev_c3d_h_pos"] = estado_3d["punto_h_posicion"]
    st.session_state["rev_c3d_h_ang"] = estado_3d["punto_h_angulo_deg"]
    st.session_state["rev_c3d_h_c1"] = estado_3d["punto_h_c1"]
    st.session_state["rev_c3d_h_c2"] = estado_3d["punto_h_c2"]
    st.session_state["rev_c3d_cargas"] = copy.deepcopy(estado_3d["cargas"])
    st.session_state["rev_c3d_cargas_json"] = json.dumps(estado_3d["cargas"], ensure_ascii=False, indent=2)


def _construir_extraccion_editada(base: dict[str, Any]) -> dict[str, Any]:
    """Construye una copia del diccionario extraído reflejando las ediciones del usuario."""
    actualizada = dict(base)
    tipo_actual = st.session_state.get("rev_tipo_problema", base.get("tipo_problema", "mohr_2d"))
    actualizada["tipo_problema"] = tipo_actual
    actualizada["enunciado_resumen"] = st.session_state.get("rev_enunciado_resumen", base.get("enunciado_resumen", ""))
    actualizada["unidades_app"] = st.session_state.get("rev_unidades", base.get("unidades_app", "MPa"))
    actualizada["material"] = {
        "nombre": (st.session_state.get("rev_material_nombre") or "").strip() or None,
        "sy": float(st.session_state["rev_sy"]) if st.session_state.get("rev_usar_sy") else None,
    }

    if tipo_actual == "mohr_2d":
        actualizada["mohr_2d"] = {
            "sigma_x": float(st.session_state.get("rev_sigma_x", 0.0)),
            "sigma_y": float(st.session_state.get("rev_sigma_y", 0.0)),
            "tau_xy": float(st.session_state.get("rev_tau_xy", 0.0)),
            "theta_deg": float(st.session_state.get("rev_theta_deg", 0.0)),
            "notas_signos": (base.get("mohr_2d") or {}).get("notas_signos"),
        }
    elif tipo_actual == "cilindro_presion":
        actualizada["cilindro_presion"] = {
            "geometria": st.session_state.get("rev_cil_geometria", "cilindro"),
            "radio_interno": float(st.session_state.get("rev_cil_ri", 0.0)),
            "radio_externo": float(st.session_state.get("rev_cil_ro", 0.0)),
            "espesor": float(st.session_state.get("rev_cil_t", 0.0)),
            "unidad_longitud": st.session_state.get("rev_cil_unidad_len", "mm"),
            "presion_interna": float(st.session_state.get("rev_cil_pi", 0.0)),
            "presion_externa": float(st.session_state.get("rev_cil_po", 0.0)),
            "carga_axial": float(st.session_state.get("rev_cil_axial", 0.0)),
            "torque": float(st.session_state.get("rev_cil_torque", 0.0)),
            "extremos_cerrados": bool(st.session_state.get("rev_cil_cerrados", True)),
        }
    elif tipo_actual == "viga_eje":
        actualizada["viga_eje"] = {
            "longitud": float(st.session_state.get("rev_vig_longitud", 4.0)),
            "unidad_longitud": st.session_state.get("rev_vig_unidad_len", "m"),
            "seccion_tipo": st.session_state.get("rev_vig_sec_tipo", "rectangular"),
            "tipo_apoyo_sugerido": st.session_state.get("rev_vig_apoyo_modo", "simplemente_apoyada"),
            "apoyos_x": [
                float(st.session_state.get("rev_vig_xa", 0.0)),
                float(st.session_state.get("rev_vig_xb", 4.0)),
            ],
            "dim_b": float(st.session_state.get("rev_vig_b", 100.0)),
            "dim_h": float(st.session_state.get("rev_vig_h", 200.0)),
            "dim_d": float(st.session_state.get("rev_vig_d", 50.0)),
            "cargas_estructuradas": st.session_state.get("rev_vig_cargas", []),
            "descripcion_apoyos": (st.session_state.get("rev_vig_apoyos") or "").strip() or None,
            "descripcion_cargas": (st.session_state.get("rev_vig_cargas_txt") or "").strip() or None,
        }
    elif tipo_actual == "combinado_3d":
        cargas_edit = st.session_state.get("rev_c3d_cargas", [])
        txt_json = st.session_state.get("rev_c3d_cargas_json")
        if isinstance(txt_json, str) and txt_json.strip():
            try:
                parsed = json.loads(txt_json)
                if isinstance(parsed, list):
                    cargas_edit = parsed
            except json.JSONDecodeError:
                pass
        actualizada["combinado_3d"] = {
            "eje_corte": st.session_state.get("rev_c3d_eje_corte", "+y"),
            "origen_corte": [
                float(st.session_state.get("rev_c3d_ox", 0.0)),
                float(st.session_state.get("rev_c3d_oy", 0.0)),
                float(st.session_state.get("rev_c3d_oz", 0.0)),
            ],
            "seccion_tipo": st.session_state.get("rev_c3d_sec_tipo", "circular_maciza"),
            "diametro": float(st.session_state.get("rev_c3d_d", 2.4)),
            "diametro_int": float(st.session_state.get("rev_c3d_di", 1.8)),
            "ancho_b1": float(st.session_state.get("rev_c3d_b1", 2.0)),
            "alto_b2": float(st.session_state.get("rev_c3d_b2", 4.0)),
            "cargas": cargas_edit,
            "punto_h_etiqueta": st.session_state.get("rev_c3d_h_etq", "H"),
            "punto_h_posicion": st.session_state.get("rev_c3d_h_pos", "borde_e1_pos"),
            "punto_h_angulo_deg": float(st.session_state.get("rev_c3d_h_ang", 0.0)),
            "punto_h_c1": float(st.session_state.get("rev_c3d_h_c1", 0.0)),
            "punto_h_c2": float(st.session_state.get("rev_c3d_h_c2", 0.0)),
        }
    return actualizada


def _limpiar_claves_revision() -> None:
    """Elimina las claves temporales de revisión de session_state."""
    for clave in list(st.session_state.keys()):
        if clave.startswith("rev_"):
            del st.session_state[clave]


def _guardar_cambios_lectura() -> None:
    """Callback para guardar correcciones del estudiante en la lectura pendiente."""
    base = st.session_state.get("extraccion_pendiente")
    if base is not None:
        st.session_state["extraccion_pendiente"] = _construir_extraccion_editada(base)
        st.session_state["extraccion_confirmada_msg"] = "Cambios guardados en la lectura del ejercicio."


def _aplicar_revision_a_mohr() -> None:
    """Callback que confirma los datos verificados y los envía al cálculo Mohr 2D."""
    mapeo = (
        ("rev_unidades", "unidades"),
        ("rev_sigma_x", "sigma_x"),
        ("rev_sigma_y", "sigma_y"),
        ("rev_tau_xy", "tau_xy"),
        ("rev_theta_deg", "theta_deg"),
        ("rev_usar_sy", "usar_sy"),
        ("rev_sy", "sy"),
    )
    for clave_rev, clave_dest in mapeo:
        if clave_rev in st.session_state:
            st.session_state[clave_dest] = st.session_state[clave_rev]

    st.session_state["extraccion_pendiente"] = None
    _limpiar_claves_revision()
    _sincronizar_unidades_modulo("", str(st.session_state.get("unidades", "MPa")))
    st.session_state["tutor_explicacion"] = None
    st.session_state["tutor_explicacion_firma"] = None
    st.session_state["mohr_analisis_activo"] = True
    st.session_state["modulo_activo"] = MODULO_MOHR
    st.session_state["extraccion_confirmada_msg"] = (
        "Parámetros confirmados y cargados en el motor determinista de Mohr 2D."
    )


def _aplicar_revision_a_cilindro() -> None:
    """Callback que confirma los datos verificados de cilindro y los envía al módulo Cilindros."""
    unidades = st.session_state.get("rev_unidades", "MPa")
    ri = max(0.01, float(st.session_state.get("rev_cil_ri", 100.0)))
    t_edit = float(st.session_state.get("rev_cil_t", 0.0))
    ro_edit = float(st.session_state.get("rev_cil_ro", 0.0))
    espesor = t_edit if t_edit > 0.0 else (ro_edit - ri if ro_edit > ri else 10.0)

    st.session_state["cil_geometria"] = (
        st.session_state.get("rev_cil_geometria")
        if st.session_state.get("rev_cil_geometria") in ("cilindro", "esfera")
        else "cilindro"
    )
    st.session_state["cil_unidades"] = unidades if unidades in ("MPa", "ksi") else "MPa"
    st.session_state["cil_modo_teoria"] = "auto"
    st.session_state["cil_ri"] = ri
    st.session_state["cil_espesor"] = max(0.01, float(espesor))
    st.session_state["cil_pi"] = max(0.0, float(st.session_state.get("rev_cil_pi", 0.0)))
    st.session_state["cil_po"] = max(0.0, float(st.session_state.get("rev_cil_po", 0.0)))
    st.session_state["cil_cerrados"] = bool(st.session_state.get("rev_cil_cerrados", True))
    st.session_state["cil_axial"] = float(st.session_state.get("rev_cil_axial", 0.0))
    st.session_state["cil_torque"] = float(st.session_state.get("rev_cil_torque", 0.0))
    st.session_state["cil_usar_sy"] = bool(st.session_state.get("rev_usar_sy", False))
    st.session_state["cil_sy"] = max(1.0, float(st.session_state.get("rev_sy", 250.0)))

    st.session_state["extraccion_pendiente"] = None
    _limpiar_claves_revision()
    _sincronizar_unidades_modulo("cil_", str(st.session_state.get("cil_unidades", "MPa")))
    st.session_state["cil_tutor_explicacion"] = None
    st.session_state["cil_tutor_explicacion_firma"] = None
    st.session_state["cil_r_eval_auto_crit"] = True
    st.session_state["cil_ultimo_clic_fig"] = None
    st.session_state["cil_analisis_activo"] = True
    st.session_state["modulo_activo"] = MODULO_CILINDROS
    st.session_state["extraccion_confirmada_msg"] = (
        "Parámetros confirmados y cargados en el módulo de Cilindros a Presión."
    )


def _aplicar_preset_cilindro(clave_preset: str) -> None:
    """Callback para cargar un caso clásico de libro de cilindros."""
    datos = PRESETS_CILINDROS[clave_preset]
    for clave, valor in datos.items():
        if clave != "nombre":
            st.session_state[clave] = valor
    _resetear_diseno_estatico("cil_", float(datos["cil_sy"]), str(datos["cil_unidades"]))
    _sincronizar_unidades_modulo("cil_", str(datos["cil_unidades"]))
    st.session_state["cil_r_eval_auto_crit"] = True
    st.session_state["cil_ultimo_clic_fig"] = None
    st.session_state["cil_analisis_activo"] = True


def _asegurar_geometria_seccion_viga() -> None:
    """Garantiza dimensiones geométricas válidas para la sección activa de vigas."""
    unidades = st.session_state.get("vig_unidades", "MPa")
    defaults = (
        {"b": 100.0, "h": 200.0, "d": 50.0, "do": 60.0, "di": 40.0, "bf": 120.0, "tf": 15.0, "tw": 6.0}
        if unidades == "MPa"
        else {"b": 4.0, "h": 8.0, "d": 2.4, "do": 4.0, "di": 2.5, "bf": 5.0, "tf": 0.5, "tw": 0.3}
    )
    mapeo = {
        "vig_b": defaults["b"],
        "vig_h": defaults["h"],
        "vig_d": defaults["d"],
        "vig_do": defaults["do"],
        "vig_di": defaults["di"],
        "vig_bf": defaults["bf"],
        "vig_tf": defaults["tf"],
        "vig_tw": defaults["tw"],
    }
    for clave, val_def in mapeo.items():
        actual = st.session_state.get(clave)
        if actual is None or float(actual) <= 0.0:
            st.session_state[clave] = val_def

    h_val = float(st.session_state["vig_h"])
    if h_val <= 0.0:
        h_val = defaults["h"]
        st.session_state["vig_h"] = h_val
    tf_val = float(st.session_state["vig_tf"])
    if h_val <= 2.0 * tf_val:
        st.session_state["vig_tf"] = max(0.001, round(0.1 * h_val, 4))

    bf_val = float(st.session_state["vig_bf"])
    if bf_val <= 0.0:
        bf_val = defaults["bf"]
        st.session_state["vig_bf"] = bf_val
    tw_val = float(st.session_state["vig_tw"])
    if bf_val <= tw_val:
        st.session_state["vig_tw"] = max(0.001, round(0.1 * bf_val, 4))

    do_val = float(st.session_state["vig_do"])
    di_val = float(st.session_state["vig_di"])
    if di_val >= do_val:
        st.session_state["vig_di"] = max(0.001, round(0.6 * do_val, 4))


def _aplicar_preset_viga(clave_preset: str) -> None:
    """Callback para cargar un caso clásico de libro en Vigas y Ejes."""
    datos = PRESETS_VIGAS[clave_preset]
    for clave, valor in datos.items():
        if clave != "nombre":
            st.session_state[clave] = copy.deepcopy(valor) if isinstance(valor, list) else valor
    st.session_state["vig_poleas"] = copy.deepcopy(datos.get("vig_poleas", []))
    st.session_state["vig_apoyo_a_tipo"] = str(datos.get("vig_apoyo_a_tipo", "pasador"))
    st.session_state["vig_apoyo_b_tipo"] = str(datos.get("vig_apoyo_b_tipo", "rodillo"))
    _sincronizar_unidades_modulo("vig_", str(datos["vig_unidades"]))
    _asegurar_geometria_seccion_viga()
    _resetear_diseno_estatico("vig_", float(datos["vig_sy"]), str(datos["vig_unidades"]))
    st.session_state.pop("vig_cargas_borrador", None)
    st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1
    st.session_state["vig_analisis_activo"] = True


def _aplicar_revision_a_viga() -> None:
    """Callback que confirma los datos verificados de viga/eje y los envía al módulo de Vigas."""
    unidades = st.session_state.get("rev_unidades", "MPa")
    longitud = max(0.1, float(st.session_state.get("rev_vig_longitud", 4.0)))
    st.session_state["vig_unidades"] = unidades if unidades in ("MPa", "ksi") else "MPa"
    _sincronizar_unidades_modulo("vig_", str(st.session_state["vig_unidades"]))
    st.session_state["vig_longitud"] = longitud
    st.session_state["vig_apoyo_modo"] = st.session_state.get("rev_vig_apoyo_modo", "simplemente_apoyada")
    st.session_state["vig_apoyo_a_tipo"] = "pasador"
    st.session_state["vig_apoyo_b_tipo"] = "rodillo"
    st.session_state["vig_xa"] = min(max(float(st.session_state.get("rev_vig_xa", 0.0)), 0.0), longitud)
    xb = min(max(float(st.session_state.get("rev_vig_xb", longitud)), 0.0), longitud)
    if abs(xb - st.session_state["vig_xa"]) < 1e-6:
        xb = longitud if st.session_state["vig_xa"] < 0.5 * longitud else 0.0
    st.session_state["vig_xb"] = xb
    st.session_state["vig_sec_tipo"] = st.session_state.get("rev_vig_sec_tipo", "rectangular")
    st.session_state["vig_b"] = max(0.1, float(st.session_state.get("rev_vig_b", 100.0)))
    st.session_state["vig_h"] = max(0.1, float(st.session_state.get("rev_vig_h", 200.0)))
    st.session_state["vig_d"] = max(0.1, float(st.session_state.get("rev_vig_d", 50.0)))
    _asegurar_geometria_seccion_viga()
    st.session_state["vig_usar_sy"] = bool(st.session_state.get("rev_usar_sy", False))
    st.session_state["vig_sy"] = max(1.0, float(st.session_state.get("rev_sy", 250.0)))
    cargas_rev = st.session_state.get("rev_vig_cargas") or []
    if cargas_rev:
        st.session_state["vig_cargas_tabla"] = [dict(c) for c in cargas_rev]
    st.session_state["vig_poleas"] = []
    st.session_state.pop("vig_cargas_borrador", None)
    st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1

    st.session_state["extraccion_pendiente"] = None
    _limpiar_claves_revision()
    st.session_state["vig_tutor_explicacion"] = None
    st.session_state["vig_tutor_explicacion_firma"] = None
    st.session_state["vig_analisis_activo"] = True
    st.session_state["modulo_activo"] = MODULO_VIGAS
    st.session_state["extraccion_confirmada_msg"] = (
        "Parámetros confirmados y cargados en el módulo de Vigas y Ejes."
    )


def _asegurar_geometria_seccion_3d() -> None:
    """Garantiza dimensiones geométricas válidas para la sección activa en Combinados 3D."""
    unidades = st.session_state.get("c3d_unidades", "ksi")
    defaults = (
        {"d": 60.0, "do": 80.0, "di": 50.0, "b1": 50.0, "b2": 100.0, "h": 180.0, "bf": 140.0, "tf": 20.0, "tw": 16.0}
        if unidades == "MPa"
        else {"d": 2.4, "do": 3.0, "di": 1.8, "b1": 2.0, "b2": 4.0, "h": 8.0, "bf": 5.0, "tf": 0.5, "tw": 0.3}
    )
    for sufijo, val_def in defaults.items():
        clave = f"c3d_{sufijo}"
        actual = st.session_state.get(clave)
        if actual is None or float(actual) <= 0.0:
            st.session_state[clave] = val_def

    do_val = float(st.session_state["c3d_do"])
    di_val = float(st.session_state["c3d_di"])
    if di_val >= do_val:
        st.session_state["c3d_di"] = max(0.001, round(0.6 * do_val, 4))

    h_val = float(st.session_state["c3d_h"])
    if h_val <= 0.0:
        h_val = defaults["h"]
        st.session_state["c3d_h"] = h_val
    tf_val = float(st.session_state["c3d_tf"])
    if h_val <= 2.0 * tf_val:
        st.session_state["c3d_tf"] = max(0.001, round(0.1 * h_val, 4))

    bf_val = float(st.session_state["c3d_bf"])
    if bf_val <= 0.0:
        bf_val = defaults["bf"]
        st.session_state["c3d_bf"] = bf_val
    tw_val = float(st.session_state["c3d_tw"])
    if bf_val <= tw_val:
        st.session_state["c3d_tw"] = max(0.001, round(0.1 * bf_val, 4))

    if "c3d_tramos" not in st.session_state or not isinstance(st.session_state["c3d_tramos"], list):
        st.session_state["c3d_tramos"] = copy.deepcopy(PRESETS_3D["beer_p873_h"]["c3d_tramos"])

    sec_tipo = st.session_state.get("c3d_sec_tipo", "circular_maciza")
    pos = st.session_state.get("c3d_h_posicion", "borde_e1_pos")
    if sec_tipo in ("circular_maciza", "circular_hueca") and pos not in (
        "borde_e1_pos",
        "borde_e1_neg",
        "borde_e2_pos",
        "borde_e2_neg",
        "centroide",
    ):
        st.session_state["c3d_h_posicion"] = "borde_e1_pos"
    elif sec_tipo == "rectangular" and pos not in (
        "centro_borde_e1_pos",
        "centro_borde_e1_neg",
        "centro_borde_e2_pos",
        "centro_borde_e2_neg",
        "esquina_pos_pos",
        "esquina_neg_pos",
        "esquina_neg_neg",
        "esquina_pos_neg",
        "centroide",
    ):
        st.session_state["c3d_h_posicion"] = "centro_borde_e1_pos"
    elif sec_tipo == "perfil_i" and pos not in (
        "fibra_sup_centro",
        "fibra_inf_centro",
        "borde_patin_sup_pos",
        "borde_patin_sup_neg",
        "borde_patin_inf_pos",
        "borde_patin_inf_neg",
        "union_alma_patin_sup",
        "union_alma_patin_inf",
        "eje_neutro",
        "centroide",
    ):
        st.session_state["c3d_h_posicion"] = "union_alma_patin_sup"
    elif sec_tipo == "perfil_t" and pos not in (
        "fibra_sup_centro",
        "borde_patin_sup_pos",
        "borde_patin_sup_neg",
        "union_alma_patin",
        "eje_neutro",
        "centroide",
        "fibra_inf_centro",
    ):
        st.session_state["c3d_h_posicion"] = "union_alma_patin"


def _aplicar_preset_3d(clave_preset: str) -> None:
    """Callback para cargar un caso clásico de libro en Esfuerzos Combinados 3D."""
    datos = PRESETS_3D[clave_preset]
    for clave, valor in datos.items():
        if clave != "nombre":
            st.session_state[clave] = copy.deepcopy(valor) if isinstance(valor, list) else valor
    _asegurar_geometria_seccion_3d()
    _sincronizar_unidades_modulo("c3d_", str(datos["c3d_unidades"]))
    _resetear_diseno_estatico("c3d_", float(datos["c3d_sy"]), str(datos["c3d_unidades"]))
    st.session_state.pop("c3d_cargas_borrador", None)
    st.session_state.pop("c3d_tramos_borrador", None)
    st.session_state["c3d_ultimo_clic_sec"] = None
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1
    st.session_state["c3d_analisis_activo"] = True


def _aplicar_revision_a_3d() -> None:
    """Callback que confirma los datos verificados de Combinados 3D y los envía al módulo 3D."""
    unidades = st.session_state.get("rev_unidades", "ksi")
    st.session_state["c3d_unidades"] = unidades if unidades in ("MPa", "ksi") else "ksi"
    _sincronizar_unidades_modulo("c3d_", str(st.session_state["c3d_unidades"]))
    st.session_state["c3d_eje_corte"] = st.session_state.get("rev_c3d_eje_corte", "+y")
    st.session_state["c3d_ox"] = float(st.session_state.get("rev_c3d_ox", 0.0))
    st.session_state["c3d_oy"] = float(st.session_state.get("rev_c3d_oy", 0.0))
    st.session_state["c3d_oz"] = float(st.session_state.get("rev_c3d_oz", 0.0))

    sec_tipo = st.session_state.get("rev_c3d_sec_tipo", "circular_maciza")
    st.session_state["c3d_sec_tipo"] = sec_tipo
    st.session_state["c3d_d"] = max(0.05, float(st.session_state.get("rev_c3d_d", 2.4)))
    st.session_state["c3d_do"] = max(0.05, float(st.session_state.get("rev_c3d_do", 3.0)))
    st.session_state["c3d_di"] = max(0.02, float(st.session_state.get("rev_c3d_di", 1.8)))
    st.session_state["c3d_b1"] = max(0.05, float(st.session_state.get("rev_c3d_b1", 2.0)))
    st.session_state["c3d_b2"] = max(0.05, float(st.session_state.get("rev_c3d_b2", 4.0)))
    st.session_state["c3d_h"] = max(0.5, float(st.session_state.get("rev_c3d_h", 8.0)))
    st.session_state["c3d_bf"] = max(0.5, float(st.session_state.get("rev_c3d_bf", 5.0)))
    st.session_state["c3d_tf"] = max(0.05, float(st.session_state.get("rev_c3d_tf", 0.5)))
    st.session_state["c3d_tw"] = max(0.05, float(st.session_state.get("rev_c3d_tw", 0.3)))

    st.session_state["c3d_h_etiqueta"] = st.session_state.get("rev_c3d_h_etq", "H")
    st.session_state["c3d_h_modo"] = st.session_state.get("rev_c3d_h_modo", "preset")
    st.session_state["c3d_h_posicion"] = st.session_state.get("rev_c3d_h_pos", "borde_e1_pos")
    st.session_state["c3d_h_angulo"] = float(st.session_state.get("rev_c3d_h_ang", 0.0))
    st.session_state["c3d_h_c1"] = float(st.session_state.get("rev_c3d_h_c1", 0.0))
    st.session_state["c3d_h_c2"] = float(st.session_state.get("rev_c3d_h_c2", 0.0))
    _asegurar_geometria_seccion_3d()

    st.session_state["c3d_usar_sy"] = bool(st.session_state.get("rev_usar_sy", False))
    st.session_state["c3d_sy"] = max(1.0, float(st.session_state.get("rev_sy", 36.0)))

    cargas_rev = st.session_state.get("rev_c3d_cargas") or []
    txt_json = st.session_state.get("rev_c3d_cargas_json")
    if isinstance(txt_json, str) and txt_json.strip():
        try:
            parsed = json.loads(txt_json)
            if isinstance(parsed, list) and parsed:
                cargas_rev = parsed
        except json.JSONDecodeError:
            pass
    if cargas_rev:
        st.session_state["c3d_cargas"] = copy.deepcopy(cargas_rev)
    st.session_state["c3d_nodos_tramos"] = None
    st.session_state.pop("c3d_cargas_borrador", None)
    st.session_state.pop("c3d_tramos_borrador", None)
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1

    st.session_state["extraccion_pendiente"] = None
    _limpiar_claves_revision()
    st.session_state["c3d_tutor_explicacion"] = None
    st.session_state["c3d_tutor_explicacion_firma"] = None
    st.session_state["c3d_plantilla"] = "libre"
    st.session_state["c3d_insp_auto_crit"] = True
    st.session_state["c3d_ultimo_clic_sec"] = None
    st.session_state["c3d_analisis_activo"] = True
    st.session_state["modulo_activo"] = MODULO_3D
    st.session_state["extraccion_confirmada_msg"] = (
        "Parámetros confirmados y cargados en el módulo de Esfuerzos Combinados 3D."
    )


def _enviar_punto_a_mohr(res_mohr: dict[str, Any], origen_texto: str) -> None:
    """Callback genérico que envía un estado crítico hacia el módulo Mohr 2D."""
    ent_mohr = res_mohr["entradas"]
    falla_mohr = res_mohr.get("falla") or {}
    st.session_state["unidades"] = ent_mohr["unidades"]
    _sincronizar_unidades_modulo("", str(ent_mohr["unidades"]))
    st.session_state["sigma_x"] = float(ent_mohr.get("sigma_x_nominal", ent_mohr["sigma_x"]))
    st.session_state["sigma_y"] = float(ent_mohr.get("sigma_y_nominal", ent_mohr["sigma_y"]))
    st.session_state["tau_xy"] = float(ent_mohr.get("tau_xy_nominal", ent_mohr["tau_xy"]))
    st.session_state["theta_deg"] = 0.0

    st.session_state["kt"] = float(ent_mohr.get("kt", 1.0))
    st.session_state["kts"] = float(ent_mohr.get("kts", 1.0))
    st.session_state["usar_kt"] = bool(ent_mohr.get("concentrador_activo", False))
    st.session_state["kt_preset"] = (
        "Personalizado"
        if st.session_state["usar_kt"]
        else "Sin concentrador (Kt = 1.00, Kts = 1.00)"
    )

    st.session_state["material_sel"] = "Personalizado"
    if ent_mohr["sy"] is not None:
        st.session_state["usar_sy"] = True
        st.session_state["sy"] = float(ent_mohr["sy"])
        st.session_state["syc"] = float(falla_mohr.get("syc") or ent_mohr["sy"])
    else:
        st.session_state["usar_sy"] = False

    if falla_mohr.get("sut") is not None and falla_mohr.get("suc") is not None:
        st.session_state["usar_fragiles"] = True
        st.session_state["sut"] = float(falla_mohr["sut"])
        st.session_state["suc"] = float(falla_mohr["suc"])
    else:
        st.session_state["usar_fragiles"] = False
    st.session_state["tipo_material"] = falla_mohr.get("tipo_material", "ductil")

    st.session_state["tutor_explicacion"] = None
    st.session_state["tutor_explicacion_firma"] = None
    st.session_state["mohr_analisis_activo"] = True
    st.session_state["modulo_activo"] = MODULO_MOHR
    st.session_state["extraccion_confirmada_msg"] = f"Punto crítico ({origen_texto}) cargado en Mohr 2D."


def _enviar_cilindro_a_mohr(res_cilindro: dict[str, Any]) -> None:
    """Callback que envía el punto crítico del cilindro al módulo de Mohr 2D."""
    _enviar_punto_a_mohr(
        res_cilindro["mohr_2d"],
        res_cilindro["punto_critico"]["etiqueta_plano_mohr"],
    )


def _descartar_extraccion() -> None:
    """Callback para descartar la lectura pendiente de imagen."""
    st.session_state["extraccion_pendiente"] = None
    _limpiar_claves_revision()


def _firma_estado(resultado: dict[str, Any]) -> tuple[Any, ...]:
    """Genera una firma hashable de las entradas actuales del ejercicio."""
    ent = resultado["entradas"]
    return (
        ent["unidades"],
        round(float(ent["sigma_x"]), 6),
        round(float(ent["sigma_y"]), 6),
        round(float(ent["tau_xy"]), 6),
        round(float(ent["theta_deg"]), 6),
        None if ent["sy"] is None else round(float(ent["sy"]), 6),
    )


def _aplicar_preset(clave_preset: str) -> None:
    """Callback para cargar un caso clásico de libro de texto en session_state."""
    datos = PRESETS[clave_preset]
    for clave in ("unidades", "sigma_x", "sigma_y", "tau_xy", "theta_deg", "usar_sy", "sy"):
        st.session_state[clave] = datos[clave]
    _resetear_diseno_estatico("", float(datos["sy"]), str(datos["unidades"]))
    _sincronizar_unidades_modulo("", str(datos["unidades"]))
    st.session_state["mohr_analisis_activo"] = True


def _activar_analisis(clave_flag: str) -> None:
    """Activa el estado de cálculo determinista del módulo correspondiente."""
    if clave_flag == "vig_analisis_activo" and st.session_state.get("vig_cargas_borrador"):
        st.session_state["vig_cargas_tabla"] = copy.deepcopy(st.session_state["vig_cargas_borrador"])
        st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1
    elif clave_flag == "c3d_analisis_activo":
        if st.session_state.get("c3d_cargas_borrador"):
            st.session_state["c3d_cargas"] = copy.deepcopy(st.session_state["c3d_cargas_borrador"])
        if st.session_state.get("c3d_tramos_borrador"):
            st.session_state["c3d_tramos"] = copy.deepcopy(st.session_state["c3d_tramos_borrador"])
        st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1
    st.session_state[clave_flag] = True


def _desactivar_analisis(clave_flag: str) -> None:
    """Regresa el módulo a su pantalla introductoria sin resultados precargados."""
    if clave_flag == "vig_analisis_activo" and st.session_state.get("vig_cargas_borrador"):
        st.session_state["vig_cargas_tabla"] = copy.deepcopy(st.session_state["vig_cargas_borrador"])
        st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1
    elif clave_flag == "c3d_analisis_activo":
        if st.session_state.get("c3d_cargas_borrador"):
            st.session_state["c3d_cargas"] = copy.deepcopy(st.session_state["c3d_cargas_borrador"])
        if st.session_state.get("c3d_tramos_borrador"):
            st.session_state["c3d_tramos"] = copy.deepcopy(st.session_state["c3d_tramos_borrador"])
        st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1
    st.session_state[clave_flag] = False


def _resetear_diseno_estatico(prefijo: str, sy_default: float, unidades: str) -> None:
    """Restablece material Shigley y concentradores cuando se aplica un preset clásico."""
    sut_def = 400.0 if unidades == "MPa" else 58.0
    st.session_state[f"{prefijo}material_sel"] = "Personalizado"
    st.session_state[f"{prefijo}tipo_material"] = "ductil"
    st.session_state[f"{prefijo}syc"] = float(sy_default)
    st.session_state[f"{prefijo}usar_fragiles"] = False
    st.session_state[f"{prefijo}sut"] = sut_def
    st.session_state[f"{prefijo}suc"] = sut_def
    st.session_state[f"{prefijo}usar_kt"] = False
    st.session_state[f"{prefijo}kt_preset"] = "Sin concentrador (Kt = 1.00, Kts = 1.00)"
    st.session_state[f"{prefijo}kt"] = 1.0
    st.session_state[f"{prefijo}kts"] = 1.0
    st.session_state[f"{prefijo}u_mat"] = str(unidades)


def _fijar_theta(valor_deg: float) -> None:
    """Callback para orientar el elemento diferencial hacia un ángulo específico."""
    st.session_state["theta_deg"] = float(valor_deg)


def _fijar_signo_mohr(clave: str, signo: int) -> None:
    """Cambia el sentido (tracción/compresión o sentido del cortante) del esfuerzo en el elemento."""
    actual = float(st.session_state.get(clave, 0.0))
    mag = abs(actual) if abs(actual) > 1e-6 else 10.0
    st.session_state[clave] = float(mag * (1 if signo >= 0 else -1))


def _aplicar_plantilla_elemento_mohr(tipo: str) -> None:
    """Inicializa rápidamente el cuadrito diferencial con una configuración típica de esfuerzo plano."""
    u_in = str(st.session_state.get("mohr_u_esf", st.session_state.get("unidades", "MPa")))
    ref = 50.0 if u_in == "MPa" else (10.0 if u_in == "ksi" else 20.0)
    if tipo == "uniaxial":
        st.session_state["sigma_x"] = ref
        st.session_state["sigma_y"] = 0.0
        st.session_state["tau_xy"] = 0.0
    elif tipo == "biaxial":
        st.session_state["sigma_x"] = ref
        st.session_state["sigma_y"] = -0.5 * ref
        st.session_state["tau_xy"] = 0.0
    elif tipo == "cortante_puro":
        st.session_state["sigma_x"] = 0.0
        st.session_state["sigma_y"] = 0.0
        st.session_state["tau_xy"] = 0.8 * ref
    else:
        st.session_state["sigma_x"] = 0.0
        st.session_state["sigma_y"] = 0.0
        st.session_state["tau_xy"] = 0.0
    st.session_state["theta_deg"] = 0.0


_EJES_UNITARIOS_3D: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


def _seleccionar_geometria_cilindro(geom: str) -> None:
    """Callback para tarjeta SVG de Recipientes (Cilindro vs Esfera)."""
    st.session_state["cil_geometria"] = geom
    st.session_state["cil_r_eval_auto_crit"] = True
    st.session_state["cil_ultimo_clic_fig"] = None


def _fijar_radio_cilindro(r_val: float, auto_crit: bool = False) -> None:
    """Callback para mover el inspector libre de radio en Recipientes."""
    st.session_state["cil_r_eval"] = float(r_val)
    st.session_state["cil_r_eval_auto_crit"] = bool(auto_crit)


def _seleccionar_seccion_viga(sec_tipo: str) -> None:
    """Callback para tarjeta SVG de sección transversal en Vigas."""
    st.session_state["vig_sec_tipo"] = sec_tipo
    _asegurar_geometria_seccion_viga()


def _agregar_carga_rapida_viga(longitud_canon: float) -> None:
    """Callback del constructor rápido para añadir una carga en Vigas convirtiendo a unidades canónicas."""
    base = st.session_state.get("vig_cargas_borrador") or st.session_state.get("vig_cargas_tabla") or []
    lista = copy.deepcopy(list(base))
    can = unidades_canonicas_modulo("viga_eje", str(st.session_state.get("vig_unidades", "MPa")))
    tipo = str(st.session_state.get("vig_q_tipo", "puntual"))
    val_raw = float(st.session_state.get("vig_q_valor", -10.0))
    u_x = str(st.session_state.get("vig_q_u_x", can["longitud_viga"]))
    x_ini_raw = convertir_longitud(float(st.session_state.get("vig_q_x", 0.0)), u_x, can["longitud_viga"])
    x_ini = float(min(max(x_ini_raw, 0.0), longitud_canon))
    if tipo == "distribuida":
        u_dist_in = str(st.session_state.get("vig_q_u_dist", can["distribuida"]))
        val = convertir_carga_distribuida(val_raw, u_dist_in, can["distribuida"])
        val_fin = convertir_carga_distribuida(float(st.session_state.get("vig_q_valor_fin", val_raw)), u_dist_in, can["distribuida"])
        x_fin_raw = convertir_longitud(float(st.session_state.get("vig_q_x_fin", longitud_canon)), u_x, can["longitud_viga"])
        x_fin = float(min(max(x_fin_raw, x_ini + 0.05), longitud_canon))
        if x_fin <= x_ini:
            x_ini = max(0.0, longitud_canon - 0.5)
            x_fin = longitud_canon
        lista.append(
            {
                "tipo": "distribuida",
                "valor": val,
                "valor_fin": val_fin,
                "x_inicio": x_ini,
                "x_fin": x_fin,
            }
        )
    else:
        if tipo in ("momento", "torque"):
            u_mom_in = str(st.session_state.get("vig_q_u_mom", can["momento"]))
            val = convertir_momento(val_raw, u_mom_in, can["momento"])
        else:
            u_f_in = str(st.session_state.get("vig_q_u_val", can["fuerza"]))
            val = convertir_fuerza(val_raw, u_f_in, can["fuerza"])
        lista.append(
            {
                "tipo": tipo,
                "valor": val,
                "valor_fin": None,
                "x_inicio": x_ini,
                "x_fin": x_ini,
            }
        )
    st.session_state["vig_cargas_tabla"] = lista
    st.session_state.pop("vig_cargas_borrador", None)
    st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1


def _agregar_polea_viga(longitud_canon: float) -> None:
    """Agrega una polea o engrane sobre el eje convirtiendo sus magnitudes a unidades canónicas."""
    lista = copy.deepcopy(list(st.session_state.get("vig_poleas") or []))
    can = unidades_canonicas_modulo("viga_eje", str(st.session_state.get("vig_unidades", "MPa")))
    modo = str(st.session_state.get("vig_pol_modo", "correa"))
    etq = str(st.session_state.get("vig_pol_etq") or "").strip() or (
        f"Engrane {len(lista) + 1}" if modo == "engrane" else f"Polea {len(lista) + 1}"
    )
    u_x = str(st.session_state.get("vig_pol_u_x", can["longitud_viga"]))
    u_d = str(st.session_state.get("vig_pol_u_d", can["longitud_sec"]))
    u_f = str(st.session_state.get("vig_pol_u_f", can["fuerza"]))
    x_pos = min(max(convertir_longitud(float(st.session_state.get("vig_pol_x", 0.5)), u_x, can["longitud_viga"]), 0.0), longitud_canon)
    diam = max(1e-3, convertir_longitud(float(st.session_state.get("vig_pol_diam", 200.0)), u_d, can["longitud_sec"]))
    item: dict[str, Any] = {
        "etiqueta": etq,
        "modo": modo,
        "x": float(x_pos),
        "diametro": float(diam),
        "direccion_fuerza": str(st.session_state.get("vig_pol_dir", "-y")),
        "sentido_torque": int(st.session_state.get("vig_pol_sent", 1)),
    }
    if modo == "correa":
        item["t1"] = max(0.0, convertir_fuerza(float(st.session_state.get("vig_pol_t1", 5.0)), u_f, can["fuerza"]))
        item["t2"] = max(0.0, convertir_fuerza(float(st.session_state.get("vig_pol_t2", 1.5)), u_f, can["fuerza"]))
    else:
        item["fuerza_tangencial"] = max(0.0, convertir_fuerza(float(st.session_state.get("vig_pol_ft", 4.0)), u_f, can["fuerza"]))
        item["angulo_presion_deg"] = float(min(max(float(st.session_state.get("vig_pol_phi", 20.0)), 0.0), 45.0))
    lista.append(item)
    st.session_state["vig_poleas"] = lista


def _eliminar_polea_viga(idx: int) -> None:
    """Elimina una polea o engrane montado sobre el eje."""
    lista = copy.deepcopy(list(st.session_state.get("vig_poleas") or []))
    if 0 <= idx < len(lista):
        lista.pop(idx)
    st.session_state["vig_poleas"] = lista


def _eliminar_carga_viga(idx: int) -> None:
    """Elimina una carga de Vigas desde el resumen visual."""
    base = st.session_state.get("vig_cargas_borrador") or st.session_state.get("vig_cargas_tabla") or []
    lista = copy.deepcopy(list(base))
    if 0 <= idx < len(lista):
        lista.pop(idx)
    st.session_state["vig_cargas_tabla"] = lista
    st.session_state.pop("vig_cargas_borrador", None)
    st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1


def _construir_tramos_desde_plantilla_3d(plantilla: str) -> list[dict[str, Any]]:
    """Genera los tramos 3D conectados convirtiendo longitudes desde la unidad seleccionada."""
    can = unidades_canonicas_modulo("combinado_3d", str(st.session_state.get("c3d_unidades", "ksi")))
    u_tramo = str(st.session_state.get("c3d_u_tramo", can["longitud_tramo"]))

    def _seg(etq: str, eje: str, largo: float) -> dict[str, Any]:
        ux, uy, uz = _EJES_UNITARIOS_3D.get(eje, (1.0, 0.0, 0.0))
        l_conv = convertir_longitud(max(0.001, float(largo)), u_tramo, can["longitud_tramo"])
        l_pos = max(0.01, float(l_conv))
        return {"etiqueta": etq, "dx": ux * l_pos, "dy": uy * l_pos, "dz": uz * l_pos}

    l1 = float(st.session_state.get("c3d_tpl_l1", 1.0))
    e1 = str(st.session_state.get("c3d_tpl_eje1", "+y"))
    l2 = float(st.session_state.get("c3d_tpl_l2", 0.5))
    e2 = str(st.session_state.get("c3d_tpl_eje2", "+x"))
    l3 = float(st.session_state.get("c3d_tpl_l3", 0.5))
    e3 = str(st.session_state.get("c3d_tpl_eje3", "+z"))

    if plantilla == "barra_recta":
        return [_seg("Tramo 1", e1, l1)]
    if plantilla == "poste_l":
        return [_seg("Tramo 1", e1, l1), _seg("Brazo 2", e2, l2)]
    return [_seg("Tramo 1", e1, l1), _seg("Tramo 2", e2, l2), _seg("Brazo 3", e3, l3)]


def _seleccionar_plantilla_3d(plantilla_id: str) -> None:
    """Callback para tarjeta SVG de plantilla 3D."""
    st.session_state["c3d_plantilla"] = plantilla_id
    if plantilla_id != "libre":
        st.session_state["c3d_tramos"] = _construir_tramos_desde_plantilla_3d(plantilla_id)
        st.session_state.pop("c3d_tramos_borrador", None)
        st.session_state["c3d_insp_tramo_idx"] = 0
        st.session_state["c3d_insp_frac"] = 0.0
        st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1


def _aplicar_plantilla_tramos_3d() -> None:
    """Sincroniza c3d_tramos al editar longitudes/ejes de la plantilla."""
    plantilla = str(st.session_state.get("c3d_plantilla", "poste_l"))
    if plantilla == "libre":
        return
    st.session_state["c3d_tramos"] = _construir_tramos_desde_plantilla_3d(plantilla)
    st.session_state.pop("c3d_tramos_borrador", None)
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1


def _seleccionar_seccion_3d(sec_tipo: str) -> None:
    """Callback para tarjeta SVG de sección transversal en 3D."""
    st.session_state["c3d_sec_tipo"] = sec_tipo
    st.session_state["c3d_h_modo"] = "preset"
    _asegurar_geometria_seccion_3d()
    st.session_state["c3d_ultimo_clic_sec"] = None


def _agregar_tramo_libre_3d() -> None:
    """Agrega un tramo conectado en modo Libre por Tramos convirtiendo a la unidad canónica."""
    base = st.session_state.get("c3d_tramos_borrador") or st.session_state.get("c3d_tramos") or []
    lista = copy.deepcopy(list(base))
    can = unidades_canonicas_modulo("combinado_3d", str(st.session_state.get("c3d_unidades", "ksi")))
    u_tramo = str(st.session_state.get("c3d_u_tramo", can["longitud_tramo"]))
    eje = str(st.session_state.get("c3d_libre_eje", "+x"))
    largo_raw = max(0.001, float(st.session_state.get("c3d_libre_len", 1.0)))
    largo = max(0.01, convertir_longitud(largo_raw, u_tramo, can["longitud_tramo"]))
    etq = str(st.session_state.get("c3d_libre_etq") or "").strip() or f"Tramo {len(lista) + 1}"
    ux, uy, uz = _EJES_UNITARIOS_3D.get(eje, (1.0, 0.0, 0.0))
    lista.append({"etiqueta": etq, "dx": ux * largo, "dy": uy * largo, "dz": uz * largo})
    st.session_state["c3d_tramos"] = lista
    st.session_state.pop("c3d_tramos_borrador", None)
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1


def _eliminar_tramo_3d(idx: int) -> None:
    """Elimina un tramo en modo Libre por Tramos conservando al menos uno."""
    base = st.session_state.get("c3d_tramos_borrador") or st.session_state.get("c3d_tramos") or []
    lista = copy.deepcopy(list(base))
    if len(lista) > 1 and 0 <= idx < len(lista):
        lista.pop(idx)
    st.session_state["c3d_tramos"] = lista
    st.session_state.pop("c3d_tramos_borrador", None)
    st.session_state["c3d_insp_tramo_idx"] = min(int(st.session_state.get("c3d_insp_tramo_idx", 0)), len(lista) - 1)
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1


def _agregar_carga_guiada_3d(nodos_geo: list[list[float]]) -> None:
    """Agrega una carga 3D desde el constructor guiado convirtiendo unidades."""
    base = st.session_state.get("c3d_cargas_borrador") or st.session_state.get("c3d_cargas") or []
    lista = copy.deepcopy(list(base))
    can = unidades_canonicas_modulo("combinado_3d", str(st.session_state.get("c3d_unidades", "ksi")))
    u_coord_in = str(st.session_state.get("c3d_ql_u_coord", can["longitud_tramo"]))
    u_f_in = str(st.session_state.get("c3d_ql_u_f", can["fuerza"]))
    u_m_in = str(st.session_state.get("c3d_ql_u_m", can["momento"]))

    etq = str(st.session_state.get("c3d_ql_etq") or "").strip() or f"F{len(lista) + 1}"
    sel_nodo = st.session_state.get("c3d_ql_nodo", -1)
    if sel_nodo == "custom":
        pt_d = [
            convertir_longitud(float(st.session_state.get("c3d_ql_dx", 0.0)), u_coord_in, can["longitud_tramo"]),
            convertir_longitud(float(st.session_state.get("c3d_ql_dy", 0.0)), u_coord_in, can["longitud_tramo"]),
            convertir_longitud(float(st.session_state.get("c3d_ql_dz", 0.0)), u_coord_in, can["longitud_tramo"]),
        ]
        nodo_idx_val: int | None = None
    else:
        idx_n = int(sel_nodo)
        if idx_n < 0 or idx_n >= len(nodos_geo):
            idx_n = len(nodos_geo) - 1
        pt_d = [float(v) for v in nodos_geo[idx_n]]
        nodo_idx_val = idx_n

    modo_ql = str(st.session_state.get("c3d_ql_modo", "eje"))
    if modo_ql == "eje":
        eje = str(st.session_state.get("c3d_ql_eje", "-y"))
        mag = convertir_fuerza(float(st.session_state.get("c3d_ql_mag", 5.0)), u_f_in, can["fuerza"])
        ux, uy, uz = _EJES_UNITARIOS_3D.get(eje, (0.0, -1.0, 0.0))
        nueva: dict[str, Any] = {
            "etiqueta": etq,
            "modo": "componentes",
            "componentes": [ux * mag, uy * mag, uz * mag],
            "punto_aplicacion": pt_d,
        }
    elif modo_ql == "direccion":
        nueva = {
            "etiqueta": etq,
            "modo": "direccion",
            "magnitud": convertir_fuerza(float(st.session_state.get("c3d_ql_mag", 5.0)), u_f_in, can["fuerza"]),
            "punto_aplicacion": pt_d,
            "punto_destino": [
                convertir_longitud(float(st.session_state.get("c3d_ql_ex", 0.0)), u_coord_in, can["longitud_tramo"]),
                convertir_longitud(float(st.session_state.get("c3d_ql_ey", 0.0)), u_coord_in, can["longitud_tramo"]),
                convertir_longitud(float(st.session_state.get("c3d_ql_ez", -1.0)), u_coord_in, can["longitud_tramo"]),
            ],
        }
    elif modo_ql == "momento":
        nueva = {
            "etiqueta": etq,
            "modo": "momento",
            "componentes": [
                convertir_momento(float(st.session_state.get("c3d_ql_fx", 0.0)), u_m_in, can["momento"]),
                convertir_momento(float(st.session_state.get("c3d_ql_fy", 0.0)), u_m_in, can["momento"]),
                convertir_momento(float(st.session_state.get("c3d_ql_fz", 0.0)), u_m_in, can["momento"]),
            ],
            "punto_aplicacion": pt_d,
        }
    else:
        nueva = {
            "etiqueta": etq,
            "modo": "componentes",
            "componentes": [
                convertir_fuerza(float(st.session_state.get("c3d_ql_fx", 0.0)), u_f_in, can["fuerza"]),
                convertir_fuerza(float(st.session_state.get("c3d_ql_fy", 0.0)), u_f_in, can["fuerza"]),
                convertir_fuerza(float(st.session_state.get("c3d_ql_fz", 0.0)), u_f_in, can["fuerza"]),
            ],
            "punto_aplicacion": pt_d,
        }
    if nodo_idx_val is not None:
        nueva["nodo_idx"] = nodo_idx_val

    lista.append(nueva)
    st.session_state["c3d_cargas"] = lista
    st.session_state.pop("c3d_cargas_borrador", None)
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1


def _eliminar_carga_3d(idx: int) -> None:
    """Elimina una carga 3D desde la lista resumida conservando al menos una."""
    base = st.session_state.get("c3d_cargas_borrador") or st.session_state.get("c3d_cargas") or []
    lista = copy.deepcopy(list(base))
    if len(lista) > 1 and 0 <= idx < len(lista):
        lista.pop(idx)
    st.session_state["c3d_cargas"] = lista
    st.session_state.pop("c3d_cargas_borrador", None)
    st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1


def _inspeccionar_critico_3d(crit: dict[str, Any]) -> None:
    """Fija el inspector libre 3D exactamente en uno de los puntos críticos sugeridos."""
    st.session_state["c3d_insp_auto_crit"] = False
    st.session_state["c3d_insp_tramo_idx"] = int(crit["tramo_idx"])
    st.session_state["c3d_insp_frac"] = float(crit["fraccion"])
    st.session_state["c3d_h_etiqueta"] = str(crit.get("etiqueta") or "Crítico")
    st.session_state["c3d_h_modo"] = "coordenadas"
    st.session_state["c3d_h_c1"] = float(crit["c1"])
    st.session_state["c3d_h_c2"] = float(crit["c2"])
    st.session_state["c3d_ultimo_clic_sec"] = None


def _activar_inspector_auto_crit_3d() -> None:
    """Re-enfoca el inspector libre en el punto crítico #1 sugerido automáticamente."""
    st.session_state["c3d_insp_auto_crit"] = True
    st.session_state["c3d_ultimo_clic_sec"] = None


def _al_cambiar_tramo_inspector_3d() -> None:
    """Marca inspección manual al cambiar el tramo seleccionado en 3D."""
    st.session_state["c3d_insp_auto_crit"] = False
    st.session_state["c3d_insp_frac"] = 0.0


def _al_cambiar_estacion_inspector_3d() -> None:
    """Marca inspección manual al mover el slider o punto en la sección 3D."""
    st.session_state["c3d_insp_auto_crit"] = False


def _fmt_par(valor: float, decimales: int = 2) -> str:
    """Formatea números negativos entre paréntesis para sustituir limpio en LaTeX."""
    texto = f"{valor:.{decimales}f}"
    return f"({texto})" if valor < 0 else texto


def _fmt_fs(factor_seguridad: float | None) -> str:
    """Formatea el factor de seguridad manejando el caso sin carga."""
    if factor_seguridad is None:
        return "∞ (sin carga)"
    return f"{factor_seguridad:.2f}"


def _aplicar_material_catalogo(prefijo: str = "") -> None:
    """Sincroniza propiedades mecánicas desde el catálogo Shigley A-20/A-21/A-24."""
    nombre = st.session_state.get(f"{prefijo}material_sel", "Personalizado")
    if nombre == "Personalizado":
        return
    unidades = st.session_state.get(f"{prefijo}unidades", "MPa")
    st.session_state[f"{prefijo}u_mat"] = str(unidades)
    mat = obtener_material(nombre, unidades=unidades)
    tipo = mat["tipo_material"]
    st.session_state[f"{prefijo}tipo_material"] = tipo
    if tipo == "ductil":
        st.session_state[f"{prefijo}usar_sy"] = True
        st.session_state[f"{prefijo}sy"] = float(mat["syt"])
        st.session_state[f"{prefijo}syc"] = float(mat["syc"])
        st.session_state[f"{prefijo}usar_fragiles"] = False
        st.session_state[f"{prefijo}sut"] = float(mat["sut"])
        st.session_state[f"{prefijo}suc"] = float(mat["suc"])
    else:
        st.session_state[f"{prefijo}usar_sy"] = False
        st.session_state[f"{prefijo}usar_fragiles"] = True
        st.session_state[f"{prefijo}sut"] = float(mat["sut"])
        st.session_state[f"{prefijo}suc"] = float(mat["suc"])


def _aplicar_preset_kt(prefijo: str = "") -> None:
    """Sincroniza Kt y Kts cuando se elige un preset de concentrador de esfuerzos."""
    clave = st.session_state.get(f"{prefijo}kt_preset", "Personalizado")
    datos = PRESETS_CONCENTRADORES.get(clave)
    if datos and datos["kt"] is not None and datos["kts"] is not None:
        st.session_state[f"{prefijo}kt"] = float(datos["kt"])
        st.session_state[f"{prefijo}kts"] = float(datos["kts"])


def _al_cambiar_unidades_modulo(prefijo: str = "") -> None:
    """Sincroniza geometría, selectores de unidades y propiedades de catálogo al cambiar sistema."""
    sistema_nuevo = str(st.session_state.get(f"{prefijo}unidades", "MPa"))
    _sincronizar_unidades_modulo(prefijo, sistema_nuevo)
    if prefijo == "vig_":
        _asegurar_geometria_seccion_viga()
    elif prefijo == "c3d_":
        _asegurar_geometria_seccion_3d()
    if st.session_state.get(f"{prefijo}material_sel", "Personalizado") != "Personalizado":
        _aplicar_material_catalogo(prefijo)


def _renderizar_panel_diseno_estatico(prefijo: str, unidades: str) -> dict[str, Any]:
    """Renderiza el bloque unificado de material Shigley, falla dúctil/frágil y Kt/Kts en sidebar."""
    st.divider()
    st.subheader("🛡️ Análisis de diseño estático")
    opciones_mat = ["Personalizado"] + listar_nombres_materiales()
    st.selectbox(
        "Material (Shigley A-20 / A-21 / A-24)",
        options=opciones_mat,
        key=f"{prefijo}material_sel",
        on_change=_aplicar_material_catalogo,
        args=(prefijo,),
        help="Selecciona un acero dúctil o hierro fundido frágil de Shigley para rellenar sus resistencias.",
    )

    usar_sy = st.checkbox("Activar criterios dúctiles (Sy)", key=f"{prefijo}usar_sy")
    usar_fragiles = st.checkbox("Activar criterios frágiles (Sut, Suc)", key=f"{prefijo}usar_fragiles")
    u_mat = str(st.session_state.get(f"{prefijo}u_mat", unidades))
    if usar_sy or usar_fragiles:
        u_mat = st.selectbox(
            "Unidad de resistencia del material",
            options=UNIDADES_ESFUERZO,
            key=f"{prefijo}u_mat",
        )

    sy_valor: float | None = None
    syc_valor: float | None = None
    if usar_sy:
        sy_raw = st.number_input(
            f"Fluencia tracción Syt / Sy ({u_mat})",
            min_value=0.01,
            step=10.0 if u_mat in ("MPa", "kPa") else 2.0,
            format="%.2f",
            key=f"{prefijo}sy",
        )
        syc_raw = st.number_input(
            f"Fluencia compresión Syc ({u_mat})",
            min_value=0.01,
            step=10.0 if u_mat in ("MPa", "kPa") else 2.0,
            format="%.2f",
            key=f"{prefijo}syc",
            help="Para aceros iguales Syc = Sy; puedes variarlo para Mohr-Coulomb Dúctil.",
        )
        sy_valor = convertir_esfuerzo(float(sy_raw), u_mat, unidades)
        syc_valor = convertir_esfuerzo(float(syc_raw), u_mat, unidades)

    sut_valor: float | None = None
    suc_valor: float | None = None
    if usar_fragiles:
        sut_raw = st.number_input(
            f"Resistencia última tracción Sut ({u_mat})",
            min_value=0.01,
            step=10.0 if u_mat in ("MPa", "kPa") else 2.0,
            format="%.2f",
            key=f"{prefijo}sut",
        )
        suc_raw = st.number_input(
            f"Resistencia última compresión Suc ({u_mat})",
            min_value=0.01,
            step=10.0 if u_mat in ("MPa", "kPa") else 2.0,
            format="%.2f",
            key=f"{prefijo}suc",
        )
        sut_valor = convertir_esfuerzo(float(sut_raw), u_mat, unidades)
        suc_valor = convertir_esfuerzo(float(suc_raw), u_mat, unidades)

    st.divider()
    st.subheader("⚡ Concentradores de esfuerzo")
    usar_kt = st.checkbox("Incluir concentradores (Kt, Kts)", key=f"{prefijo}usar_kt")
    kt_val = 1.0
    kts_val = 1.0
    if usar_kt:
        st.selectbox(
            "Preset geométrico",
            options=list(PRESETS_CONCENTRADORES.keys()),
            key=f"{prefijo}kt_preset",
            on_change=_aplicar_preset_kt,
            args=(prefijo,),
        )
        c_kt1, c_kt2 = st.columns(2)
        kt_val = c_kt1.number_input("Kt (normal)", min_value=1.0, step=0.1, format="%.2f", key=f"{prefijo}kt")
        kts_val = c_kt2.number_input("Kts (cortante)", min_value=1.0, step=0.1, format="%.2f", key=f"{prefijo}kts")

    tipo_material = "fragil" if (usar_fragiles and not usar_sy) else "ductil"
    return {
        "usar_sy": bool(usar_sy),
        "sy": float(sy_valor) if sy_valor is not None else None,
        "syc": float(syc_valor) if syc_valor is not None else None,
        "usar_fragiles": bool(usar_fragiles),
        "sut": float(sut_valor) if sut_valor is not None else None,
        "suc": float(suc_valor) if suc_valor is not None else None,
        "tipo_material": tipo_material,
        "usar_kt": bool(usar_kt),
        "kt": float(kt_val),
        "kts": float(kts_val),
    }


def _renderizar_banner_concentradores(mohr_res: dict[str, Any]) -> None:
    """Muestra un aviso claro cuando hay concentradores Kt/Kts activos sobre el estado de esfuerzos."""
    ent_c = mohr_res["entradas"]
    if not ent_c.get("concentrador_activo"):
        return
    u = ent_c["unidades"]
    st.info(
        f"⚡ **Concentradores activos** ($K_t = {ent_c['kt']:.2f}$, $K_{{ts}} = {ent_c['kts']:.2f}$): "
        f"$\\sigma_{{x,\\text{{eff}}}} = {ent_c['sigma_x']:.2f}\\text{{ {u}}}$, "
        f"$\\sigma_{{y,\\text{{eff}}}} = {ent_c['sigma_y']:.2f}\\text{{ {u}}}$, "
        f"$\\tau_{{xy,\\text{{eff}}}} = {ent_c['tau_xy']:.2f}\\text{{ {u}}}$."
    )


def _renderizar_paso_a_paso_falla_mohr(
    falla: dict[str, Any],
    s1: float,
    s2: float,
    u: str,
    titulo: str = "**5. Criterios de falla estática**",
) -> None:
    """Renderiza en LaTeX los criterios dúctiles y frágiles evaluados por calcular_mohr_2d."""
    st.markdown(titulo)
    if falla.get("sy") is not None and falla.get("von_mises") is not None:
        sy_mat = float(falla["sy"])
        syc_mat = float(falla.get("syc") or sy_mat)
        vm = falla["von_mises"]
        tr = falla["tresca"]
        mcd = falla.get("mohr_coulomb_ductil")
        s_vm = float(vm["esfuerzo_equivalente"])
        s_tr = float(tr["esfuerzo_equivalente"])
        st.latex(
            rf"\sigma'_{{\text{{VM}}}} = \sqrt{{\sigma_1^2 - \sigma_1\sigma_2 + \sigma_2^2}} "
            rf"= \sqrt{{{_fmt_par(s1)}^2 - {_fmt_par(s1)}{_fmt_par(s2)} + {_fmt_par(s2)}^2}} = {s_vm:.2f}\text{{ {u}}}"
        )
        if vm["factor_seguridad"] is not None:
            st.latex(
                rf"n_{{\text{{VM}}}} = \frac{{S_y}}{{\sigma'_{{\text{{VM}}}}}} = \frac{{{sy_mat:.2f}}}{{{s_vm:.2f}}} = {vm['factor_seguridad']:.2f}"
            )
        p3d = falla["principales_3d"]
        st.latex(
            rf"\sigma_{{\text{{Tresca}}}} = \sigma_{{\max,3D}} - \sigma_{{\min,3D}} = {p3d[0]:.2f} - {_fmt_par(p3d[2])} = {s_tr:.2f}\text{{ {u}}}"
        )
        if tr["factor_seguridad"] is not None:
            st.latex(
                rf"n_{{\text{{Tresca}}}} = \frac{{S_y}}{{\sigma_{{\text{{Tresca}}}}}} = \frac{{{sy_mat:.2f}}}{{{s_tr:.2f}}} = {tr['factor_seguridad']:.2f}"
            )
        if mcd is not None and mcd["factor_seguridad"] is not None:
            st.latex(
                rf"\text{{Mohr-Coulomb Dúctil }} (S_{{yt}}={sy_mat:.2f},\,S_{{yc}}={syc_mat:.2f}\text{{ {u}}}):\quad "
                rf"n_{{\text{{MC-D}}}} = {mcd['factor_seguridad']:.2f}\text{{ ({mcd.get('zona', '')})}}"
            )

    if falla.get("sut") is not None and falla.get("suc") is not None:
        sut_mat = float(falla["sut"])
        suc_mat = float(falla["suc"])
        mcf = falla.get("mohr_coulomb_fragil")
        mm = falla.get("mohr_modificado")
        if mcf is not None and mcf["factor_seguridad"] is not None:
            st.latex(
                rf"\text{{Mohr-Coulomb Frágil }} (S_{{ut}}={sut_mat:.2f},\,S_{{uc}}={suc_mat:.2f}\text{{ {u}}}):\quad "
                rf"n_{{\text{{MC-F}}}} = {mcf['factor_seguridad']:.2f}\text{{ ({mcf.get('zona', '')})}}"
            )
        if mm is not None and mm["factor_seguridad"] is not None:
            st.latex(
                rf"\text{{Mohr Modificado}}:\quad "
                rf"n_{{\text{{MM}}}} = {mm['factor_seguridad']:.2f}\text{{ ({mm.get('zona', '')})}}"
            )


def _renderizar_indicador_seguridad(
    falla: dict[str, Any],
    u: str,
    etiqueta_sufijo: str = "",
) -> None:
    """Renderiza el banner de estado seguro/falla y los criterios dúctiles y frágiles activos."""
    vm = falla.get("von_mises")
    tr = falla.get("tresca")
    mcd = falla.get("mohr_coulomb_ductil")
    mcf = falla.get("mohr_coulomb_fragil")
    mm = falla.get("mohr_modificado")

    criterios_activos = [
        (nombre, cr)
        for nombre, cr in (
            ("Von Mises", vm),
            ("Tresca", tr),
            ("Mohr-Coulomb Dúctil", mcd),
            ("Mohr-Coulomb Frágil", mcf),
            ("Mohr Modificado", mm),
        )
        if cr is not None
    ]

    if criterios_activos and all(cr["estado"] == "SIN CARGA" for _, cr in criterios_activos):
        st.info(" **SIN CARGA APLICADA** — Los esfuerzos principales son nulos frente a la resistencia del material.")
    elif criterios_activos:
        todos_seguros = all(bool(cr["es_seguro"]) for _, cr in criterios_activos)
        alguno_seguro = any(bool(cr["es_seguro"]) for _, cr in criterios_activos)
        resumen_n = " · ".join(
            f"{nom}: n={_fmt_fs(cr['factor_seguridad'])}" for nom, cr in criterios_activos
        )
        if todos_seguros:
            st.success(f"**DISEÑO SEGURO** — Todos los criterios activos cumplen ({resumen_n}).")
        elif alguno_seguro:
            st.warning(f"**ZONA CRÍTICA / DISCREPANCIA ENTRE CRITERIOS** — ({resumen_n}).")
        else:
            st.error(f"**FALLA ESTÁTICA** — Los criterios activos superan el límite del material ({resumen_n}).")

    if vm is not None and tr is not None:
        col_vm, col_tr, col_mcd = st.columns(3)
        with col_vm:
            st.metric(
                f"Von Mises{etiqueta_sufijo} (Distorsión)",
                f"n = {_fmt_fs(vm['factor_seguridad'])}",
                delta=f"σ' = {vm['esfuerzo_equivalente']:.2f} {u} · {vm['estado']}",
                delta_color="normal" if vm["es_seguro"] else "inverse",
            )
        with col_tr:
            st.metric(
                f"Tresca{etiqueta_sufijo} (Cortante Máx. 3D)",
                f"n = {_fmt_fs(tr['factor_seguridad'])}",
                delta=f"σ_T = {tr['esfuerzo_equivalente']:.2f} {u} · {tr['estado']}",
                delta_color="normal" if tr["es_seguro"] else "inverse",
            )
        if mcd is not None:
            with col_mcd:
                st.metric(
                    f"Mohr-Coulomb Dúctil{etiqueta_sufijo}",
                    f"n = {_fmt_fs(mcd['factor_seguridad'])}",
                    delta=f"{mcd.get('zona', '')} · {mcd['estado']}",
                    delta_color="normal" if mcd["es_seguro"] else "inverse",
                )

    if mcf is not None and mm is not None:
        col_mcf, col_mm = st.columns(2)
        with col_mcf:
            st.metric(
                f"Mohr-Coulomb Frágil{etiqueta_sufijo}",
                f"n = {_fmt_fs(mcf['factor_seguridad'])}",
                delta=f"{mcf.get('zona', '')} · {mcf['estado']}",
                delta_color="normal" if mcf["es_seguro"] else "inverse",
            )
        with col_mm:
            st.metric(
                f"Mohr Modificado{etiqueta_sufijo}",
                f"n = {_fmt_fs(mm['factor_seguridad'])}",
                delta=f"{mm.get('zona', '')} · {mm['estado']}",
                delta_color="normal" if mm["es_seguro"] else "inverse",
            )

    if falla.get("mismo_signo_principales") and tr is not None:
        st.caption(
            "Nota técnica: σ₁ y σ₂ tienen el mismo signo; en esfuerzo plano σ₃ = 0 pasa a ser extremo, "
            "por lo que Tresca evalúa σ_T = máx(|σ₁ − σ₂|, |σ₁|, |σ₂|) = 2·τ_max,abs."
        )


def _renderizar_paso_a_paso(resultado: dict[str, Any]) -> None:
    """Desglosa paso a paso todas las ecuaciones en LaTeX con los valores sustituidos."""
    ent = resultado["entradas"]
    cir = resultado["circulo"]
    pri = resultado["principales"]
    rot = resultado["plano_rotado"]
    falla = resultado["falla"]

    u = ent["unidades"]
    sx = float(ent["sigma_x"])
    sy = float(ent["sigma_y"])
    txy = float(ent["tau_xy"])
    theta = float(ent["theta_deg"])

    sigma_prom = float(cir["sigma_prom"])
    radio = float(cir["radio"])
    semidif = 0.5 * (sx - sy)

    s1 = float(pri["sigma_1"])
    s2 = float(pri["sigma_2"])
    tau_max_plano = float(pri["tau_max_plano"])
    tau_max_abs = float(pri["tau_max_abs"])
    tp1 = float(pri["theta_p1_deg"])
    tp2 = float(pri["theta_p2_deg"])
    ts = float(pri["theta_s_deg"])

    sxp = float(rot["sigma_x_prima"])
    syp = float(rot["sigma_y_prima"])
    txyp = float(rot["tau_xy_prima"])

    with st.expander("📐 Paso a paso matemático (ecuaciones y sustitución en LaTeX)", expanded=False):
        if ent.get("concentrador_activo"):
            st.markdown("**0. Aplicación de concentradores de esfuerzo ($K_t, K_{ts}$)**")
            st.latex(
                rf"\sigma_{{x,\text{{eff}}}} = K_t\,\sigma_x = {ent['kt']:.2f}\cdot{_fmt_par(ent['sigma_x_nominal'])} = {sx:.2f}\text{{ {u}}}, \quad "
                rf"\sigma_{{y,\text{{eff}}}} = K_t\,\sigma_y = {ent['kt']:.2f}\cdot{_fmt_par(ent['sigma_y_nominal'])} = {sy:.2f}\text{{ {u}}}, \quad "
                rf"\tau_{{xy,\text{{eff}}}} = K_{{ts}}\,\tau_{{xy}} = {ent['kts']:.2f}\cdot{_fmt_par(ent['tau_xy_nominal'])} = {txy:.2f}\text{{ {u}}}"
            )
        st.markdown("**1. Centro y radio del Círculo de Mohr**")
        st.latex(
            rf"\sigma_{{\text{{prom}}}} = \frac{{\sigma_x + \sigma_y}}{{2}} = \frac{{{sx:.2f} + {_fmt_par(sy)}}}{{2}} = {sigma_prom:.2f}\text{{ {u}}}"
        )
        st.latex(
            rf"R = \sqrt{{\left(\frac{{\sigma_x - \sigma_y}}{{2}}\right)^2 + \tau_{{xy}}^2}} "
            rf"= \sqrt{{\left(\frac{{{sx:.2f} - {_fmt_par(sy)}}}{{2}}\right)^2 + {_fmt_par(txy)}^2}} "
            rf"= \sqrt{{{_fmt_par(semidif)}^2 + {_fmt_par(txy)}^2}} = {radio:.2f}\text{{ {u}}}"
        )

        st.markdown("**2. Esfuerzos principales y cortante máximo**")
        st.latex(
            rf"\sigma_1 = \sigma_{{\text{{prom}}}} + R = {sigma_prom:.2f} + {radio:.2f} = {s1:.2f}\text{{ {u}}}, \qquad "
            rf"\sigma_2 = \sigma_{{\text{{prom}}}} - R = {sigma_prom:.2f} - {radio:.2f} = {s2:.2f}\text{{ {u}}}"
        )
        st.latex(
            rf"\tau_{{\max,\text{{plano}}}} = R = {tau_max_plano:.2f}\text{{ {u}}}, \qquad "
            rf"\tau_{{\max,\text{{abs}}}} = \frac{{\sigma_{{\max,3D}} - \sigma_{{\min,3D}}}}{{2}} = {tau_max_abs:.2f}\text{{ {u}}}"
        )

        st.markdown("**3. Orientación de los planos principales y de cortante máximo**")
        if cir["es_hidrostatico"]:
            st.info("Estado hidrostático ($R = 0$): toda dirección es un plano principal con $\\tau = 0$.")
        else:
            st.latex(
                rf"2\theta_{{p1}} = \operatorname{{atan2}}\!\left(2\tau_{{xy}},\, \sigma_x - \sigma_y\right) "
                rf"= \operatorname{{atan2}}\!\left({2.0 * txy:.2f},\, {sx - sy:.2f}\right) "
                rf"\implies \theta_{{p1}} = {tp1:.2f}^\circ,\quad \theta_{{p2}} = {tp2:.2f}^\circ"
            )
            st.latex(
                rf"\theta_s = \theta_{{p1}} - 45^\circ \equiv {ts:.2f}^\circ\text{{ (normalizado en }}(-90^\circ, 90^\circ]\text{{)}}"
            )

        st.markdown(f"**4. Transformación al plano rotado ($\\theta = {theta:.2f}^\\circ$, $2\\theta = {2.0 * theta:.2f}^\\circ$)**")
        dos_theta_rad = 2.0 * float(np.radians(theta))
        cos_2t = float(np.cos(dos_theta_rad))
        sin_2t = float(np.sin(dos_theta_rad))
        st.latex(
            rf"\sigma_{{x'}} = \sigma_{{\text{{prom}}}} + \frac{{\sigma_x - \sigma_y}}{{2}}\cos(2\theta) + \tau_{{xy}}\sin(2\theta) "
            rf"= {sigma_prom:.2f} + {_fmt_par(semidif)}({cos_2t:.4f}) + {_fmt_par(txy)}({sin_2t:.4f}) = {sxp:.2f}\text{{ {u}}}"
        )
        st.latex(
            rf"\sigma_{{y'}} = \sigma_{{\text{{prom}}}} - \frac{{\sigma_x - \sigma_y}}{{2}}\cos(2\theta) - \tau_{{xy}}\sin(2\theta) "
            rf"= {sigma_prom:.2f} - {_fmt_par(semidif)}({cos_2t:.4f}) - {_fmt_par(txy)}({sin_2t:.4f}) = {syp:.2f}\text{{ {u}}}"
        )
        st.latex(
            rf"\tau_{{x'y'}} = -\frac{{\sigma_x - \sigma_y}}{{2}}\sin(2\theta) + \tau_{{xy}}\cos(2\theta) "
            rf"= -{_fmt_par(semidif)}({sin_2t:.4f}) + {_fmt_par(txy)}({cos_2t:.4f}) = {txyp:.2f}\text{{ {u}}}"
        )

        if falla is not None:
            _renderizar_paso_a_paso_falla_mohr(falla, s1, s2, u)


_MAX_CACHE_EXTRACCIONES: int = 20


def _ejecutar_extraccion_imagenes(
    extractor: ExtractorImagen,
    archivos: list[Any],
    contexto: str,
    forzar_relectura: bool = False,
) -> None:
    """Ejecuta lectura multimodal con caché SHA-256 en sesión para evitar llamadas repetidas."""
    lista_imgs = [
        (archivo.getvalue(), archivo.name, getattr(archivo, "type", None))
        for archivo in archivos
    ]
    clave_hash = calcular_hash_imagenes(
        lista_imgs,
        contexto_usuario=contexto,
        modelo=extractor.modelo,
    )
    cache: dict[str, dict[str, Any]] = st.session_state.setdefault("cache_extracciones_sha256", {})

    if not forzar_relectura and clave_hash in cache:
        extraccion = copy.deepcopy(cache[clave_hash])
        extraccion["desde_cache"] = True
        extraccion["hash_sha256"] = clave_hash
        st.session_state["extraccion_pendiente"] = extraccion
        st.session_state["extraccion_cache_msg"] = (
            "Lectura recuperada desde caché local SHA-256 sin volver a llamar a la API."
        )
        _precargar_revision_desde_extraccion(extraccion)
        return

    with st.spinner(
        f"Comprimiendo y leyendo {len(lista_imgs)} imagen(es) con {extractor.modelo} (solo extracción)..."
    ):
        try:
            extraccion = extractor.extraer_desde_imagenes(
                imagenes=lista_imgs,
                contexto_usuario=contexto,
            )
        except (ExtractorImagenError, TutorIAError, ValueError) as exc:
            st.error(str(exc))
        else:
            extraccion["desde_cache"] = False
            extraccion["hash_sha256"] = clave_hash
            if len(cache) >= _MAX_CACHE_EXTRACCIONES and clave_hash not in cache:
                primera_clave = next(iter(cache))
                cache.pop(primera_clave, None)
            cache[clave_hash] = copy.deepcopy(extraccion)
            st.session_state["extraccion_cache_msg"] = None
            st.session_state["extraccion_pendiente"] = extraccion
            _precargar_revision_desde_extraccion(extraccion)


def _renderizar_mensajes_transicion() -> None:
    """Muestra banners de confirmación de foto, caché o carga de archivo .json en el módulo."""
    msg_confirmado = st.session_state.get("extraccion_confirmada_msg")
    if msg_confirmado:
        st.success(f"✅ {msg_confirmado}")
        st.session_state["extraccion_confirmada_msg"] = None

    msg_cache = st.session_state.get("extraccion_cache_msg")
    if msg_cache:
        st.info(f"⚡ {msg_cache}")
        st.session_state["extraccion_cache_msg"] = None

    msg_json = st.session_state.get("modelo_json_msg")
    if msg_json:
        st.success(f"💾 {msg_json}")
        st.session_state["modelo_json_msg"] = None


def _aplicar_modelo_json_en_estado(modelo: dict[str, Any], tutor_prefijo: str) -> None:
    """Aplica los parámetros de un modelo .json cargado directamente en st.session_state."""
    params = modelo["parametros"]
    modulo = modelo["modulo"]
    prefijo_map = {"mohr_2d": "", "recipiente_presion": "cil_", "viga_eje": "vig_", "combinado_3d": "c3d_"}
    if modulo in prefijo_map:
        p = prefijo_map[modulo]
        sist_json = str(params.get(f"{p}unidades", st.session_state.get(f"{p}unidades", "MPa")))
        _sincronizar_unidades_modulo(p, sist_json)

    for clave, valor in params.items():
        st.session_state[clave] = copy.deepcopy(valor) if isinstance(valor, list) else valor

    if modulo == "viga_eje":
        if "vig_poleas" not in params:
            st.session_state["vig_poleas"] = []
        _asegurar_geometria_seccion_viga()
        st.session_state.pop("vig_cargas_borrador", None)
        st.session_state["vig_editor_version"] = int(st.session_state.get("vig_editor_version", 0)) + 1
    elif modulo == "combinado_3d":
        _asegurar_geometria_seccion_3d()
        st.session_state.pop("c3d_cargas_borrador", None)
        st.session_state.pop("c3d_tramos_borrador", None)
        st.session_state["c3d_editor_version"] = int(st.session_state.get("c3d_editor_version", 0)) + 1

    mapa_flags = {
        "mohr_2d": "mohr_analisis_activo",
        "recipiente_presion": "cil_analisis_activo",
        "viga_eje": "vig_analisis_activo",
        "combinado_3d": "c3d_analisis_activo",
    }
    if modulo in mapa_flags:
        st.session_state[mapa_flags[modulo]] = True

    st.session_state[f"{tutor_prefijo}_explicacion"] = None
    st.session_state[f"{tutor_prefijo}_explicacion_firma"] = None
    st.session_state["modelo_json_msg"] = f"Modelo «{modelo['nombre']}» cargado correctamente (0 tokens)."


def _renderizar_guia_introductoria(modulo_id: str, clave_flag: str, key_btn: str) -> None:
    """Renderiza la pantalla de bienvenida y guía teórica cuando aún no hay análisis activo."""
    st.info(
        "👋 **Módulo en espera (sin resultados precargados):** elige un **Preset clásico** en la barra lateral, "
        "importa un modelo `.json`, sube una foto en **Importar desde Foto**, o ajusta tus parámetros a la izquierda "
        "y pulsa el botón inferior para calcular."
    )
    st.button(
        "🚀 Calcular / Analizar con los parámetros actuales",
        type="primary",
        width="stretch",
        key=key_btn,
        on_click=_activar_analisis,
        args=(clave_flag,),
    )

    if modulo_id == "mohr_2d":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                st.markdown("#### 1. ¿Qué puedes hacer en este módulo?")
                st.markdown(
                    "- Evaluar estados planos de esfuerzo $(\\sigma_x, \\sigma_y, \\tau_{xy})$ con rotación arbitraria $\\theta$.\n"
                    "- Aplicar **materiales del catálogo de Shigley** (Tablas A-20, A-21 y A-24) y **concentradores** $(K_t, K_{ts})$.\n"
                    "- Inspeccionar el **Círculo de Mohr 2D**, el **elemento diferencial rotado** y la **envolvente de falla**.\n"
                    "- Cargar un **Preset clásico**, un archivo **`.json` (0 tokens)** o extraer datos desde una **foto** y consultar al **Tutor IA**."
                )
            with st.container(border=True):
                st.markdown("#### 3. Convenciones de signos utilizadas")
                st.markdown(
                    "- **Esfuerzos normales** ($\\sigma_x, \\sigma_y$): **+** tracción, **−** compresión.\n"
                    "- **Cortante $\\tau_{xy}$:** positivo hacia arriba sobre la cara $+x$ (par antihorario en caras $x$).\n"
                    "- **Rotación $\\theta$:** positiva en sentido **antihorario (CCW)** desde $+x$ hacia $+x'$.\n"
                    "- **Círculo de Mohr:** eje horizontal $+\\sigma$ a la derecha y eje vertical $+\\tau$ **hacia abajo** "
                    "($X=(\\sigma_x,\\tau_{xy})$, $Y=(\\sigma_y,-\\tau_{xy})$), manteniendo el mismo sentido de giro $2\\theta$."
                )
        with col2:
            with st.container(border=True):
                st.markdown("#### 2. Fórmulas principales")
                st.latex(r"\sigma_{\text{prom}} = \frac{\sigma_x + \sigma_y}{2}, \qquad R = \sqrt{\left(\frac{\sigma_x - \sigma_y}{2}\right)^2 + \tau_{xy}^2}")
                st.latex(r"\sigma_{1,2} = \sigma_{\text{prom}} \pm R, \qquad \tan(2\theta_p) = \frac{2\tau_{xy}}{\sigma_x - \sigma_y}")
                st.latex(r"\sigma_{x',y'} = \sigma_{\text{prom}} \pm \frac{\sigma_x-\sigma_y}{2}\cos 2\theta \pm \tau_{xy}\sin 2\theta, \quad \tau_{x'y'} = -\frac{\sigma_x-\sigma_y}{2}\sin 2\theta + \tau_{xy}\cos 2\theta")
                st.latex(r"\sigma'_{\text{VM}} = \sqrt{\sigma_1^2 - \sigma_1\sigma_2 + \sigma_2^2}, \qquad \sigma_{\text{Tresca}} = \sigma_{\max,3D} - \sigma_{\min,3D}")
                st.latex(r"\text{MC-Dúctil: } \frac{\sigma_1}{S_{yt}} - \frac{\sigma_2}{S_{yc}} = \frac{1}{n} \quad (\sigma_1 \ge 0 > \sigma_2)")
                st.latex(r"\text{MC-Frágil / Mohr Mod.: } \frac{\sigma_1}{S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n} \;\text{ vs }\; \frac{(S_{uc}-S_{ut})\sigma_1}{S_{uc}S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}")
            with st.container(border=True):
                st.markdown("#### 4. Breve repaso teórico")
                st.markdown(
                    "- **Dúctil vs. Frágil:** los materiales dúctiles fallan por fluencia/distorsión (Von Mises, Tresca, Mohr-Coulomb Dúctil); "
                    "los frágiles como el hierro fundido tienen $S_{uc} \\gg S_{ut}$ y se evalúan con Mohr-Coulomb Frágil y Mohr Modificado.\n"
                    "- **Rol de $\\sigma_3 = 0$:** en esfuerzo plano, si $\\sigma_1$ y $\\sigma_2$ comparten signo, "
                    "$\\sigma_3 = 0$ pasa a ser un extremo 3D y $\\tau_{\\max,\\text{abs}} = \\frac{1}{2}\\max(|\\sigma_1-\\sigma_2|, |\\sigma_1|, |\\sigma_2|)$."
                )

    elif modulo_id == "recipiente_presion":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                st.markdown("#### 1. ¿Qué puedes hacer en este módulo?")
                st.markdown(
                    "- Analizar **cilindros** y **esferas** sometidos a presión interna $p_i$ y externa $p_o$.\n"
                    "- Combinar con **carga axial externa $F$** y **torque $T$** en cilindros, evaluando el perfil radial completo de $r_i$ a $r_o$.\n"
                    "- Seleccionar **materiales de Shigley (dúctiles o frágiles)** y **concentradores** $(K_t, K_{ts})$ con enlace directo a Mohr 2D.\n"
                    "- Usar un **Preset clásico**, importar `.json` o extraer el enunciado desde una foto."
                )
            with st.container(border=True):
                st.markdown("#### 3. Convenciones de signos utilizadas")
                st.markdown(
                    "- **Presiones $p_i, p_o \\ge 0$:** actúan comprimiendo las paredes; en pared interna $\\sigma_r(r_i) = -p_i$.\n"
                    "- **Esfuerzo tangencial/circunferencial $\\sigma_\\theta$:** positivo en tracción (expansión del recipiente).\n"
                    "- **Carga axial $F$:** positiva en tracción ($+z$); extremos cerrados añaden compresión/tracción longitudinal por presión.\n"
                    "- **Torque $T$:** genera $\\tau_{\\theta z}(r) = Tr/J$ lineal con el radio, máximo en $r = r_o$."
                )
        with col2:
            with st.container(border=True):
                st.markdown("#### 2. Fórmulas principales")
                st.latex(r"\text{Criterio pared delgada: } \frac{r_i}{t} \ge 10 \quad (\text{si } < 10 \Rightarrow \text{Lamé pared gruesa})")
                st.latex(r"\text{Pared delgada: } \sigma_{\theta,\text{cil}} = \frac{(p_i-p_o)r_i}{t}, \quad \sigma_{z,\text{cerr}} = \frac{(p_i-p_o)r_i}{2t}, \quad \sigma_{\theta,\text{esf}} = \sigma_\phi = \frac{(p_i-p_o)r_i}{2t}")
                st.latex(r"\text{Lamé Cilindro: } \sigma_\theta(r) = C_1 + \frac{C_2}{r^2}, \quad \sigma_r(r) = C_1 - \frac{C_2}{r^2}")
                st.latex(r"\text{Lamé Esfera: } \sigma_\theta(r) = \sigma_\phi(r) = C_1 + \frac{C_2}{2r^3}, \quad \sigma_r(r) = C_1 - \frac{C_2}{r^3}")
                st.latex(r"\text{Cargas combinadas (cilindro): } \sigma_z = \sigma_{z,\text{presión}} + \frac{F}{A}, \qquad \tau_{\theta z} = \frac{T\,r}{J}")
            with st.container(border=True):
                st.markdown("#### 4. Breve repaso teórico")
                st.markdown(
                    "- **Dónde aparece el punto crítico:** bajo presión interna pura, $\\sigma_\\theta$ máximo y $\\sigma_r = -p_i$ "
                    "se combinan en la **pared interna ($r = r_i$)** elevando $\\sigma'_{\\text{VM}}$; pero al sumar un **torque elevado**, "
                    "$\\tau_{\\theta z}$ alcanza su máximo en la **pared externa ($r = r_o$)** y puede desplazar allí el punto crítico.\n"
                    "- **Dúctil vs. Frágil:** además de los criterios 3D de fluencia, la evaluación sobre el plano crítico permite revisar "
                    "Mohr-Coulomb y Mohr Modificado cuando se modela hierro fundido."
                )

    elif modulo_id == "viga_eje":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                st.markdown("#### 1. ¿Qué puedes hacer en este módulo?")
                st.markdown(
                    "- Modelar vigas simplemente apoyadas o en voladizo con cargas puntuales, distribuidas (uniformes/triangulares), momentos, axial y torque.\n"
                    "- Analizar secciones **Rectangular, Circular maciza/hueca, Perfil I y Perfil T**.\n"
                    "- Obtener automáticamente ecuaciones de **Macaulay**, diagramas $V(x), M(x)$, el **punto crítico** $(x, y)$ y la verificación estática con catálogo de **Shigley y $(K_t, K_{ts})$**."
                )
            with st.container(border=True):
                st.markdown("#### 3. Convenciones de signos utilizadas")
                st.markdown(
                    "- **Eje $x \\in [0, L]$** hacia la derecha y **$y$ positivo hacia arriba** desde el eje neutro.\n"
                    "- **Cargas verticales $P, w$:** negativas hacia abajo ($-y$), positivas hacia arriba ($+y$).\n"
                    "- **Momentos concentrados $M_0$:** positivos en sentido antihorario (CCW), generando un salto $-M_0\\langle x - a\\rangle^0$ en $M(x)$.\n"
                    "- **Momento flector interno $M(x) > 0$:** comprime la fibra superior ($y > 0$) y tracciona la inferior ($y < 0$)."
                )
        with col2:
            with st.container(border=True):
                st.markdown("#### 2. Fórmulas principales")
                st.latex(r"\langle x - a \rangle^n = \begin{cases} 0 & x < a \\ (x-a)^n & x \ge a \end{cases}, \qquad \frac{dM}{dx} = V(x)")
                st.latex(r"\sigma_x = \frac{F_a}{A} - \frac{M\,y}{I}, \qquad \tau_{\text{cort}} = \frac{V\,Q(y)}{I\,t(y)}, \qquad \tau_{\text{tors}} = \frac{T\,r}{J}")
                st.latex(r"\sigma'_{\text{VM}} = \sqrt{\sigma_x^2 + 3\tau_{xy}^2}, \qquad \sigma_{\text{Tresca}} = \sqrt{\sigma_x^2 + 4\tau_{xy}^2}")
            with st.container(border=True):
                st.markdown("#### 4. Breve repaso teórico")
                st.markdown(
                    "- **Fibra extrema vs. unión alma-patín / eje neutro:** en vigas largas domina la flexión en la fibra extrema ($y_{\\max}$); "
                    "en **vigas cortas con perfil I o T** y alto cortante, la reducción abrupta de espesor $t = t_w$ en la **unión alma-patín** "
                    "combina flexión apreciable con cortante alto y suele gobernar el diseño.\n"
                    "- **Falla frágil y concentradores:** chaveteros, escalones y filetes multiplican por $K_t, K_{ts}$ antes de evaluar Mohr 2D."
                )

    else:  # combinado_3d
        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                st.markdown("#### 1. ¿Qué puedes hacer en este módulo?")
                st.markdown(
                    "- Modelar **postes acodados, ménsulas en L y barras espaciales** por tramos conectados en 3D.\n"
                    "- Definir fuerzas por **magnitud y dirección $D \\to E$**, por **componentes** o **momentos libres**, en secciones **Circular, Hueca, Rectangular, Perfil I o Perfil T**.\n"
                    "- Evaluar automáticamente $\\vec{F}_{\\text{res}}$, $\\vec{M} = \\sum(\\vec{r}_i \\times \\vec{F}_i)$, esfuerzos en $H$, **materiales Shigley**, **concentradores $(K_t, K_{ts})$** y **Mohr 2D**."
                )
            with st.container(border=True):
                st.markdown("#### 3. Convenciones de signos utilizadas")
                st.markdown(
                    "- **Sistema cartesiano dextrógiro** y **regla de la mano derecha** para $\\vec{r} \\times \\vec{F}$ (con $\\vec{r}$ desde el centroide del corte al punto de aplicación $D$).\n"
                    "- **Base local en el corte:** $(\\hat{e}_1, \\hat{e}_2, \\hat{e}_n)$ con $\\hat{e}_1 \\times \\hat{e}_2 = \\hat{e}_n$ (normal saliente del tramo).\n"
                    "- **Esfuerzos normales:** $F_a > 0$ tracción; $M_1$ respecto a $\\hat{e}_1$ tracciona $+c_2$, y $M_2$ respecto a $\\hat{e}_2$ tracciona $-c_1$."
                )
        with col2:
            with st.container(border=True):
                st.markdown("#### 2. Fórmulas principales")
                st.latex(r"\vec{F} = F\,\frac{\overrightarrow{DE}}{\|\overrightarrow{DE}\|}, \qquad \vec{M}_{\text{corte}} = \sum \left(\vec{r}_i \times \vec{F}_i\right)")
                st.latex(r"F_a = \vec{F}\cdot\hat{e}_n, \quad V_{1,2} = \vec{F}\cdot\hat{e}_{1,2}, \quad T = \vec{M}\cdot\hat{e}_n, \quad M_{1,2} = \vec{M}\cdot\hat{e}_{1,2}")
                st.latex(r"\sigma_H = \frac{F_a}{A} + \frac{M_1 c_2}{I_1} - \frac{M_2 c_1}{I_2}, \qquad \vec{\tau}_H = \vec{\tau}_{\text{tors}}(T) + \vec{\tau}_{\text{cort}}(V_1, V_2)")
                st.latex(r"(\sigma_H,\, 0,\, \tau_H) \xrightarrow{\;K_t, K_{ts}\;} \text{Mohr 2D} \implies \sigma_1, \sigma_2, \tau_{\max,\text{abs}}, n")
            with st.container(border=True):
                st.markdown("#### 4. Breve repaso teórico")
                st.markdown(
                    "- **Superposición vectorial de cortantes:** en el punto de evaluación $H$, el cortante torsional $T r / J$ y el cortante "
                    "transversal $V Q / (I t)$ pueden **sumarse o restarse** según el lado de la sección (como en Beer & Johnston P8.73 entre $H$ y $K$).\n"
                    "- **Estado plano en la superficie:** sobre la fibra libre de la sección, el estado es plano $(\\sigma_H, 0, \\tau_H)$, "
                    "permitiendo aplicar directamente criterios dúctiles y frágiles desde el Círculo de Mohr 2D."
                )


def _renderizar_exportar_importar_modelo(
    modulo_id: str,
    parametros: dict[str, Any],
    nombre_archivo: str,
    tutor_prefijo: str,
    key_prefix: str,
) -> None:
    """Renderiza controles para descargar e importar modelos paramétricos .json (0 tokens)."""
    with st.expander("💾 Guardar / Cargar modelo paramétrico (.json · 0 tokens)", expanded=False):
        col_dl, col_ul = st.columns(2, gap="large")
        with col_dl:
            json_texto = serializar_modelo_json(
                modulo_id,
                parametros,
                nombre=nombre_archivo.replace(".json", ""),
            )
            st.download_button(
                "⬇️ Descargar configuración (.json)",
                data=json_texto.encode("utf-8"),
                file_name=nombre_archivo,
                mime="application/json",
                width="stretch",
                key=f"{key_prefix}_dl_json",
            )
        with col_ul:
            archivo_json = st.file_uploader(
                "Importar archivo (.json)",
                type=["json"],
                key=f"{key_prefix}_ul_json",
            )
            if archivo_json is not None:
                try:
                    modelo = cargar_modelo_json(archivo_json.getvalue(), modulo_esperado=modulo_id)
                except ValueError as exc:
                    st.error(f"Archivo inválido: {exc}")
                else:
                    st.button(
                        f"📂 Cargar «{modelo['nombre']}»",
                        type="primary",
                        width="stretch",
                        key=f"{key_prefix}_btn_cargar_json",
                        on_click=_aplicar_modelo_json_en_estado,
                        args=(modelo, tutor_prefijo),
                    )


def _renderizar_lector_imagen() -> None:
    """Renderiza el cargador multi-imagen de libro con revisión editable antes de calcular."""
    extractor = ExtractorImagen(api_key=_obtener_api_key_sesion())
    archivos_actuales: list[Any] = []
    contexto_actual = ""

    with st.container(border=True):
        st.markdown("### 📷 Importar ejercicio desde foto(s) o captura(s) de libro")
        st.caption(
            f"Puedes subir hasta {MAX_IMAGENES} imágenes del mismo ejercicio (se optimizan automáticamente a "
            f"máx. 1400 px para reducir consumo). Modelo extractor: `{MODELO_EXTRACTOR_POR_DEFECTO}` · "
            "Tú verificas y editas los datos antes de enviarlo al Modelador."
        )
        archivos = st.file_uploader(
            "Sube una o varias imágenes del ejercicio (PNG, JPG, JPEG o WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="lector_imagen_upload",
        )
        archivos_actuales = list(archivos or [])

        if archivos_actuales:
            if len(archivos_actuales) > MAX_IMAGENES:
                st.warning(
                    f"Seleccionaste {len(archivos_actuales)} imágenes; solo se procesarán las primeras {MAX_IMAGENES}."
                )
                archivos_actuales = archivos_actuales[:MAX_IMAGENES]

            for inicio in range(0, len(archivos_actuales), 3):
                fila = archivos_actuales[inicio : inicio + 3]
                cols_img = st.columns(len(fila))
                for offset, archivo in enumerate(fila):
                    cols_img[offset].image(
                        archivo,
                        caption=f"Imagen {inicio + offset + 1}: {archivo.name}",
                        width="stretch",
                    )

            contexto_actual = st.text_input(
                "Contexto o aclaración opcional (ej. 'imagen 1 es el enunciado, imagen 2 es la tabla de acero A36')",
                key="lector_imagen_contexto",
            )
            if not extractor.esta_disponible():
                st.warning(
                    "No hay `GEMINI_API_KEY` configurada. Pega tu clave en la barra lateral "
                    "(«🔑 API Key Gemini (opcional)»), en *Settings → Secrets* de Streamlit Cloud "
                    "o en `ing-tutor-app/.env` para habilitar la lectura automática de imágenes. "
                    "El modelador manual (0 tokens) sigue funcionando al 100% sin clave."
                )
                st.button(
                    "🔍 Leer datos de las imágenes (sin calcular)",
                    disabled=True,
                    width="stretch",
                )
            else:
                etiqueta_btn = (
                    f"🔍 Leer datos de {len(archivos_actuales)} imagen(es) (sin calcular)"
                )
                if st.button(etiqueta_btn, type="primary", width="stretch"):
                    _ejecutar_extraccion_imagenes(extractor, archivos_actuales, contexto_actual)

    extraccion_pendiente = st.session_state.get("extraccion_pendiente")
    if extraccion_pendiente is not None:
        _renderizar_revision_extraccion(
            extraccion_pendiente,
            extractor=extractor,
            archivos_actuales=archivos_actuales,
        )


def _renderizar_revision_extraccion(
    extraccion: dict[str, Any],
    extractor: ExtractorImagen,
    archivos_actuales: list[Any],
) -> None:
    """Muestra la tarjeta editable de verificación previa fuera de cualquier expander anidado."""
    etiquetas_tipo = {
        "mohr_2d": "Esfuerzos Planos / Círculo de Mohr 2D",
        "cilindro_presion": "Recipiente a presión (Cilindro / Esfera)",
        "viga_eje": "Viga o Eje combinado",
        "combinado_3d": "Esfuerzos Combinados 3D (Postes / Ménsulas)",
        "desconocido": "Tipo de problema no identificado",
    }

    # Garantizar inicialización si la extracción llegó pre-cargada externamente
    if "rev_tipo_problema" not in st.session_state:
        _precargar_revision_desde_extraccion(extraccion)

    with st.container(border=True):
        st.markdown("### 🔎 Verificación y edición previa al cálculo")
        c1, c2, c3 = st.columns(3)
        tipo_actual = c1.selectbox(
            "Tipo de problema (puedes corregirlo)",
            options=["mohr_2d", "cilindro_presion", "viga_eje", "combinado_3d", "desconocido"],
            format_func=lambda k: etiquetas_tipo.get(k, k),
            key="rev_tipo_problema",
        )
        c2.markdown(f"**Confianza de lectura:** `{extraccion.get('confianza', 'media')}`")
        modelo = extraccion.get("modelo_usado") or MODELO_EXTRACTOR_POR_DEFECTO
        num_imgs = extraccion.get("num_imagenes", 1)
        sufijo_cache = " · ⚡ Caché SHA-256" if extraccion.get("desde_cache") else ""
        c3.markdown(f"**Modelo lector:** `{modelo}` · **{num_imgs} img(s)**{sufijo_cache}")

        for aviso in extraccion.get("advertencias", []):
            st.warning(f"⚠️ {aviso}")

        e1, e2 = st.columns([2, 1])
        e1.text_area(
            "Resumen leído del enunciado (editable)",
            key="rev_enunciado_resumen",
            height=75,
        )
        e2.text_input(
            "Material leído (editable, opcional)",
            key="rev_material_nombre",
        )

        if tipo_actual == "mohr_2d":
            mohr = extraccion.get("mohr_2d") or {}
            if mohr.get("notas_signos"):
                st.info(f"🧭 **Interpretación de signos:** {mohr['notas_signos']}")

            r_col1, r_col2, r_col3, r_col4 = st.columns(4)
            rev_unidades = r_col1.radio(
                "Unidades verificadas",
                options=["MPa", "ksi"],
                horizontal=True,
                key="rev_unidades",
            )
            r_col2.number_input(f"σx ({rev_unidades})", step=5.0, format="%.2f", key="rev_sigma_x")
            r_col3.number_input(f"σy ({rev_unidades})", step=5.0, format="%.2f", key="rev_sigma_y")
            r_col4.number_input(f"τxy ({rev_unidades})", step=5.0, format="%.2f", key="rev_tau_xy")

            s_col1, s_col2, s_col3 = st.columns(3)
            s_col1.slider(
                "θ (°)",
                min_value=-90.0,
                max_value=90.0,
                step=0.5,
                key="rev_theta_deg",
            )
            rev_usar_sy = s_col2.checkbox("Incluir Sy", key="rev_usar_sy")
            s_col3.number_input(
                f"Sy ({rev_unidades})",
                min_value=1.0,
                step=10.0,
                format="%.2f",
                disabled=not rev_usar_sy,
                key="rev_sy",
            )

            b1, b2 = st.columns([2, 1])
            b1.button(
                "✅ Confirmar y cargar en Mohr 2D",
                type="primary",
                width="stretch",
                on_click=_aplicar_revision_a_mohr,
            )
            b2.button(
                "✖️ Descartar lectura",
                width="stretch",
                on_click=_descartar_extraccion,
            )
        elif tipo_actual == "cilindro_presion":
            st.info(
                "Verifica y ajusta los datos del cilindro antes de ejecutar el cálculo determinista "
                "de pared delgada o gruesa (Lamé)."
            )
            cu0, cu1, cu2, cu3 = st.columns(4)
            cu0.selectbox(
                "Geometría",
                options=["cilindro", "esfera"],
                key="rev_cil_geometria",
            )
            rev_unidades_cil = cu1.radio(
                "Unidades de esfuerzo/presión",
                options=["MPa", "ksi"],
                horizontal=True,
                key="rev_unidades",
            )
            rev_usar_sy_cil = cu2.checkbox("Incluir Sy", key="rev_usar_sy")
            cu3.number_input(
                f"Sy ({rev_unidades_cil})",
                min_value=1.0,
                step=10.0,
                format="%.2f",
                disabled=not rev_usar_sy_cil,
                key="rev_sy",
            )

            u_len_sug = "mm" if rev_unidades_cil == "MPa" else "in"
            c_col1, c_col2, c_col3, c_col4 = st.columns(4)
            c_col1.number_input(f"Radio interno rᵢ ({u_len_sug})", min_value=0.01, format="%.3f", key="rev_cil_ri")
            c_col2.number_input(f"Radio externo rₒ ({u_len_sug}, opcional)", min_value=0.0, format="%.3f", key="rev_cil_ro")
            c_col3.number_input(f"Espesor t ({u_len_sug})", min_value=0.0, format="%.3f", key="rev_cil_t")
            c_col4.text_input("Unidad longitud", key="rev_cil_unidad_len")

            c_col5, c_col6, c_col7, c_col8 = st.columns(4)
            c_col5.number_input(f"Presión interna pᵢ ({rev_unidades_cil})", min_value=0.0, format="%.3f", key="rev_cil_pi")
            c_col6.number_input(f"Presión externa pₒ ({rev_unidades_cil})", min_value=0.0, format="%.3f", key="rev_cil_po")
            u_ax = "kN" if rev_unidades_cil == "MPa" else "kip"
            u_tq = "N·m" if rev_unidades_cil == "MPa" else "kip·in"
            c_col7.number_input(f"Carga axial ({u_ax})", format="%.3f", key="rev_cil_axial")
            c_col8.number_input(f"Torque ({u_tq})", format="%.3f", key="rev_cil_torque")

            st.checkbox("Extremos cerrados", key="rev_cil_cerrados")
            b1, b2 = st.columns([2, 1])
            b1.button(
                "✅ Confirmar y cargar en Cilindros",
                type="primary",
                width="stretch",
                on_click=_aplicar_revision_a_cilindro,
            )
            b2.button("✖️ Descartar lectura", width="stretch", on_click=_descartar_extraccion)
        elif tipo_actual == "viga_eje":
            st.info(
                "Verifica y ajusta los datos leídos de la viga o eje antes de pasar al constructor "
                "visual y ecuaciones de singularidad."
            )
            vu1, vu2, vu3 = st.columns(3)
            rev_unidades_vig = vu1.radio(
                "Unidades de esfuerzo",
                options=["MPa", "ksi"],
                horizontal=True,
                key="rev_unidades",
            )
            rev_usar_sy_vig = vu2.checkbox("Incluir Sy", key="rev_usar_sy")
            vu3.number_input(
                f"Sy ({rev_unidades_vig})",
                min_value=1.0,
                step=10.0,
                format="%.2f",
                disabled=not rev_usar_sy_vig,
                key="rev_sy",
            )

            u_viga = "m" if rev_unidades_vig == "MPa" else "ft"
            u_sec = "mm" if rev_unidades_vig == "MPa" else "in"
            v1, v2, v3 = st.columns(3)
            v1.number_input(f"Longitud L ({u_viga})", min_value=0.1, format="%.3f", key="rev_vig_longitud")
            v2.selectbox(
                "Esquema de apoyos",
                options=["simplemente_apoyada", "empotrada_izq", "empotrada_der"],
                key="rev_vig_apoyo_modo",
            )
            v3.selectbox(
                "Sección transversal",
                options=["rectangular", "circular_maciza", "circular_hueca", "perfil_i", "perfil_t"],
                key="rev_vig_sec_tipo",
            )

            va1, va2, vs1, vs2 = st.columns(4)
            va1.number_input(f"Apoyo A x_A ({u_viga})", min_value=0.0, format="%.3f", key="rev_vig_xa")
            va2.number_input(f"Apoyo B x_B ({u_viga})", min_value=0.0, format="%.3f", key="rev_vig_xb")
            vs1.number_input(f"Ancho b / Diámetro d ({u_sec})", min_value=1.0, format="%.2f", key="rev_vig_b")
            vs2.number_input(f"Altura h ({u_sec})", min_value=1.0, format="%.2f", key="rev_vig_h")

            if st.session_state.get("rev_vig_apoyos"):
                st.caption(f"Apoyos detectados en imagen: {st.session_state['rev_vig_apoyos']}")
            if st.session_state.get("rev_vig_cargas_txt"):
                st.caption(f"Cargas detectadas en imagen: {st.session_state['rev_vig_cargas_txt']}")

            b1, b2 = st.columns([2, 1])
            b1.button(
                "✅ Confirmar y cargar en Vigas / Ejes",
                type="primary",
                width="stretch",
                on_click=_aplicar_revision_a_viga,
            )
            b2.button("✖️ Descartar lectura", width="stretch", on_click=_descartar_extraccion)
        elif tipo_actual == "combinado_3d":
            st.info(
                "Verifica el eje del corte, las coordenadas del punto de corte, la sección, el punto H "
                "y el JSON de cargas 3D antes de ejecutar el cálculo vectorial."
            )
            cu1, cu2, cu3 = st.columns(3)
            rev_unidades_3d = cu1.radio(
                "Unidades de esfuerzo",
                options=["ksi", "MPa"],
                horizontal=True,
                key="rev_unidades",
            )
            rev_usar_sy_3d = cu2.checkbox("Incluir Sy", key="rev_usar_sy")
            cu3.number_input(
                f"Sy ({rev_unidades_3d})",
                min_value=1.0,
                step=5.0,
                format="%.2f",
                disabled=not rev_usar_sy_3d,
                key="rev_sy",
            )

            u_coord_rev = "m" if rev_unidades_3d == "MPa" else "in"
            u_sec_rev = "mm" if rev_unidades_3d == "MPa" else "in"
            g1, g2, g3, g4 = st.columns(4)
            g1.selectbox(
                "Eje normal saliente del corte",
                options=["+y", "+x", "+z", "-x", "-y", "-z"],
                key="rev_c3d_eje_corte",
            )
            g2.number_input(f"Origen corte X ({u_coord_rev})", format="%.3f", key="rev_c3d_ox")
            g3.number_input(f"Origen corte Y ({u_coord_rev})", format="%.3f", key="rev_c3d_oy")
            g4.number_input(f"Origen corte Z ({u_coord_rev})", format="%.3f", key="rev_c3d_oz")

            s1, s2, s3, s4 = st.columns(4)
            sec_rev_3d = s1.selectbox(
                "Sección en el corte",
                options=["circular_maciza", "circular_hueca", "rectangular", "perfil_i", "perfil_t"],
                key="rev_c3d_sec_tipo",
            )
            if sec_rev_3d == "circular_maciza":
                s2.number_input(f"Diámetro D ({u_sec_rev})", min_value=0.05, format="%.3f", key="rev_c3d_d")
            elif sec_rev_3d == "circular_hueca":
                s2.number_input(f"D_ext ({u_sec_rev})", min_value=0.05, format="%.3f", key="rev_c3d_do")
                s3.number_input(f"D_int ({u_sec_rev})", min_value=0.02, format="%.3f", key="rev_c3d_di")
            elif sec_rev_3d == "rectangular":
                s2.number_input(f"b₁ ({u_sec_rev})", min_value=0.05, format="%.3f", key="rev_c3d_b1")
                s3.number_input(f"b₂ ({u_sec_rev})", min_value=0.05, format="%.3f", key="rev_c3d_b2")
            else:
                s2.number_input(f"h ({u_sec_rev})", min_value=0.5, format="%.2f", key="rev_c3d_h")
                s3.number_input(f"b_f ({u_sec_rev})", min_value=0.5, format="%.2f", key="rev_c3d_bf")
            s4.text_input("Etiqueta punto H", key="rev_c3d_h_etq")

            h1, h2 = st.columns(2)
            h1.selectbox(
                "Modo de punto H",
                options=["preset", "angulo", "coordenadas"],
                key="rev_c3d_h_modo",
            )
            if sec_rev_3d in ("circular_maciza", "circular_hueca"):
                pos_opts_rev = ["borde_e1_pos", "borde_e1_neg", "borde_e2_pos", "borde_e2_neg", "centroide"]
            elif sec_rev_3d == "rectangular":
                pos_opts_rev = [
                    "centro_borde_e1_pos",
                    "centro_borde_e1_neg",
                    "centro_borde_e2_pos",
                    "centro_borde_e2_neg",
                    "esquina_pos_pos",
                    "esquina_neg_pos",
                    "esquina_neg_neg",
                    "esquina_pos_neg",
                    "centroide",
                ]
            elif sec_rev_3d == "perfil_i":
                pos_opts_rev = [
                    "union_alma_patin_sup",
                    "union_alma_patin_inf",
                    "fibra_sup_centro",
                    "fibra_inf_centro",
                    "borde_patin_sup_pos",
                    "borde_patin_sup_neg",
                    "eje_neutro",
                ]
            else:
                pos_opts_rev = [
                    "union_alma_patin",
                    "fibra_sup_centro",
                    "fibra_inf_centro",
                    "borde_patin_sup_pos",
                    "borde_patin_sup_neg",
                    "eje_neutro",
                ]
            if st.session_state.get("rev_c3d_h_pos") not in pos_opts_rev:
                h2.text_input("Posición notable H", key="rev_c3d_h_pos")
            else:
                h2.selectbox("Posición notable H", options=pos_opts_rev, key="rev_c3d_h_pos")

            st.text_area(
                "Cargas 3D extraídas (JSON editable antes de confirmar)",
                height=140,
                key="rev_c3d_cargas_json",
            )

            b1, b2 = st.columns([2, 1])
            b1.button(
                "✅ Confirmar y cargar en Esfuerzos Combinados 3D",
                type="primary",
                width="stretch",
                on_click=_aplicar_revision_a_3d,
            )
            b2.button("✖️ Descartar lectura", width="stretch", on_click=_descartar_extraccion)
        else:
            st.warning(
                "Si el modelo no identificó el tipo de problema, cámbialo arriba en "
                "**«Tipo de problema (puedes corregirlo)»** para editar sus valores manualmente, "
                "o sube otra imagen con más contexto y vuelve a leer."
            )
            st.button("✖️ Descartar lectura", on_click=_descartar_extraccion)

        # Opción de re-lectura con aclaración si las imágenes siguen cargadas
        if archivos_actuales and extractor.esta_disponible():
            rc1, rc2 = st.columns([3, 1])
            nota_relectura = rc1.text_input(
                "¿Algo se leyó mal? Agrega una corrección o contexto extra y re-lee las imágenes:",
                key="rev_nota_relectura",
            )
            if rc2.button("🔄 Re-leer con corrección", width="stretch"):
                _ejecutar_extraccion_imagenes(
                    extractor,
                    archivos_actuales,
                    nota_relectura,
                    forzar_relectura=True,
                )

        if st.checkbox("Mostrar JSON estructurado (actualizado con tus ediciones)", key="rev_mostrar_json"):
            st.code(
                json.dumps(_construir_extraccion_editada(extraccion), ensure_ascii=False, indent=2),
                language="json",
            )


def _renderizar_modulo_mohr() -> None:
    """Renderiza el módulo completo de Esfuerzos 2D y Falla Estática."""
    st.caption(
        "Cálculos deterministas en NumPy (0 tokens) · Convención de ingeniería: σ > 0 tracción, "
        "τxy > 0 hacia arriba en la cara +x, θ > 0 antihorario."
    )
    _renderizar_mensajes_transicion()
    mohr_activo = bool(st.session_state.get("mohr_analisis_activo", False))

    with st.sidebar:
        st.subheader("📚 Casos clásicos de libro")
        for clave, datos in PRESETS.items():
            st.button(
                datos["nombre"],
                key=f"preset_{clave}",
                width="stretch",
                on_click=_aplicar_preset,
                args=(clave,),
            )

        st.divider()
        st.subheader("🎛️ Sistema de resultados y material")
        unidades = st.radio(
            "Unidades de resultado",
            options=["MPa", "ksi"],
            horizontal=True,
            key="unidades",
            on_change=_al_cambiar_unidades_modulo,
            args=("",),
        )
        st.caption(
            f"Salida en **{unidades}**. Configura el cuadrito del elemento diferencial "
            "(σx, σy, τxy, θ y unidad de entrada) directamente en el editor visual central."
        )

        diseno = _renderizar_panel_diseno_estatico("", unidades)

        st.divider()
        if not mohr_activo:
            st.button(
                "🚀 Calcular / Analizar",
                type="primary",
                width="stretch",
                key="mohr_btn_calc_side",
                on_click=_activar_analisis,
                args=("mohr_analisis_activo",),
            )
        else:
            st.button(
                "🧹 Volver a la guía del módulo",
                width="stretch",
                key="mohr_btn_limpiar_side",
                on_click=_desactivar_analisis,
                args=("mohr_analisis_activo",),
            )

    tab_mod, tab_foto, tab_tutor = st.tabs(_PESTANAS_MODULO)
    resultado: dict[str, Any] | None = None

    with tab_mod:
        with st.container(border=True):
            ce_h1, ce_h2 = st.columns([2.2, 0.9])
            ce_h1.markdown("#### 🧱 Editor visual del elemento diferencial (esfuerzo plano · 0 tokens)")
            u_esf_mohr = ce_h2.selectbox(
                "Unidad de entrada",
                options=UNIDADES_ESFUERZO,
                key="mohr_u_esf",
            )
            pb1, pb2, pb3, pb4 = st.columns(4)
            pb1.button("Uniaxial (σx)", width="stretch", key="mohr_tpl_uniaxial", on_click=_aplicar_plantilla_elemento_mohr, args=("uniaxial",))
            pb2.button("Biaxial (σx, σy)", width="stretch", key="mohr_tpl_biaxial", on_click=_aplicar_plantilla_elemento_mohr, args=("biaxial",))
            pb3.button("Cortante puro (τxy)", width="stretch", key="mohr_tpl_cortante", on_click=_aplicar_plantilla_elemento_mohr, args=("cortante_puro",))
            pb4.button("Reiniciar a 0", width="stretch", key="mohr_tpl_cero", on_click=_aplicar_plantilla_elemento_mohr, args=("cero",))

            col_ed_inp, col_ed_prev = st.columns([1.15, 1.1], gap="large")
            with col_ed_inp:
                sx1, sx_t, sx_c = st.columns([1.5, 0.72, 0.72])
                sigma_x_in = sx1.number_input(f"Esfuerzo cara X · σx ({u_esf_mohr})", step=5.0, format="%.2f", key="sigma_x")
                sx_t.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                sx_t.button("↔ Trac (+)", width="stretch", key="mohr_sx_trac", on_click=_fijar_signo_mohr, args=("sigma_x", 1))
                sx_c.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                sx_c.button("→← Comp (-)", width="stretch", key="mohr_sx_comp", on_click=_fijar_signo_mohr, args=("sigma_x", -1))

                sy1, sy_t, sy_c = st.columns([1.5, 0.72, 0.72])
                sigma_y_in = sy1.number_input(f"Esfuerzo cara Y · σy ({u_esf_mohr})", step=5.0, format="%.2f", key="sigma_y")
                sy_t.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                sy_t.button("↕ Trac (+)", width="stretch", key="mohr_sy_trac", on_click=_fijar_signo_mohr, args=("sigma_y", 1))
                sy_c.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                sy_c.button("↓↑ Comp (-)", width="stretch", key="mohr_sy_comp", on_click=_fijar_signo_mohr, args=("sigma_y", -1))

                tx1, tx_p, tx_n = st.columns([1.5, 0.72, 0.72])
                tau_xy_in = tx1.number_input(f"Cortante · τxy ({u_esf_mohr})", step=5.0, format="%.2f", key="tau_xy")
                tx_p.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                tx_p.button("↑ Cara +x (+)", width="stretch", key="mohr_tau_pos", on_click=_fijar_signo_mohr, args=("tau_xy", 1))
                tx_n.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                tx_n.button("↓ Cara +x (-)", width="stretch", key="mohr_tau_neg", on_click=_fijar_signo_mohr, args=("tau_xy", -1))

                sigma_x = convertir_esfuerzo(float(sigma_x_in), u_esf_mohr, unidades)
                sigma_y = convertir_esfuerzo(float(sigma_y_in), u_esf_mohr, unidades)
                tau_xy = convertir_esfuerzo(float(tau_xy_in), u_esf_mohr, unidades)
                if u_esf_mohr != unidades:
                    st.caption(
                        f"Equivalente canónico en **{unidades}**: σx = `{sigma_x:+.3f}`, σy = `{sigma_y:+.3f}`, τxy = `{tau_xy:+.3f}`"
                    )

                theta_deg = st.slider(
                    "Ángulo del plano a evaluar θ (°)",
                    min_value=-90.0,
                    max_value=90.0,
                    step=0.5,
                    key="theta_deg",
                )

                if mohr_activo:
                    resultado = calcular_mohr_2d(
                        sigma_x=sigma_x,
                        sigma_y=sigma_y,
                        tau_xy=tau_xy,
                        theta_deg=theta_deg,
                        sy=diseno["sy"],
                        unidades=unidades,
                        kt=diseno["kt"],
                        kts=diseno["kts"],
                        syc=diseno["syc"],
                        sut=diseno["sut"],
                        suc=diseno["suc"],
                        tipo_material=diseno["tipo_material"],
                    )
                    pri_ed = resultado["principales"]
                    st.caption("Atajos de orientación rápida:")
                    c_b1, c_b2, c_b3 = st.columns(3)
                    c_b1.button("0° (original)", width="stretch", key="mohr_th_0", on_click=_fijar_theta, args=(0.0,))
                    c_b2.button("θp1 (principal)", width="stretch", key="mohr_th_p1", on_click=_fijar_theta, args=(pri_ed["theta_p1_deg"],))
                    c_b3.button("θs (τ máx.)", width="stretch", key="mohr_th_s", on_click=_fijar_theta, args=(pri_ed["theta_s_deg"],))
                else:
                    st.button(
                        "🚀 Calcular Círculo de Mohr y Factores de Seguridad",
                        type="primary",
                        width="stretch",
                        key="mohr_btn_calc_editor",
                        on_click=_activar_analisis,
                        args=("mohr_analisis_activo",),
                    )

            with col_ed_prev:
                fig_ed_live = crear_esquema_elemento_plano_editable(
                    float(sigma_x_in),
                    float(sigma_y_in),
                    float(tau_xy_in),
                    unidad=u_esf_mohr,
                    theta_deg=float(theta_deg),
                )
                st.plotly_chart(fig_ed_live, width="stretch", theme=None, key="mohr_editor_elemento_live")

        params_export_mohr = {
            "unidades": unidades,
            "mohr_u_esf": u_esf_mohr,
            "sigma_x": float(sigma_x_in),
            "sigma_y": float(sigma_y_in),
            "tau_xy": float(tau_xy_in),
            "theta_deg": float(theta_deg),
            "usar_sy": bool(diseno["usar_sy"]),
            "sy": float(st.session_state["sy"]),
            "material_sel": str(st.session_state["material_sel"]),
            "tipo_material": str(diseno["tipo_material"]),
            "syc": float(st.session_state["syc"]),
            "usar_fragiles": bool(diseno["usar_fragiles"]),
            "sut": float(st.session_state["sut"]),
            "suc": float(st.session_state["suc"]),
            "usar_kt": bool(diseno["usar_kt"]),
            "kt_preset": str(st.session_state["kt_preset"]),
            "kt": float(diseno["kt"]),
            "kts": float(diseno["kts"]),
        }

        if resultado is None:
            _renderizar_guia_introductoria("mohr_2d", "mohr_analisis_activo", "btn_calc_mohr_main")
            _renderizar_exportar_importar_modelo(
                modulo_id="mohr_2d",
                parametros=params_export_mohr,
                nombre_archivo="modelo_mohr_2d.json",
                tutor_prefijo="tutor",
                key_prefix="mohr_json",
            )
        else:
            cir = resultado["circulo"]
            pri = resultado["principales"]
            rot = resultado["plano_rotado"]
            falla = resultado["falla"]
            u = resultado["entradas"]["unidades"]

            st.button(
                "🧹 Volver a la guía del módulo",
                key="btn_limpiar_mohr_main",
                on_click=_desactivar_analisis,
                args=("mohr_analisis_activo",),
            )
            _renderizar_banner_concentradores(resultado)
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("σ₁ (máximo)", f"{pri['sigma_1']:.2f} {u}")
            m2.metric("σ₂ (mínimo)", f"{pri['sigma_2']:.2f} {u}")
            m3.metric(
                "τ_max (plano)",
                f"{pri['tau_max_plano']:.2f} {u}",
                delta=f"τ_abs = {pri['tau_max_abs']:.2f} {u}" if pri["tau_max_abs"] > pri["tau_max_plano"] + 1e-6 else None,
                delta_color="off",
            )
            m4.metric("Ángulo principal θp1", f"{pri['theta_p1_deg']:.2f}°")
            m5.metric("Centro σ_prom", f"{cir['sigma_prom']:.2f} {u}")
            m6.metric("Radio R", f"{cir['radio']:.2f} {u}")

            if falla is not None:
                st.divider()
                _renderizar_indicador_seguridad(falla, u)

            st.divider()
            col_mohr, col_elem = st.columns([3, 2], gap="large")
            with col_mohr:
                fig_mohr = crear_grafico_circulo_mohr(resultado)
                st.plotly_chart(fig_mohr, width="stretch", theme=None)
            with col_elem:
                fig_elem = crear_grafico_elemento_diferencial(resultado)
                st.plotly_chart(fig_elem, width="stretch", theme=None)
                st.markdown(f"**Esfuerzos en el plano rotado (θ = {rot['theta_deg']:+.2f}°)**")
                r1, r2, r3 = st.columns(3)
                r1.metric("σx'", f"{rot['sigma_x_prima']:.2f} {u}")
                r2.metric("σy'", f"{rot['sigma_y_prima']:.2f} {u}")
                r3.metric("τx'y'", f"{rot['tau_xy_prima']:.2f} {u}")

            if falla is not None:
                fig_env = crear_grafico_envolvente_falla(resultado)
                if fig_env is not None:
                    st.plotly_chart(fig_env, width="stretch", theme=None)

            _renderizar_paso_a_paso(resultado)
            _renderizar_exportar_importar_modelo(
                modulo_id="mohr_2d",
                parametros=params_export_mohr,
                nombre_archivo="modelo_mohr_2d.json",
                tutor_prefijo="tutor",
                key_prefix="mohr_json",
            )

    with tab_foto:
        _renderizar_lector_imagen()

    with tab_tutor:
        if resultado is None:
            st.info(
                "Ejecuta primero el cálculo en **Modelador y Cálculo** o elige un **Preset clásico** "
                "para activar el Tutor IA contextual."
            )
        else:
            _renderizar_seccion_tutor_ia(
                resultado=resultado,
                prefijo="tutor",
                firma_actual=_firma_estado(resultado),
                explicar_fn=lambda tutor, datos: tutor.explicar_estado(datos),
                placeholder_chat="Haz una pregunta sobre este estado de esfuerzos (ej. ¿Por qué Tresca es más conservador aquí?)",
            )


def _firma_estado_cilindro(resultado: dict[str, Any]) -> tuple[Any, ...]:
    """Genera una firma hashable de las entradas actuales del recipiente a presión."""
    ent = resultado["entradas"]
    return (
        ent.get("geometria", "cilindro"),
        ent["unidades"],
        ent["modo_teoria"],
        round(float(ent["r_i"]), 6),
        round(float(ent["espesor"]), 6),
        round(float(ent["p_i"]), 6),
        round(float(ent["p_o"]), 6),
        bool(ent["extremos_cerrados"]),
        round(float(ent["carga_axial"]), 6),
        round(float(ent["torque"]), 6),
        None if ent["sy"] is None else round(float(ent["sy"]), 6),
        None if ent.get("syc") is None else round(float(ent["syc"]), 6),
        None if ent.get("sut") is None else round(float(ent["sut"]), 6),
        None if ent.get("suc") is None else round(float(ent["suc"]), 6),
        round(float(ent.get("kt", 1.0)), 6),
        round(float(ent.get("kts", 1.0)), 6),
    )


def _renderizar_paso_a_paso_cilindro(resultado: dict[str, Any]) -> None:
    """Desglosa en LaTeX las ecuaciones del recipiente (cilindro o esfera) con valores."""
    ent = resultado["entradas"]
    cla = resultado["clasificacion"]
    geo = resultado["geometria"]
    crit = resultado["punto_critico"]
    falla_3d = resultado["falla_3d"]
    mohr_2d = resultado["mohr_2d"]
    ent_m = mohr_2d["entradas"]
    pri_m = mohr_2d["principales"]
    falla_mohr = mohr_2d["falla"]

    u = ent["unidades"]
    u_len = ent["unidad_longitud"]
    geometria = ent.get("geometria", "cilindro")
    ri = float(ent["r_i"])
    ro = float(ent["r_o"])
    t = float(ent["espesor"])
    pi = float(ent["p_i"])
    po = float(ent["p_o"])
    r_crit = float(crit["r"])

    titulo_exp = (
        "📐 Paso a paso matemático (Esfera a Presión en LaTeX)"
        if geometria == "esfera"
        else "📐 Paso a paso matemático (Cilindros a Presión en LaTeX)"
    )
    with st.expander(titulo_exp, expanded=False):
        st.markdown("**1. Clasificación geométrica y propiedades de sección**")
        etiqueta_tex = "Pared Gruesa (Lamé)" if cla["teoria_aplicada"] == "pared_gruesa" else "Pared Delgada"
        st.latex(
            rf"\frac{{r_i}}{{t}} = \frac{{{ri:.3f}}}{{{t:.3f}}} = {cla['relacion_r_t']:.2f} "
            rf"\implies \text{{teoría aplicada: }} \text{{{etiqueta_tex}}}"
        )
        if geometria != "esfera":
            st.latex(
                rf"A = \pi (r_o^2 - r_i^2) = \pi ({ro:.3f}^2 - {ri:.3f}^2) = {geo['area_transversal']:.2f}\text{{ {u_len}}}^2, \qquad "
                rf"J = \frac{{\pi}}{{2}}(r_o^4 - r_i^4) = {geo['momento_polar_j']:.2f}\text{{ {u_len}}}^4"
            )

        st.markdown("**2. Esfuerzos por presión**")
        if geometria == "esfera":
            if cla["teoria_aplicada"] == "pared_gruesa":
                c1 = float(geo["lame_c1"])
                c2 = float(geo["lame_c2"])
                st.latex(
                    rf"C_1 = \frac{{p_i r_i^3 - p_o r_o^3}}{{r_o^3 - r_i^3}} = {c1:.3f}\text{{ {u}}}, \qquad "
                    rf"C_2 = \frac{{(p_i - p_o) r_i^3 r_o^3}}{{r_o^3 - r_i^3}} = {c2:.3f}\text{{ {u}}}\cdot\text{{{u_len}}}^3"
                )
                st.latex(
                    rf"\sigma_\theta = \sigma_\phi = C_1 + \frac{{C_2}}{{2\,r_{{\text{{crit}}}}^3}} = {crit['sigma_theta']:.2f}\text{{ {u}}}, \qquad "
                    rf"\sigma_r = C_1 - \frac{{C_2}}{{r_{{\text{{crit}}}}^3}} = {crit['sigma_r']:.2f}\text{{ {u}}}"
                )
            else:
                st.latex(
                    rf"\sigma_\theta = \sigma_\phi = \frac{{(p_i - p_o)\,r_i}}{{2\,t}} = \frac{{({pi:.3f} - {po:.3f})({ri:.3f})}}{{2({t:.3f})}} = {crit['sigma_theta']:.2f}\text{{ {u}}}, \qquad \sigma_r \approx 0\text{{ {u}}}"
                )
        elif cla["teoria_aplicada"] == "pared_gruesa":
            c1 = float(geo["lame_c1"])
            c2 = float(geo["lame_c2"])
            st.latex(
                rf"C_1 = \frac{{p_i r_i^2 - p_o r_o^2}}{{r_o^2 - r_i^2}} = \frac{{{pi:.3f}({ri:.3f}^2) - {po:.3f}({ro:.3f}^2)}}{{{ro:.3f}^2 - {ri:.3f}^2}} = {c1:.3f}\text{{ {u}}}"
            )
            st.latex(
                rf"C_2 = \frac{{(p_i - p_o) r_i^2 r_o^2}}{{r_o^2 - r_i^2}} = {c2:.3f}\text{{ {u}}}\cdot\text{{{u_len}}}^2"
            )
            st.latex(
                rf"\sigma_\theta(r_{{\text{{crit}}}}) = C_1 + \frac{{C_2}}{{r_{{\text{{crit}}}}^2}} = {c1:.3f} + \frac{{{c2:.3f}}}{{{r_crit:.3f}^2}} = {crit['sigma_theta']:.2f}\text{{ {u}}}"
            )
            st.latex(
                rf"\sigma_r(r_{{\text{{crit}}}}) = C_1 - \frac{{C_2}}{{r_{{\text{{crit}}}}^2}} = {c1:.3f} - \frac{{{c2:.3f}}}{{{r_crit:.3f}^2}} = {crit['sigma_r']:.2f}\text{{ {u}}}"
            )
        else:
            st.latex(
                rf"\sigma_\theta = \frac{{(p_i - p_o)\,r_i}}{{t}} = \frac{{({pi:.3f} - {po:.3f})({ri:.3f})}}{{{t:.3f}}} = {crit['sigma_theta']:.2f}\text{{ {u}}}, \qquad \sigma_r \approx 0\text{{ {u}}}"
            )

        if geometria != "esfera":
            st.markdown("**3. Esfuerzo axial y cortante por torsión en el punto crítico**")
            st.latex(
                rf"\sigma_z = \sigma_{{z,\text{{presión}}}} + \sigma_{{z,\text{{axial}}}} = {crit['sigma_z_presion']:.2f} + {_fmt_par(geo['sigma_z_externo'])} = {crit['sigma_z']:.2f}\text{{ {u}}}, \qquad "
                rf"\tau_{{\theta z}} = \frac{{T\, r_{{\text{{crit}}}}}}{{J}} = {crit['tau_theta_z']:.2f}\text{{ {u}}}"
            )

        if ent_m.get("concentrador_activo"):
            st.markdown("**3b. Aplicación de concentradores de esfuerzo ($K_t, K_{ts}$) en el plano crítico**")
            st.latex(
                rf"\sigma_{{1,\text{{plano,eff}}}} = {ent_m['sigma_x']:.2f}\text{{ {u}}}, \quad "
                rf"\sigma_{{2,\text{{plano,eff}}}} = {ent_m['sigma_y']:.2f}\text{{ {u}}}, \quad "
                rf"\tau_{{\text{{eff}}}} = {ent_m['tau_xy']:.2f}\text{{ {u}}}"
            )

        p3d = crit["principales_3d"]
        st.markdown("**4. Esfuerzos principales 3D y equivalentes**")
        st.latex(
            rf"(\sigma_1, \sigma_2, \sigma_3)_{{\text{{3D}}}} = ({p3d[0]:.2f},\; {p3d[1]:.2f},\; {p3d[2]:.2f})\text{{ {u}}}"
        )
        st.latex(
            rf"\sigma'_{{\text{{VM,3D}}}} = \sqrt{{\frac{{(\sigma_1-\sigma_2)^2+(\sigma_2-\sigma_3)^2+(\sigma_3-\sigma_1)^2}}{{2}}}} = {crit['sigma_vm_3d']:.2f}\text{{ {u}}}, \qquad "
            rf"\sigma_{{\text{{Tresca,3D}}}} = \sigma_1 - \sigma_3 = {crit['sigma_tresca_3d']:.2f}\text{{ {u}}}"
        )
        if falla_3d is not None:
            vm = falla_3d["von_mises"]
            tr = falla_3d["tresca"]
            sy_mat = float(falla_3d["sy"])
            if vm["factor_seguridad"] is not None:
                st.latex(
                    rf"n_{{\text{{VM,3D}}}} = \frac{{{sy_mat:.2f}}}{{{vm['esfuerzo_equivalente']:.2f}}} = {vm['factor_seguridad']:.2f}, \qquad "
                    rf"n_{{\text{{Tresca,3D}}}} = \frac{{{sy_mat:.2f}}}{{{tr['esfuerzo_equivalente']:.2f}}} = {tr['factor_seguridad']:.2f}"
                )
        if falla_mohr is not None:
            _renderizar_paso_a_paso_falla_mohr(
                falla_mohr,
                float(pri_m["sigma_1"]),
                float(pri_m["sigma_2"]),
                u,
                titulo="**5. Criterios de falla estática sobre el plano crítico (Mohr 2D)**",
            )


def _al_mover_slider_cilindro() -> None:
    """Marca inspección manual al mover el slider libre de radio en Recipientes."""
    st.session_state["cil_r_eval_auto_crit"] = False


def _renderizar_modulo_cilindros() -> None:
    """Renderiza el módulo completo de Recipientes a Presión (cilindro y esfera)."""
    st.caption(
        "Cálculos deterministas en NumPy (0 tokens) · Selector visual SVG, plano técnico acotado en vivo, "
        "clasificación automática rᵢ/t ≥ 10 vs. Lamé e inspector libre en todo el espesor."
    )
    _renderizar_mensajes_transicion()
    clic_pendiente = st.session_state.pop("cil_pendiente_clic_fig", None)
    if clic_pendiente is not None:
        st.session_state["cil_r_eval"] = float(clic_pendiente)
        st.session_state["cil_r_eval_auto_crit"] = False

    cil_activo = bool(st.session_state.get("cil_analisis_activo", False))

    with st.sidebar:
        st.subheader("📚 Casos clásicos de recipientes")
        for clave, datos in PRESETS_CILINDROS.items():
            st.button(
                datos["nombre"],
                key=f"preset_cil_{clave}",
                width="stretch",
                on_click=_aplicar_preset_cilindro,
                args=(clave,),
            )

        st.divider()
        st.subheader("🎛️ Configuración de cálculo")
        unidades = st.radio(
            "Unidades de esfuerzo/presión",
            options=["MPa", "ksi"],
            horizontal=True,
            key="cil_unidades",
            on_change=_al_cambiar_unidades_modulo,
            args=("cil_",),
        )
        u_len = "mm" if unidades == "MPa" else "in"
        u_ax = "kN" if unidades == "MPa" else "kip"
        u_tq = "N·m" if unidades == "MPa" else "kip·in"

        modo_teoria = st.selectbox(
            "Teoría de cálculo",
            options=["auto", "pared_delgada", "pared_gruesa"],
            format_func=lambda m: {
                "auto": "Automática (rᵢ/t ≥ 10 → delgada)",
                "pared_delgada": "Forzar pared delgada",
                "pared_gruesa": "Forzar pared gruesa (Lamé)",
            }[m],
            key="cil_modo_teoria",
        )

        diseno = _renderizar_panel_diseno_estatico("cil_", unidades)

        st.divider()
        if not cil_activo:
            st.button(
                "🚀 Calcular / Analizar",
                type="primary",
                width="stretch",
                key="cil_btn_calc_side",
                on_click=_activar_analisis,
                args=("cil_analisis_activo",),
            )
        else:
            st.button(
                "🧹 Volver a la guía del módulo",
                width="stretch",
                key="cil_btn_limpiar_side",
                on_click=_desactivar_analisis,
                args=("cil_analisis_activo",),
            )

    tab_mod, tab_foto, tab_tutor = st.tabs(_PESTANAS_MODULO)
    res: dict[str, Any] | None = None

    with tab_mod:
        geometria = st.session_state.get("cil_geometria", "cilindro")
        with st.container(border=True):
            st.markdown("#### 🎨 Selector visual de geometría y plano paramétrico acotado (0 tokens)")
            renderizar_selector_tarjetas_svg(
                TARJETAS_RECIPIENTES,
                valor_actual=geometria,
                key_prefix="cil_card_geo",
                on_select_cb=_seleccionar_geometria_cilindro,
            )

            col_inp, col_plano = st.columns([1.15, 1.25], gap="large")
            with col_inp:
                c_ri_v, c_ri_u = st.columns([1.6, 0.95])
                u_ri_in = c_ri_u.selectbox("Unidad rᵢ", options=UNIDADES_LONGITUD, key="cil_u_ri")
                r_i_in = c_ri_v.number_input(
                    f"Radio interno rᵢ ({u_ri_in})",
                    min_value=0.0001,
                    step=5.0 if u_ri_in == "mm" else 0.25,
                    format="%.4f" if u_ri_in in ("m", "ft") else "%.3f",
                    key="cil_ri",
                )
                c_t_v, c_t_u = st.columns([1.6, 0.95])
                u_t_in = c_t_u.selectbox("Unidad t", options=UNIDADES_LONGITUD, key="cil_u_t")
                t_in = c_t_v.number_input(
                    f"Espesor pared t ({u_t_in})",
                    min_value=0.0001,
                    step=0.5 if u_t_in == "mm" else 0.05,
                    format="%.4f" if u_t_in in ("m", "ft") else "%.3f",
                    key="cil_espesor",
                )
                r_i = convertir_longitud(float(r_i_in), u_ri_in, u_len)
                espesor = convertir_longitud(float(t_in), u_t_in, u_len)
                st.caption(
                    f"Equivalente canónico: **rᵢ = {r_i:.3f} {u_len}**, **t = {espesor:.3f} {u_len}**, "
                    f"**rₒ = {r_i + espesor:.3f} {u_len}** · `rᵢ/t = {r_i / espesor:.2f}`"
                )

                c_p1, c_p2, c_pu = st.columns([1.15, 1.15, 0.95])
                u_p_in = c_pu.selectbox("Unidad p", options=UNIDADES_ESFUERZO, key="cil_u_p")
                p_i_in = c_p1.number_input(f"Presión interna pᵢ ({u_p_in})", min_value=0.0, step=1.0, format="%.3f", key="cil_pi")
                p_o_in = c_p2.number_input(f"Presión externa pₒ ({u_p_in})", min_value=0.0, step=1.0, format="%.3f", key="cil_po")
                p_i = convertir_esfuerzo(float(p_i_in), u_p_in, unidades)
                p_o = convertir_esfuerzo(float(p_o_in), u_p_in, unidades)

                if geometria == "cilindro":
                    extremos_cerrados = st.checkbox("Extremos cerrados (incluye σz por presión)", key="cil_cerrados")
                    c_f_v, c_f_u = st.columns([1.6, 0.95])
                    u_f_in = c_f_u.selectbox("Unidad F", options=UNIDADES_FUERZA, key="cil_u_f")
                    carga_axial_in = c_f_v.number_input(f"Carga axial F ({u_f_in})", step=10.0, format="%.2f", key="cil_axial")
                    carga_axial = convertir_fuerza(float(carga_axial_in), u_f_in, u_ax)

                    c_tq_v, c_tq_u = st.columns([1.6, 0.95])
                    u_tq_in = c_tq_u.selectbox("Unidad T", options=UNIDADES_MOMENTO, key="cil_u_tq")
                    torque_in = c_tq_v.number_input(f"Torque T ({u_tq_in})", step=100.0, format="%.2f", key="cil_torque")
                    torque = convertir_momento(float(torque_in), u_tq_in, u_tq)
                else:
                    extremos_cerrados = True
                    u_f_in = str(st.session_state.get("cil_u_f", u_ax))
                    u_tq_in = str(st.session_state.get("cil_u_tq", u_tq))
                    carga_axial_in = 0.0
                    torque_in = 0.0
                    carga_axial = 0.0
                    torque = 0.0
                    st.caption("En esfera aplican únicamente presiones internas/externas (σ_θ = σ_φ).")

            if cil_activo:
                res = calcular_cilindro_presion(
                    r_i=r_i,
                    espesor=espesor,
                    p_i=p_i,
                    p_o=p_o,
                    extremos_cerrados=extremos_cerrados,
                    carga_axial=carga_axial,
                    torque=torque,
                    modo_teoria=modo_teoria,
                    sy=diseno["sy"],
                    unidades=unidades,
                    geometria=geometria,
                    syc=diseno["syc"],
                    sut=diseno["sut"],
                    suc=diseno["suc"],
                    tipo_material=diseno["tipo_material"],
                    kt=diseno["kt"],
                    kts=diseno["kts"],
                )
                crit_pre = res["punto_critico"]
                if st.session_state.get("cil_r_eval_auto_crit", True):
                    st.session_state["cil_r_eval"] = float(crit_pre["r"])
                else:
                    r_act = float(st.session_state.get("cil_r_eval", crit_pre["r"]))
                    st.session_state["cil_r_eval"] = float(min(max(r_act, r_i), r_i + espesor))

            with col_plano:
                if res is None:
                    fig_plano = crear_esquema_recipiente_acotado(
                        geometria=geometria,
                        r_i=float(r_i),
                        espesor=float(espesor),
                        p_i=float(p_i),
                        p_o=float(p_o),
                        u_len=u_len,
                        u_esf=unidades,
                        carga_axial=float(carga_axial),
                        torque=float(torque),
                    )
                    st.plotly_chart(fig_plano, width="stretch", theme=None, key="cil_esquema_wait")
                else:
                    fig_plano = crear_esquema_recipiente_acotado(
                        geometria=geometria,
                        r_i=float(r_i),
                        espesor=float(espesor),
                        p_i=float(p_i),
                        p_o=float(p_o),
                        u_len=u_len,
                        u_esf=unidades,
                        r_crit=float(res["punto_critico"]["r"]),
                        r_eval=float(st.session_state["cil_r_eval"]),
                        carga_axial=float(carga_axial),
                        torque=float(torque),
                    )
                    ev_cil = st.plotly_chart(
                        fig_plano,
                        width="stretch",
                        theme=None,
                        key="cil_esquema_live",
                        on_select="rerun",
                        selection_mode="points",
                    )
                    pts_sel = (ev_cil or {}).get("selection", {}).get("points", [])
                    for pt_c in pts_sel:
                        cd = pt_c.get("customdata")
                        if cd and len(cd) >= 1:
                            r_clic = round(float(cd[0]), 6)
                            if st.session_state.get("cil_ultimo_clic_fig") != r_clic:
                                st.session_state["cil_ultimo_clic_fig"] = r_clic
                                st.session_state["cil_pendiente_clic_fig"] = float(cd[0])
                                st.rerun()
                            break

        params_export_cil = {
            "cil_geometria": geometria,
            "cil_unidades": unidades,
            "cil_u_ri": u_ri_in,
            "cil_u_t": u_t_in,
            "cil_u_p": u_p_in,
            "cil_u_f": u_f_in,
            "cil_u_tq": u_tq_in,
            "cil_modo_teoria": modo_teoria,
            "cil_ri": float(r_i_in),
            "cil_espesor": float(t_in),
            "cil_pi": float(p_i_in),
            "cil_po": float(p_o_in),
            "cil_cerrados": bool(extremos_cerrados),
            "cil_axial": float(carga_axial_in),
            "cil_torque": float(torque_in),
            "cil_usar_sy": bool(diseno["usar_sy"]),
            "cil_sy": float(st.session_state["cil_sy"]),
            "cil_material_sel": str(st.session_state["cil_material_sel"]),
            "cil_tipo_material": str(diseno["tipo_material"]),
            "cil_syc": float(st.session_state["cil_syc"]),
            "cil_usar_fragiles": bool(diseno["usar_fragiles"]),
            "cil_sut": float(st.session_state["cil_sut"]),
            "cil_suc": float(st.session_state["cil_suc"]),
            "cil_usar_kt": bool(diseno["usar_kt"]),
            "cil_kt_preset": str(st.session_state["cil_kt_preset"]),
            "cil_kt": float(diseno["kt"]),
            "cil_kts": float(diseno["kts"]),
        }

        if res is None:
            _renderizar_guia_introductoria("recipiente_presion", "cil_analisis_activo", "btn_calc_cil_main")
            _renderizar_exportar_importar_modelo(
                modulo_id="recipiente_presion",
                parametros=params_export_cil,
                nombre_archivo=f"modelo_{geometria}_presion.json",
                tutor_prefijo="cil_tutor",
                key_prefix="cil_json",
            )
        else:
            cla = res["clasificacion"]
            crit = res["punto_critico"]
            u = res["entradas"]["unidades"]
            u_len = res["entradas"]["unidad_longitud"]

            st.button(
                "🧹 Volver a la guía del módulo",
                key="btn_limpiar_cil_main",
                on_click=_desactivar_analisis,
                args=("cil_analisis_activo",),
            )
            for aviso in cla["advertencias"]:
                st.warning(f"⚠️ {aviso}")

            # Inspector libre en todo el espesor [r_i, r_o]
            with st.container(border=True):
                st.markdown(f"#### 🔍 Inspector libre en el espesor ($r \\in [{r_i:.2f},\\, {r_i + espesor:.2f}]\\text{{ {u_len}}}$)")
                b_c1, b_c2, b_c3, b_c4 = st.columns(4)
                b_c1.button(
                    f"⭐ Crítico ({crit['r']:.2f})",
                    width="stretch",
                    key="cil_btn_rcrit",
                    on_click=_fijar_radio_cilindro,
                    args=(float(crit["r"]), True),
                )
                b_c2.button(
                    f"Pared interna ({r_i:.2f})",
                    width="stretch",
                    key="cil_btn_ri",
                    on_click=_fijar_radio_cilindro,
                    args=(float(r_i), False),
                )
                r_medio = float(r_i + 0.5 * espesor)
                b_c3.button(
                    f"Radio medio ({r_medio:.2f})",
                    width="stretch",
                    key="cil_btn_rmid",
                    on_click=_fijar_radio_cilindro,
                    args=(r_medio, False),
                )
                b_c4.button(
                    f"Pared externa ({r_i + espesor:.2f})",
                    width="stretch",
                    key="cil_btn_ro",
                    on_click=_fijar_radio_cilindro,
                    args=(float(r_i + espesor), False),
                )
                r_eval_val = st.slider(
                    f"Radio de evaluación r ({u_len}) · o haz clic sobre los puntos grises del espesor en el plano superior",
                    min_value=float(r_i),
                    max_value=float(r_i + espesor),
                    step=max(0.001, round(float(espesor) / 100.0, 4)),
                    key="cil_r_eval",
                    on_change=_al_mover_slider_cilindro,
                )

            eval_r = evaluar_radio_recipiente(res, float(r_eval_val))
            pt_eval = eval_r["punto"]
            mohr = eval_r["mohr_2d"]
            falla_mohr = mohr["falla"]
            falla_3d = eval_r["falla_3d"]

            etiqueta_teoria = "Pared gruesa (Lamé)" if cla["teoria_aplicada"] == "pared_gruesa" else "Pared delgada"
            etiqueta_geom = "Esfera" if geometria == "esfera" else "Cilindro"
            estado_crit_txt = (
                f"⭐ **Punto crítico sugerido** (`r = {crit['r']:.3f} {u_len}`)"
                if eval_r["es_critico"]
                else f"🔎 **Punto arbitrario** (`r = {eval_r['r']:.3f} {u_len}`, crítico sugerido en `r = {crit['r']:.3f} {u_len}`)"
            )
            st.info(
                f"**Recipiente:** {etiqueta_geom} · **Teoría:** {etiqueta_teoria} (`rᵢ/t = {cla['relacion_r_t']:.2f}`) · "
                f"{estado_crit_txt} · **Plano enviado a Mohr 2D:** {crit['etiqueta_plano_mohr']}."
            )
            _renderizar_banner_concentradores(mohr)

            if geometria == "esfera":
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("σ_θ = σ_φ (en r)", f"{pt_eval['sigma_theta']:.2f} {u}")
                m2.metric("σ_r (en r)", f"{pt_eval['sigma_r']:.2f} {u}")
                m3.metric("σ'_VM (3D)", f"{pt_eval['sigma_vm_3d']:.2f} {u}")
                m4.metric("σ_Tresca (3D)", f"{pt_eval['sigma_tresca_3d']:.2f} {u}")
            else:
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("σ_θ (en r)", f"{pt_eval['sigma_theta']:.2f} {u}")
                m2.metric("σ_r (en r)", f"{pt_eval['sigma_r']:.2f} {u}")
                m3.metric("σ_z (en r)", f"{pt_eval['sigma_z']:.2f} {u}")
                m4.metric("τ_θz (en r)", f"{pt_eval['tau_theta_z']:.2f} {u}")
                m5.metric("σ'_VM (3D)", f"{pt_eval['sigma_vm_3d']:.2f} {u}")
                m6.metric("σ_Tresca (3D)", f"{pt_eval['sigma_tresca_3d']:.2f} {u}")

            if falla_mohr is not None:
                st.divider()
                _renderizar_indicador_seguridad(falla_mohr, u)
                if falla_3d is not None:
                    st.caption(
                        f"Evaluación triaxial 3D exacta en r = {eval_r['r']:.3f} {u_len} (incluyendo σ_r): "
                        f"n_VM,3D = {_fmt_fs(falla_3d['von_mises']['factor_seguridad'])} · "
                        f"n_Tresca,3D = {_fmt_fs(falla_3d['tresca']['factor_seguridad'])}."
                    )

            st.divider()
            col_rad, col_mohr_cil = st.columns(2, gap="large")
            with col_rad:
                st.plotly_chart(crear_grafico_distribucion_cilindro(res), width="stretch", theme=None)
            with col_mohr_cil:
                st.plotly_chart(crear_grafico_circulo_mohr(mohr), width="stretch", theme=None)

            if falla_mohr is not None:
                fig_env = crear_grafico_envolvente_falla(mohr)
                if fig_env is not None:
                    st.plotly_chart(fig_env, width="stretch", theme=None)

            st.button(
                f"📤 Explorar punto r = {eval_r['r']:.2f} {u_len} en módulo Mohr 2D",
                width="stretch",
                on_click=_enviar_punto_a_mohr,
                args=(mohr, f"{etiqueta_geom} r={eval_r['r']:.2f} {u_len}"),
            )

            _renderizar_paso_a_paso_cilindro(res)
            _renderizar_exportar_importar_modelo(
                modulo_id="recipiente_presion",
                parametros=params_export_cil,
                nombre_archivo=f"modelo_{geometria}_presion.json",
                tutor_prefijo="cil_tutor",
                key_prefix="cil_json",
            )

    with tab_foto:
        _renderizar_lector_imagen()

    with tab_tutor:
        if res is None:
            st.info(
                "Ejecuta primero el cálculo en **Modelador y Cálculo** o elige un **Preset clásico** "
                "para activar el Tutor IA contextual."
            )
        else:
            _renderizar_seccion_tutor_ia(
                resultado=res,
                prefijo="cil_tutor",
                firma_actual=_firma_estado_cilindro(res),
                explicar_fn=lambda tutor, datos: tutor.explicar_cilindro(datos),
                placeholder_chat="Pregunta al Tutor IA sobre este recipiente (ej. ¿Por qué el punto crítico está en rᵢ o rₒ?)",
            )


def _renderizar_seccion_tutor_ia(
    resultado: dict[str, Any],
    prefijo: str,
    firma_actual: tuple[Any, ...],
    explicar_fn: Any,
    placeholder_chat: str,
) -> None:
    """Renderiza el botón de explicación pedagógica y el mini-chat contextual."""
    st.subheader("🤖 Tutor IA de Mecánica de Materiales")
    st.caption(
        f"Modelo `{MODELO_POR_DEFECTO}` · Regla de oro: Python calcula de forma determinista y el Tutor IA "
        "interpreta los signos, la física del problema y los criterios de falla."
    )

    tutor = TutorIA(api_key=_obtener_api_key_sesion())
    if not tutor.esta_disponible():
        st.warning(
            "No hay una `GEMINI_API_KEY` configurada todavía. Puedes pegarla en la barra lateral "
            "(«🔑 API Key Gemini (opcional)»), configurarla en *Settings → Secrets* de Streamlit Cloud "
            "o agregarla en `ing-tutor-app/.env`. Todos los cálculos, gráficos y ecuaciones LaTeX "
            "funcionan sin IA (0 tokens)."
        )
        st.button("✨ Explicar con Tutor IA", disabled=True, width="stretch", key=f"{prefijo}_btn_disabled")
        return

    col_explicar, col_limpiar = st.columns([2, 1])
    with col_explicar:
        solicitar_explicacion = st.button(
            "✨ Explicar con Tutor IA",
            type="primary",
            width="stretch",
            key=f"{prefijo}_btn_explicar",
        )
    with col_limpiar:
        st.button(
            "🧹 Limpiar conversación",
            width="stretch",
            key=f"{prefijo}_btn_limpiar",
            on_click=_limpiar_tutor,
            args=(prefijo,),
        )

    if solicitar_explicacion:
        with st.spinner("Consultando al profesor tutor..."):
            try:
                explicacion = explicar_fn(tutor, resultado)
            except TutorIAError as exc:
                st.error(str(exc))
            else:
                st.session_state[f"{prefijo}_explicacion"] = explicacion
                st.session_state[f"{prefijo}_explicacion_firma"] = firma_actual

    explicacion_guardada = st.session_state.get(f"{prefijo}_explicacion")
    if explicacion_guardada:
        if st.session_state.get(f"{prefijo}_explicacion_firma") != firma_actual:
            st.caption(
                "ℹ️ Los parámetros del ejercicio cambiaron desde esta explicación; "
                "pulsa «Explicar con Tutor IA» para actualizarla."
            )
        with st.container(border=True):
            st.markdown(explicacion_guardada)

    st.markdown("#### 💬 Mini-chat contextual sobre el ejercicio actual")
    historial: list[dict[str, str]] = st.session_state[f"{prefijo}_chat_historial"]
    for mensaje in historial:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])

    pregunta = st.chat_input(placeholder_chat, key=f"{prefijo}_chat_input")
    if pregunta:
        with st.chat_message("user"):
            st.markdown(pregunta)
        with st.chat_message("assistant"):
            with st.spinner("Pensando respuesta pedagógica..."):
                try:
                    respuesta = tutor.responder_pregunta(
                        resultado,
                        pregunta,
                        historial=historial,
                    )
                except (TutorIAError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    st.markdown(respuesta)
                    historial.append({"role": "user", "content": pregunta})
                    historial.append({"role": "assistant", "content": respuesta})


def _firma_estado_viga(resultado: dict[str, Any]) -> tuple[Any, ...]:
    """Genera una firma hashable de la configuración actual de viga/eje."""
    ent = resultado["entradas"]
    ent_m = resultado["mohr_2d"]["entradas"]
    return (
        ent["unidades"],
        round(float(ent["longitud"]), 6),
        json.dumps(ent["apoyos"], sort_keys=True),
        json.dumps(ent["cargas"], sort_keys=True),
        json.dumps(ent["seccion"], sort_keys=True),
        None if ent["sy"] is None else round(float(ent["sy"]), 6),
        None if ent.get("syc") is None else round(float(ent["syc"]), 6),
        None if ent.get("sut") is None else round(float(ent["sut"]), 6),
        None if ent.get("suc") is None else round(float(ent["suc"]), 6),
        round(float(ent_m.get("kt", 1.0)), 6),
        round(float(ent_m.get("kts", 1.0)), 6),
    )


def _renderizar_paso_a_paso_viga(resultado: dict[str, Any]) -> None:
    """Desglosa en LaTeX las ecuaciones de singularidad (Macaulay), sección y punto crítico."""
    ent = resultado["entradas"]
    sec = resultado["seccion_calculada"]
    ec = resultado["ecuaciones_latex"]
    crit = resultado["punto_critico"]
    mohr = resultado["mohr_2d"]
    ent_m = mohr["entradas"]
    pri_m = mohr["principales"]
    falla = mohr["falla"]

    u = ent["unidades"]
    u_len_v = ent["unidad_longitud_viga"]
    u_len_s = ent["unidad_longitud_seccion"]

    with st.expander("📐 Ecuaciones de Singularidad (Macaulay) y Paso a Paso en LaTeX", expanded=False):
        st.markdown("**1. Propiedades de la sección transversal**")
        st.latex(
            rf"A = {sec['area']:.2f}\text{{ {u_len_s}}}^2, \qquad "
            rf"I = {sec['inercia']:.2f}\text{{ {u_len_s}}}^4, \qquad "
            rf"c = {sec['c']:.2f}\text{{ {u_len_s}}}"
            + (rf", \qquad J = {sec['j_polar']:.2f}\text{{ {u_len_s}}}^4" if sec["j_polar"] is not None else "")
        )
        if sec["tipo"] == "perfil_t":
            st.latex(
                rf"\bar{{y}} = {sec['y_bar']:.2f}\text{{ {u_len_s}}}, \qquad "
                rf"y_{{\text{{sup}}}} = {sec['y_sup']:+.2f}\text{{ {u_len_s}}}, \qquad "
                rf"y_{{\text{{inf}}}} = {sec['y_inf']:+.2f}\text{{ {u_len_s}}}"
            )

        st.markdown("**2. Ecuaciones de singularidad (funciones de Macaulay)**")
        st.latex(ec["V"])
        st.latex(ec["M"])
        if resultado["extremos_diagramas"]["n_max_abs"] > 1e-9:
            st.latex(ec["N"])
        if resultado["extremos_diagramas"]["t_max_abs"] > 1e-9:
            st.latex(ec["T"])

        st.markdown(
            f"**3. Esfuerzos combinados en el punto crítico ($x = {crit['x']:.3f}\\text{{ {u_len_v}}}$, "
            f"$y = {crit['y']:.2f}\\text{{ {u_len_s}}}$)**"
        )
        st.latex(
            rf"\sigma_x = \sigma_{{\text{{axial}}}} - \frac{{M\, y}}{{I}} = {crit['sigma_axial']:.2f} + {_fmt_par(crit['sigma_flexion'])} = {crit['sigma_x']:.2f}\text{{ {u}}}, \qquad "
            rf"\tau_{{xy}} = {crit['tau_xy']:.2f}\text{{ {u}}}"
        )
        if ent_m.get("concentrador_activo"):
            st.latex(
                rf"\sigma_{{x,\text{{eff}}}} = K_t\,\sigma_x = {ent_m['kt']:.2f}\cdot{_fmt_par(crit['sigma_x'])} = {ent_m['sigma_x']:.2f}\text{{ {u}}}, \qquad "
                rf"\tau_{{xy,\text{{eff}}}} = K_{{ts}}\,\tau_{{xy}} = {ent_m['kts']:.2f}\cdot{_fmt_par(crit['tau_xy'])} = {ent_m['tau_xy']:.2f}\text{{ {u}}}"
            )
        st.latex(
            rf"\sigma'_{{\text{{VM}}}} = \sqrt{{\sigma_x^2 + 3\tau_{{xy}}^2}} = {crit['sigma_vm']:.2f}\text{{ {u}}}, \qquad "
            rf"\sigma_{{\text{{Tresca}}}} = \sqrt{{\sigma_x^2 + 4\tau_{{xy}}^2}} = {crit['sigma_tresca']:.2f}\text{{ {u}}}"
        )
        if falla is not None:
            _renderizar_paso_a_paso_falla_mohr(
                falla,
                float(pri_m["sigma_1"]),
                float(pri_m["sigma_2"]),
                u,
                titulo="**4. Criterios de falla estática (Mohr 2D)**",
            )


def _construir_cargas_desde_df(df_editado: pd.DataFrame, longitud: float) -> tuple[list[dict[str, Any]], list[str]]:
    """Convierte el DataFrame del editor interactivo en cargas limpias para `core/vigas.py`."""
    cargas_limpias: list[dict[str, Any]] = []
    avisos_tabla: list[str] = []

    for idx, fila in df_editado.iterrows():
        tipo_raw = fila.get("tipo")
        if tipo_raw is None or (isinstance(tipo_raw, float) and np.isnan(tipo_raw)) or not str(tipo_raw).strip():
            continue
        tipo = str(tipo_raw).strip().lower()
        val_raw = fila.get("valor")
        x_ini_raw = fila.get("x_inicio")
        if pd.isna(val_raw) or pd.isna(x_ini_raw):
            avisos_tabla.append(f"Fila {idx + 1} ignorada temporalmente: falta 'valor' o 'x_inicio'.")
            continue

        valor = float(val_raw)
        x_ini = float(x_ini_raw)
        if x_ini < 0.0 or x_ini > longitud:
            avisos_tabla.append(f"Fila {idx + 1}: x_inicio ({x_ini:g}) está fuera de [0, {longitud:g}].")
            continue

        if tipo == "distribuida":
            x_fin_raw = fila.get("x_fin")
            if pd.isna(x_fin_raw):
                avisos_tabla.append(f"Fila {idx + 1} ('distribuida'): ingresa 'x_fin' > 'x_inicio'.")
                continue
            x_fin = float(x_fin_raw)
            if x_fin <= x_ini or x_fin > longitud:
                avisos_tabla.append(
                    f"Fila {idx + 1} ('distribuida'): debe cumplirse {x_ini:g} < x_fin ({x_fin:g}) ≤ {longitud:g}."
                )
                continue
            val_fin_raw = fila.get("valor_fin")
            val_fin = valor if pd.isna(val_fin_raw) else float(val_fin_raw)
            cargas_limpias.append(
                {
                    "tipo": "distribuida",
                    "valor": valor,
                    "valor_fin": val_fin,
                    "x_inicio": x_ini,
                    "x_fin": x_fin,
                }
            )
        else:
            cargas_limpias.append({"tipo": tipo, "valor": valor, "x": x_ini})

    return cargas_limpias, avisos_tabla


def _renderizar_modulo_vigas() -> None:
    """Renderiza el módulo de Vigas, Ejes y Constructor Visual Híbrido con Macaulay."""
    st.caption(
        "Cálculos deterministas en NumPy (0 tokens) · Selector visual de sección, constructor fácil de cargas, "
        "ecuaciones de Macaulay, punto crítico y Mohr 2D."
    )
    _renderizar_mensajes_transicion()
    vig_activo = bool(st.session_state.get("vig_analisis_activo", False))

    with st.sidebar:
        st.subheader("📚 Casos clásicos de vigas y ejes")
        for clave, datos in PRESETS_VIGAS.items():
            st.button(
                datos["nombre"],
                key=f"preset_vig_{clave}",
                width="stretch",
                on_click=_aplicar_preset_viga,
                args=(clave,),
            )

        st.divider()
        st.subheader("🎛️ Unidades de resultado")
        unidades = st.radio(
            "Sistema de esfuerzo",
            options=["MPa", "ksi"],
            horizontal=True,
            key="vig_unidades",
            on_change=_al_cambiar_unidades_modulo,
            args=("vig_",),
        )
        u_len_v = "m" if unidades == "MPa" else "ft"
        u_len_s = "mm" if unidades == "MPa" else "in"
        u_f = "kN" if unidades == "MPa" else "kip"
        u_dist = "kN/m" if unidades == "MPa" else "kip/ft"
        u_m = "kN·m" if unidades == "MPa" else "kip·ft"
        st.caption(
            f"Salida canónica: **{unidades}** (L en `{u_len_v}`, sección en `{u_len_s}`, F en `{u_f}`, M/T en `{u_m}`). "
            "Configura longitud, apoyos, sección, cargas y poleas en el modelador central."
        )

        diseno = _renderizar_panel_diseno_estatico("vig_", unidades)

        st.divider()
        if not vig_activo:
            st.button(
                "🚀 Calcular / Analizar",
                type="primary",
                width="stretch",
                key="vig_btn_calc_side",
                on_click=_activar_analisis,
                args=("vig_analisis_activo",),
            )
        else:
            st.button(
                "🧹 Volver a la guía del módulo",
                width="stretch",
                key="vig_btn_limpiar_side",
                on_click=_desactivar_analisis,
                args=("vig_analisis_activo",),
            )

    def _renderizar_constructor_cargas_viga(longitud_canon: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        with st.container(border=True):
            st.markdown("#### Paso 3 · Cargas estructurales, torques y poleas / engranes (0 tokens)")
            st.markdown("**A) Cargas sobre la viga / eje**")
            st.caption(
                f"Signos: puntual/distribuida negativa ↓, momento positivo antihorario, axial positiva +x, torque en {u_m}."
            )
            q1, q2, q2u, q3, q3u, q4 = st.columns([1.15, 0.95, 0.8, 0.95, 0.75, 0.9])
            q_tipo = q1.selectbox(
                "Tipo",
                options=["puntual", "distribuida", "momento", "axial", "torque"],
                format_func=lambda t: {
                    "puntual": "Puntual ↓/↑",
                    "distribuida": "Distribuida w",
                    "momento": "Momento ↺",
                    "axial": "Axial →",
                    "torque": "Torque ⟳",
                }[t],
                key="vig_q_tipo",
            )
            if q_tipo == "distribuida":
                u_val_in = q2u.selectbox("Unidad w", options=UNIDADES_CARGA_DIST, key="vig_q_u_dist")
                etq_val_q = f"w₁ ({u_val_in})"
            elif q_tipo in ("momento", "torque"):
                u_val_in = q2u.selectbox("Unidad M/T", options=UNIDADES_MOMENTO, key="vig_q_u_mom")
                etq_val_q = f"Valor ({u_val_in})"
            else:
                u_val_in = q2u.selectbox("Unidad F", options=UNIDADES_FUERZA, key="vig_q_u_val")
                etq_val_q = f"Valor ({u_val_in})"
            q2.number_input(etq_val_q, step=1.0, format="%.2f", key="vig_q_valor")
            u_xq_in = q3u.selectbox("Unidad x", options=UNIDADES_LONGITUD, key="vig_q_u_x")
            q3.number_input(f"Posición x ({u_xq_in})", min_value=0.0, step=0.25, format="%.3f", key="vig_q_x")
            q4.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
            q4.button(
                "➕ Agregar",
                width="stretch",
                key="vig_btn_add_carga",
                on_click=_agregar_carga_rapida_viga,
                args=(float(longitud_canon),),
            )
            if q_tipo == "distribuida":
                qd1, qd2 = st.columns(2)
                qd1.number_input(f"w₂ final ({u_val_in})", step=1.0, format="%.2f", key="vig_q_valor_fin")
                qd2.number_input(f"x_fin ({u_xq_in})", min_value=0.0, step=0.25, format="%.3f", key="vig_q_x_fin")

            lista_actual = st.session_state.get("vig_cargas_borrador") or st.session_state.get("vig_cargas_tabla") or []
            for idx_c, cg in enumerate(lista_actual):
                col_txt, col_del = st.columns([5, 0.7])
                if cg.get("tipo") == "distribuida":
                    desc = (
                        f"**#{idx_c + 1} Distribuida:** w₁={float(cg['valor']):+.2f} → w₂={float(cg.get('valor_fin') or cg['valor']):+.2f} {u_dist} "
                        f"en `[{float(cg['x_inicio']):.2f}, {float(cg['x_fin']):.2f}] {u_len_v}`"
                    )
                else:
                    u_c = u_m if cg.get("tipo") in ("momento", "torque") else u_f
                    pos_c = float(cg.get("x_inicio", cg.get("x", 0.0)))
                    desc = f"**#{idx_c + 1} {str(cg.get('tipo', '')).capitalize()}:** {float(cg['valor']):+.2f} {u_c} en `x = {pos_c:.2f} {u_len_v}`"
                col_txt.markdown(desc)
                col_del.button(
                    "🗑️",
                    key=f"vig_del_cg_{idx_c}",
                    on_click=_eliminar_carga_viga,
                    args=(idx_c,),
                    help="Eliminar esta carga",
                )

            df_base = pd.DataFrame(
                st.session_state["vig_cargas_tabla"],
                columns=["tipo", "valor", "valor_fin", "x_inicio", "x_fin"],
            )
            with st.expander("📋 Tabla avanzada de cargas (edición masiva en unidades canónicas)", expanded=False):
                df_editado = st.data_editor(
                    df_base,
                    num_rows="dynamic",
                    width="stretch",
                    key=f"vig_cargas_editor_{st.session_state['vig_editor_version']}",
                    column_config={
                        "tipo": st.column_config.SelectboxColumn(
                            "Tipo de carga",
                            options=["puntual", "distribuida", "momento", "axial", "torque"],
                            required=True,
                        ),
                        "valor": st.column_config.NumberColumn(f"Valor / w₁ ({u_f}, {u_dist}, {u_m})", format="%.2f"),
                        "valor_fin": st.column_config.NumberColumn("w₂ fin (solo dist.)", format="%.2f"),
                        "x_inicio": st.column_config.NumberColumn(f"x / x_inicio ({u_len_v})", min_value=0.0, format="%.3f"),
                        "x_fin": st.column_config.NumberColumn(f"x_fin dist. ({u_len_v})", min_value=0.0, format="%.3f"),
                    },
                )
            cargas_limpias_loc, avisos_tabla = _construir_cargas_desde_df(df_editado, float(longitud_canon))
            for av_t in avisos_tabla:
                st.warning(f"⚠️ {av_t}")
            cargas_export_loc = [
                {
                    "tipo": str(cg.get("tipo", "puntual")),
                    "valor": float(cg.get("valor", 0.0)),
                    "valor_fin": cg.get("valor_fin"),
                    "x_inicio": float(cg.get("x_inicio", cg.get("x", 0.0))),
                    "x_fin": float(cg.get("x_fin", cg.get("x", 0.0))),
                }
                for cg in cargas_limpias_loc
            ]
            st.session_state["vig_cargas_borrador"] = cargas_export_loc

            st.divider()
            st.markdown("**B) Poleas y engranes montados sobre el eje (opcional)**")
            st.caption(
                "Convierte automáticamente tensiones de correa ($T_1, T_2$) o fuerza de engrane ($F_t, \\phi$) "
                "en carga transversal de flexión y par torsor aplicados en $x$."
            )
            p1, p2, p3, p3u, p4, p4u = st.columns([1.0, 1.1, 0.85, 0.72, 0.85, 0.72])
            p1.text_input("Etiqueta", key="vig_pol_etq")
            pol_modo = p2.selectbox(
                "Elemento",
                options=["correa", "engrane"],
                format_func=lambda m: "Polea (correa T₁,T₂)" if m == "correa" else "Engrane (Fₜ, φ)",
                key="vig_pol_modo",
            )
            u_xp_in = p3u.selectbox("Unidad x", options=UNIDADES_LONGITUD, key="vig_pol_u_x")
            p3.number_input(f"Posición x ({u_xp_in})", min_value=0.0, step=0.1, format="%.3f", key="vig_pol_x")
            u_dp_in = p4u.selectbox("Unidad Ø", options=UNIDADES_LONGITUD, key="vig_pol_u_d")
            p4.number_input(f"Diámetro Ø ({u_dp_in})", min_value=0.001, step=10.0 if u_dp_in == "mm" else 0.5, format="%.2f", key="vig_pol_diam")

            pf1, pf2, pfu, pd_c, ps_c, pbtn = st.columns([0.9, 0.9, 0.78, 0.85, 0.95, 0.92])
            u_fp_in = pfu.selectbox("Unidad F", options=UNIDADES_FUERZA, key="vig_pol_u_f")
            if pol_modo == "correa":
                pf1.number_input(f"T₁ ({u_fp_in})", min_value=0.0, step=0.5, format="%.2f", key="vig_pol_t1")
                pf2.number_input(f"T₂ ({u_fp_in})", min_value=0.0, step=0.5, format="%.2f", key="vig_pol_t2")
            else:
                pf1.number_input(f"Fₜ ({u_fp_in})", min_value=0.0, step=0.5, format="%.2f", key="vig_pol_ft")
                pf2.number_input("Ángulo φ (°)", min_value=0.0, max_value=45.0, step=1.0, format="%.1f", key="vig_pol_phi")
            pd_c.selectbox("Empuje", options=["-y", "+y"], format_func=lambda d: "↓ (-y)" if d == "-y" else "↑ (+y)", key="vig_pol_dir")
            ps_c.selectbox("Torque", options=[1, -1], format_func=lambda s: "+ Motriz" if s > 0 else "- Conducida", key="vig_pol_sent")
            pbtn.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
            pbtn.button(
                "➕ Polea",
                width="stretch",
                key="vig_btn_add_polea",
                on_click=_agregar_polea_viga,
                args=(float(longitud_canon),),
            )

            poleas_lista = list(st.session_state.get("vig_poleas") or [])
            if poleas_lista:
                try:
                    _, poleas_prev_info = convertir_poleas_a_cargas(poleas_lista, float(longitud_canon), unidades=unidades)
                except ValueError:
                    poleas_prev_info = []
                for idx_p, pol_raw in enumerate(poleas_lista):
                    c_ptxt, c_pdel = st.columns([5, 0.7])
                    info_p = poleas_prev_info[idx_p] if idx_p < len(poleas_prev_info) else None
                    eq_txt = (
                        f" → `Fy={info_p['f_y']:+.2f} {u_f}`, `T={info_p['torque']:+.3f} {u_m}`"
                        if info_p is not None
                        else ""
                    )
                    c_ptxt.markdown(
                        f"**#{idx_p + 1} {pol_raw.get('etiqueta', 'Polea')}** (`{pol_raw.get('modo', 'correa')}`): "
                        f"`x = {float(pol_raw.get('x', 0.0)):.2f} {u_len_v}`, `Ø = {float(pol_raw.get('diametro', 0.0)):.1f} {u_len_s}`{eq_txt}"
                    )
                    c_pdel.button(
                        "🗑️",
                        key=f"vig_del_pol_{idx_p}",
                        on_click=_eliminar_polea_viga,
                        args=(idx_p,),
                    )

        return cargas_limpias_loc, cargas_export_loc, poleas_lista

    tab_mod, tab_foto, tab_tutor = st.tabs(_PESTANAS_MODULO)
    res: dict[str, Any] | None = None

    with tab_mod:
        # Paso 1: Longitud del eje/viga, apoyos configurables y DCL en vivo
        with st.container(border=True):
            st.markdown("#### Paso 1 · Longitud del eje/viga, apoyos y vista previa DCL (0 tokens)")
            col_geo_v, col_dcl_prev = st.columns([1.05, 1.2], gap="large")
            with col_geo_v:
                cl1, cl2 = st.columns([1.65, 0.9])
                u_len_vig_in = cl2.selectbox("Unidad L", options=UNIDADES_LONGITUD, key="vig_u_len")
                longitud_in = cl1.number_input(
                    f"Longitud L ({u_len_vig_in})",
                    min_value=0.01,
                    step=0.5 if u_len_vig_in in ("m", "ft") else 10.0,
                    format="%.3f" if u_len_vig_in in ("m", "ft") else "%.2f",
                    key="vig_longitud",
                )
                longitud = max(0.05, convertir_longitud(float(longitud_in), u_len_vig_in, u_len_v))

                apoyo_modo = st.selectbox(
                    "Esquema de apoyos",
                    options=["simplemente_apoyada", "empotrada_izq", "empotrada_der"],
                    format_func=lambda m: {
                        "simplemente_apoyada": "2 apoyos (cojinetes / pasador + rodillo)",
                        "empotrada_izq": "Voladizo empotrado en x = 0",
                        "empotrada_der": "Voladizo empotrado en x = L",
                    }[m],
                    key="vig_apoyo_modo",
                )
                if apoyo_modo == "simplemente_apoyada":
                    ca1, ca2, ca3 = st.columns([1.1, 1.15, 0.85])
                    tipo_a = ca1.selectbox(
                        "Apoyo A",
                        options=["pasador", "rodillo"],
                        format_func=lambda t: "Pasador" if t == "pasador" else "Rodillo",
                        key="vig_apoyo_a_tipo",
                    )
                    u_xa_in = ca3.selectbox("Unidad x_A", options=UNIDADES_LONGITUD, key="vig_u_xa")
                    xa_in = ca2.number_input(f"Posición x_A ({u_xa_in})", min_value=0.0, step=0.25, format="%.3f", key="vig_xa")

                    cb1, cb2, cb3 = st.columns([1.1, 1.15, 0.85])
                    tipo_b = cb1.selectbox(
                        "Apoyo B",
                        options=["rodillo", "pasador"],
                        format_func=lambda t: "Rodillo" if t == "rodillo" else "Pasador",
                        key="vig_apoyo_b_tipo",
                    )
                    u_xb_in = cb3.selectbox("Unidad x_B", options=UNIDADES_LONGITUD, key="vig_u_xb")
                    xb_in = cb2.number_input(f"Posición x_B ({u_xb_in})", min_value=0.0, step=0.25, format="%.3f", key="vig_xb")

                    xa = convertir_longitud(float(xa_in), u_xa_in, u_len_v)
                    xb = convertir_longitud(float(xb_in), u_xb_in, u_len_v)
                    apoyos = [{"tipo": tipo_a, "x": float(xa)}, {"tipo": tipo_b, "x": float(xb)}]
                    st.caption(
                        f"Equivalente canónico: **L = {longitud:.3f} {u_len_v}** · "
                        f"x_A = {xa:.3f} {u_len_v}, x_B = {xb:.3f} {u_len_v}"
                    )
                elif apoyo_modo == "empotrada_izq":
                    u_xa_in = str(st.session_state.get("vig_u_xa", u_len_v))
                    u_xb_in = str(st.session_state.get("vig_u_xb", u_len_v))
                    apoyos = [{"tipo": "empotrado", "x": 0.0}]
                    st.caption(f"Empotramiento fijo en x = 0 · L = {longitud:.3f} {u_len_v}")
                else:
                    u_xa_in = str(st.session_state.get("vig_u_xa", u_len_v))
                    u_xb_in = str(st.session_state.get("vig_u_xb", u_len_v))
                    apoyos = [{"tipo": "empotrado", "x": float(longitud)}]
                    st.caption(f"Empotramiento fijo en x = {longitud:.3f} {u_len_v}")

            with col_dcl_prev:
                cargas_prev_raw = list(st.session_state.get("vig_cargas_borrador") or st.session_state.get("vig_cargas_tabla") or [])
                poleas_prev_raw = list(st.session_state.get("vig_poleas") or [])
                cargas_dcl_prev = []
                for cg_p in cargas_prev_raw:
                    if cg_p.get("tipo") == "distribuida":
                        cargas_dcl_prev.append(dict(cg_p))
                    else:
                        cargas_dcl_prev.append({"tipo": cg_p.get("tipo"), "x": float(cg_p.get("x_inicio", cg_p.get("x", 0.0))), "valor": float(cg_p.get("valor", 0.0))})
                try:
                    cargas_pol_prev, poleas_res_prev = (
                        convertir_poleas_a_cargas(poleas_prev_raw, float(longitud), unidades=unidades)
                        if poleas_prev_raw
                        else ([], [])
                    )
                except ValueError:
                    cargas_pol_prev, poleas_res_prev = ([], [])
                fig_dcl_prev = crear_grafico_dcl_viga(
                    float(longitud),
                    apoyos,
                    cargas_dcl_prev + cargas_pol_prev,
                    unidades=unidades,
                    poleas=poleas_res_prev,
                )
                st.plotly_chart(fig_dcl_prev, width="stretch", theme=None, key="vig_dcl_preview_live")

        # Paso 2: Sección transversal y sus unidades
        sec_tipo = st.session_state.get("vig_sec_tipo", "rectangular")
        with st.container(border=True):
            cs_t1, cs_t2 = st.columns([2.2, 0.9])
            cs_t1.markdown("#### Paso 2 · Selector visual de sección transversal (0 tokens)")
            u_sec_vig_in = cs_t2.selectbox("Unidad sección", options=UNIDADES_LONGITUD, key="vig_u_sec")
            renderizar_selector_tarjetas_svg(
                TARJETAS_SECCIONES,
                valor_actual=sec_tipo,
                key_prefix="vig_card_sec",
                on_select_cb=_seleccionar_seccion_viga,
            )
            _asegurar_geometria_seccion_viga()
            fmt_sec = "%.4f" if u_sec_vig_in in ("m", "ft") else "%.2f"
            step_sec = 0.01 if u_sec_vig_in in ("m", "ft") else (0.5 if u_sec_vig_in == "in" else 5.0)
            if sec_tipo == "rectangular":
                sc1, sc2 = st.columns(2)
                b_val = sc1.number_input(f"Base b ({u_sec_vig_in})", min_value=0.001, step=step_sec, format=fmt_sec, key="vig_b")
                h_val = sc2.number_input(f"Altura h ({u_sec_vig_in})", min_value=0.001, step=step_sec, format=fmt_sec, key="vig_h")
                seccion: dict[str, Any] = {
                    "tipo": "rectangular",
                    "b": convertir_longitud(float(b_val), u_sec_vig_in, u_len_s),
                    "h": convertir_longitud(float(h_val), u_sec_vig_in, u_len_s),
                }
            elif sec_tipo == "circular_maciza":
                d_val = st.number_input(f"Diámetro d ({u_sec_vig_in})", min_value=0.001, step=step_sec, format=fmt_sec, key="vig_d")
                seccion = {"tipo": "circular_maciza", "d": convertir_longitud(float(d_val), u_sec_vig_in, u_len_s)}
            elif sec_tipo == "circular_hueca":
                sc1, sc2 = st.columns(2)
                do_val = sc1.number_input(f"Diámetro exterior dₒ ({u_sec_vig_in})", min_value=0.002, step=step_sec, format=fmt_sec, key="vig_do")
                di_val = sc2.number_input(f"Diámetro interior dᵢ ({u_sec_vig_in})", min_value=0.001, step=step_sec, format=fmt_sec, key="vig_di")
                seccion = {
                    "tipo": "circular_hueca",
                    "d_o": convertir_longitud(float(do_val), u_sec_vig_in, u_len_s),
                    "d_i": convertir_longitud(float(di_val), u_sec_vig_in, u_len_s),
                }
            else:
                sc1, sc2, sc3, sc4 = st.columns(4)
                h_val = sc1.number_input(f"Altura total h ({u_sec_vig_in})", min_value=0.004, step=step_sec, format=fmt_sec, key="vig_h")
                bf_val = sc2.number_input(f"Ancho patín b_f ({u_sec_vig_in})", min_value=0.004, step=step_sec, format=fmt_sec, key="vig_bf")
                tf_val = sc3.number_input(f"Espesor patín t_f ({u_sec_vig_in})", min_value=0.001, step=step_sec * 0.25, format=fmt_sec, key="vig_tf")
                tw_val = sc4.number_input(f"Espesor alma t_w ({u_sec_vig_in})", min_value=0.001, step=step_sec * 0.25, format=fmt_sec, key="vig_tw")
                seccion = {
                    "tipo": sec_tipo,
                    "h": convertir_longitud(float(h_val), u_sec_vig_in, u_len_s),
                    "b_f": convertir_longitud(float(bf_val), u_sec_vig_in, u_len_s),
                    "t_f": convertir_longitud(float(tf_val), u_sec_vig_in, u_len_s),
                    "t_w": convertir_longitud(float(tw_val), u_sec_vig_in, u_len_s),
                }

        # Paso 3: Siempre visible (cargas + poleas/engranes)
        cargas_limpias, cargas_export, poleas_lista = _renderizar_constructor_cargas_viga(float(longitud))

        if not vig_activo:
            _renderizar_guia_introductoria("viga_eje", "vig_analisis_activo", "btn_calc_vig_main")
        else:
            st.button(
                "🧹 Volver a la guía del módulo",
                key="btn_limpiar_vig_main",
                on_click=_desactivar_analisis,
                args=("vig_analisis_activo",),
            )

            try:
                res = calcular_viga_singularidad(
                    longitud=float(longitud),
                    apoyos=apoyos,
                    cargas=cargas_limpias,
                    seccion=seccion,
                    sy=diseno["sy"],
                    unidades=unidades,
                    poleas=poleas_lista,
                    syc=diseno["syc"],
                    sut=diseno["sut"],
                    suc=diseno["suc"],
                    tipo_material=diseno["tipo_material"],
                    kt=diseno["kt"],
                    kts=diseno["kts"],
                )
            except ValueError as exc:
                st.error(f"Configuración estructural inválida: {exc}")
            else:
                reac = res["reacciones"]
                ext = res["extremos_diagramas"]
                crit = res["punto_critico"]
                mohr = res["mohr_2d"]
                falla = mohr["falla"]
                u = res["entradas"]["unidades"]

                st.plotly_chart(
                    crear_grafico_dcl_viga(
                        float(longitud),
                        apoyos,
                        res["entradas"]["cargas"],
                        reacciones=reac,
                        unidades=unidades,
                        x_crit=float(crit["x"]),
                        poleas=res["poleas"],
                    ),
                    width="stretch",
                    theme=None,
                )

                for av in res["advertencias"]:
                    st.warning(f"⚠️ {av}")

                texto_reac = " · ".join(
                    f"x={ap['x']:.2f} {u_len_v}: Ry={ap['ry']:+.2f} {u_f}"
                    + (f", M={ap['m']:+.2f} {u_m}" if abs(ap["m"]) > 1e-6 else "")
                    for ap in reac["reacciones_apoyos"]
                )
                st.info(
                    f"**Reacciones:** {texto_reac} · **Punto crítico detectado:** "
                    f"`x = {crit['x']:.3f} {u_len_v}`, `{crit['etiqueta_y']}`."
                )
                _renderizar_banner_concentradores(mohr)

                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("|V|_max", f"{ext['v_max_abs']:.2f} {u_f}")
                m2.metric("|M|_max", f"{ext['m_max_abs']:.2f} {u_m}")
                m3.metric("σx (crítico)", f"{crit['sigma_x']:.2f} {u}")
                m4.metric("τxy (crítico)", f"{crit['tau_xy']:.2f} {u}")
                m5.metric("σ'_VM (crítico)", f"{crit['sigma_vm']:.2f} {u}")
                m6.metric("σ_Tresca (crítico)", f"{crit['sigma_tresca']:.2f} {u}")

                if falla is not None:
                    st.divider()
                    _renderizar_indicador_seguridad(falla, u)

                st.divider()
                st.plotly_chart(crear_grafico_diagramas_v_m(res), width="stretch", theme=None)

                col_sec_vig, col_mohr_viga = st.columns([2, 3], gap="large")
                with col_sec_vig:
                    st.plotly_chart(crear_grafico_seccion_viga(res), width="stretch", theme=None)
                with col_mohr_viga:
                    st.plotly_chart(crear_grafico_circulo_mohr(mohr), width="stretch", theme=None)

                if falla is not None:
                    fig_env = crear_grafico_envolvente_falla(mohr)
                    if fig_env is not None:
                        st.plotly_chart(fig_env, width="stretch", theme=None)

                with st.expander("📋 Comparativa de puntos candidatos evaluados (fibra extrema, eje neutro, alma-patín)"):
                    filas_cand = [
                        {
                            "Zona": c["etiqueta_y"],
                            f"x ({u_len_v})": round(c["x"], 4),
                            f"y ({u_len_s})": round(c["y"], 2),
                            f"σx ({u})": round(c["sigma_x"], 2),
                            f"τxy ({u})": round(c["tau_xy"], 2),
                            f"σ'_VM ({u})": round(c["sigma_vm"], 2),
                            f"σ_Tresca ({u})": round(c["sigma_tresca"], 2),
                        }
                        for c in res["candidatos_resumen"]
                    ]
                    st.dataframe(pd.DataFrame(filas_cand), width="stretch", hide_index=True)

                st.button(
                    "📤 Explorar punto crítico en módulo Mohr 2D",
                    width="stretch",
                    on_click=_enviar_punto_a_mohr,
                    args=(mohr, f"x={crit['x']:.3f} {u_len_v}, {crit['etiqueta_y']}"),
                )

                _renderizar_paso_a_paso_viga(res)

        _renderizar_exportar_importar_modelo(
            modulo_id="viga_eje",
            parametros={
                "vig_unidades": unidades,
                "vig_u_len": u_len_vig_in,
                "vig_u_xa": u_xa_in,
                "vig_u_xb": u_xb_in,
                "vig_u_sec": u_sec_vig_in,
                "vig_longitud": float(longitud_in),
                "vig_apoyo_modo": apoyo_modo,
                "vig_apoyo_a_tipo": str(st.session_state.get("vig_apoyo_a_tipo", "pasador")),
                "vig_apoyo_b_tipo": str(st.session_state.get("vig_apoyo_b_tipo", "rodillo")),
                "vig_xa": float(st.session_state["vig_xa"]),
                "vig_xb": float(st.session_state["vig_xb"]),
                "vig_sec_tipo": sec_tipo,
                "vig_b": float(st.session_state["vig_b"]),
                "vig_h": float(st.session_state["vig_h"]),
                "vig_d": float(st.session_state["vig_d"]),
                "vig_do": float(st.session_state["vig_do"]),
                "vig_di": float(st.session_state["vig_di"]),
                "vig_bf": float(st.session_state["vig_bf"]),
                "vig_tf": float(st.session_state["vig_tf"]),
                "vig_tw": float(st.session_state["vig_tw"]),
                "vig_usar_sy": bool(diseno["usar_sy"]),
                "vig_sy": float(st.session_state["vig_sy"]),
                "vig_material_sel": str(st.session_state["vig_material_sel"]),
                "vig_tipo_material": str(diseno["tipo_material"]),
                "vig_syc": float(st.session_state["vig_syc"]),
                "vig_usar_fragiles": bool(diseno["usar_fragiles"]),
                "vig_sut": float(st.session_state["vig_sut"]),
                "vig_suc": float(st.session_state["vig_suc"]),
                "vig_usar_kt": bool(diseno["usar_kt"]),
                "vig_kt_preset": str(st.session_state["vig_kt_preset"]),
                "vig_kt": float(diseno["kt"]),
                "vig_kts": float(diseno["kts"]),
                "vig_cargas_tabla": cargas_export or copy.deepcopy(st.session_state["vig_cargas_tabla"]),
                "vig_poleas": copy.deepcopy(poleas_lista),
            },
            nombre_archivo=f"modelo_viga_{sec_tipo}.json",
            tutor_prefijo="vig_tutor",
            key_prefix="vig_json",
        )

    with tab_foto:
        _renderizar_lector_imagen()

    with tab_tutor:
        if not vig_activo:
            st.info(
                "Ejecuta primero el cálculo en **Modelador y Cálculo** o elige un **Preset clásico** "
                "para activar el Tutor IA contextual."
            )
        elif res is None:
            st.info("Corrige los parámetros en la pestaña **Modelador y Cálculo** para consultar al Tutor IA.")
        else:
            _renderizar_seccion_tutor_ia(
                resultado=res,
                prefijo="vig_tutor",
                firma_actual=_firma_estado_viga(res),
                explicar_fn=lambda tutor, datos: tutor.explicar_viga(datos),
                placeholder_chat="Pregunta al Tutor IA sobre esta viga/eje (ej. ¿Por qué fallaría en la unión alma-patín?)",
            )


def _firma_estado_3d(resultado: dict[str, Any]) -> tuple[Any, ...]:
    """Genera una firma hashable de la configuración actual de Esfuerzos Combinados 3D."""
    ent = resultado["entradas"]
    ent_m = resultado["mohr_2d"]["entradas"]
    return (
        ent["unidades"],
        ent["eje_corte"],
        json.dumps(ent["origen_corte"]),
        json.dumps(ent["seccion"], sort_keys=True),
        json.dumps(ent["punto_h"], sort_keys=True),
        json.dumps(resultado["cargas_desglose"], sort_keys=True),
        None if ent["sy"] is None else round(float(ent["sy"]), 6),
        None if ent.get("syc") is None else round(float(ent["syc"]), 6),
        None if ent.get("sut") is None else round(float(ent["sut"]), 6),
        None if ent.get("suc") is None else round(float(ent["suc"]), 6),
        round(float(ent_m.get("kt", 1.0)), 6),
        round(float(ent_m.get("kts", 1.0)), 6),
    )


def _cargas_3d_a_dataframe(
    cargas: list[dict[str, Any]],
    origen_corte: list[float],
) -> pd.DataFrame:
    """Convierte las cargas 3D del estado en un DataFrame editable para st.data_editor."""
    ox, oy, oz = (float(origen_corte[0]), float(origen_corte[1]), float(origen_corte[2]))
    filas = []
    for idx, cg in enumerate(cargas, start=1):
        modo = str(cg.get("modo", "componentes"))
        etq = str(cg.get("etiqueta") or f"F{idx}")
        comp = cg.get("componentes") or [0.0, 0.0, 0.0]
        if cg.get("punto_aplicacion") is not None:
            pt_d = cg["punto_aplicacion"]
        elif cg.get("r") is not None:
            r_v = cg["r"]
            pt_d = [ox + float(r_v[0]), oy + float(r_v[1]), oz + float(r_v[2])]
        else:
            pt_d = [ox, oy, oz]
        pt_e = cg.get("punto_destino") or [float(pt_d[0]), float(pt_d[1]), float(pt_d[2]) - 1.0]
        filas.append(
            {
                "Etiqueta": etq,
                "Modo": modo,
                "Magnitud": float(cg.get("magnitud") or 0.0),
                "Fx_Mx": float(comp[0]),
                "Fy_My": float(comp[1]),
                "Fz_Mz": float(comp[2]),
                "Dx": float(pt_d[0]),
                "Dy": float(pt_d[1]),
                "Dz": float(pt_d[2]),
                "Ex": float(pt_e[0]),
                "Ey": float(pt_e[1]),
                "Ez": float(pt_e[2]),
            }
        )
    return pd.DataFrame(filas)


def _dataframe_a_cargas_3d(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convierte la tabla editada de cargas 3D a la estructura esperada por core/combinados_3d.py."""
    def _num(val: Any, default: float = 0.0) -> float:
        return default if val is None or pd.isna(val) else float(val)

    cargas: list[dict[str, Any]] = []
    for idx, (_, fila) in enumerate(df.iterrows(), start=1):
        modo_raw = str(fila.get("Modo") or "componentes").strip().lower()
        modo = modo_raw if modo_raw in ("direccion", "componentes", "momento") else "componentes"
        etq_raw = fila.get("Etiqueta")
        etq = f"F{idx}" if etq_raw is None or pd.isna(etq_raw) or not str(etq_raw).strip() else str(etq_raw).strip()

        if modo == "direccion":
            cargas.append(
                {
                    "etiqueta": etq,
                    "modo": "direccion",
                    "magnitud": _num(fila.get("Magnitud")),
                    "punto_aplicacion": [_num(fila.get("Dx")), _num(fila.get("Dy")), _num(fila.get("Dz"))],
                    "punto_destino": [_num(fila.get("Ex")), _num(fila.get("Ey")), _num(fila.get("Ez"), -1.0)],
                }
            )
        elif modo == "momento":
            cargas.append(
                {
                    "etiqueta": etq,
                    "modo": "momento",
                    "componentes": [_num(fila.get("Fx_Mx")), _num(fila.get("Fy_My")), _num(fila.get("Fz_Mz"))],
                }
            )
        else:
            cargas.append(
                {
                    "etiqueta": etq,
                    "modo": "componentes",
                    "componentes": [_num(fila.get("Fx_Mx")), _num(fila.get("Fy_My")), _num(fila.get("Fz_Mz"))],
                    "punto_aplicacion": [_num(fila.get("Dx")), _num(fila.get("Dy")), _num(fila.get("Dz"))],
                }
            )
    return cargas


def _tramos_3d_a_dataframe(tramos: list[dict[str, Any]]) -> pd.DataFrame:
    """Convierte los tramos incrementales 3D en DataFrame para st.data_editor."""
    filas = []
    for idx, tr in enumerate(tramos, start=1):
        filas.append(
            {
                "Etiqueta": str(tr.get("etiqueta") or f"Tramo {idx}"),
                "dx": float(tr.get("dx", 0.0)),
                "dy": float(tr.get("dy", 0.0)),
                "dz": float(tr.get("dz", 0.0)),
            }
        )
    return pd.DataFrame(filas, columns=["Etiqueta", "dx", "dy", "dz"])


def _dataframe_a_tramos_3d(df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[str]]:
    """Convierte la tabla de tramos a lista validada, reportando filas de longitud cero."""
    def _num(val: Any) -> float:
        return 0.0 if val is None or pd.isna(val) else float(val)

    tramos: list[dict[str, Any]] = []
    avisos: list[str] = []
    for idx, (_, fila) in enumerate(df.iterrows(), start=1):
        dx = _num(fila.get("dx"))
        dy = _num(fila.get("dy"))
        dz = _num(fila.get("dz"))
        if abs(dx) + abs(dy) + abs(dz) <= 1e-9:
            avisos.append(f"Tramo #{idx} omitido temporalmente porque tiene longitud nula (dx=dy=dz=0).")
            continue
        etq_raw = fila.get("Etiqueta")
        etq = f"Tramo {idx}" if etq_raw is None or pd.isna(etq_raw) or not str(etq_raw).strip() else str(etq_raw).strip()
        tramos.append({"etiqueta": etq, "dx": dx, "dy": dy, "dz": dz})
    return tramos, avisos


def _renderizar_paso_a_paso_3d(res: dict[str, Any]) -> None:
    """Desglosa paso a paso el álgebra vectorial 3D, resultantes y esfuerzos en LaTeX."""
    ent = res["entradas"]
    base = res["base_local"]
    sec = res["seccion_calculada"]
    res_c = res["resultantes_corte"]
    pt_h = res["punto_h_resultado"]
    mohr = res["mohr_2d"]
    ent_m = mohr["entradas"]
    mohr_pri = mohr["principales"]
    falla = mohr["falla"]

    u = ent["unidades"]
    u_coord = ent["unidad_coordenadas"]
    u_sec = ent["unidad_seccion"]
    u_f = ent["unidad_fuerza"]
    u_m = ent["unidad_momento"]

    with st.expander("📐 Paso a paso por traslación directa (F · d) y esfuerzos en LaTeX", expanded=False):
        st.markdown("**1. Sistema de ejes locales en la sección de corte**")
        en, e1, e2 = base["e_n"], base["e_1"], base["e_2"]
        st.latex(
            rf"\hat{{e}}_n = {base['label_n']} = ({en[0]:.0f},{en[1]:.0f},{en[2]:.0f}), \quad "
            rf"\hat{{e}}_1 = {base['label_1']} = ({e1[0]:.0f},{e1[1]:.0f},{e1[2]:.0f}), \quad "
            rf"\hat{{e}}_2 = {base['label_2']} = ({e2[0]:.0f},{e2[1]:.0f},{e2[2]:.0f})"
        )

        st.markdown("**2. Traslación directa carga por carga ($M = F \\cdot d_{\\perp}$) al centro del corte**")
        for cg in res["cargas_desglose"]:
            f_v, r_v, m_v = cg["fuerza"], cg["r"], cg["momento"]
            st.markdown(f"- **{cg['etiqueta']}:**")
            st.latex(
                rf"\text{{Componentes: }} F_x={f_v[0]:+.3f},\; F_y={f_v[1]:+.3f},\; F_z={f_v[2]:+.3f}\text{{ {u_f}}} \quad "
                rf"\big|\quad \text{{Brazos: }} d_x={r_v[0]:+.3f},\; d_y={r_v[1]:+.3f},\; d_z={r_v[2]:+.3f}\text{{ {u_coord}}}"
            )
            st.latex(
                rf"\text{{Momentos generados (}}F\cdot d_\perp\text{{): }} "
                rf"M_x = {m_v[0]:+.4f},\quad M_y = {m_v[1]:+.4f},\quad M_z = {m_v[2]:+.4f}\text{{ {u_m}}}"
            )

        fg = res_c["fuerza_global"]
        mg = res_c["momento_global"]
        st.latex(
            rf"\vec{{F}}_{{\text{{res}}}} = ({fg[0]:+.4f},\,{fg[1]:+.4f},\,{fg[2]:+.4f})\text{{ {u_f}}}, \qquad "
            rf"\vec{{M}}_{{\text{{res}}}} = ({mg[0]:+.4f},\,{mg[1]:+.4f},\,{mg[2]:+.4f})\text{{ {u_m}}}"
        )
        st.latex(
            rf"F_a = {res_c['f_axial']:+.4f}\text{{ {u_f}}},\quad "
            rf"V_1 = {res_c['v_1']:+.4f}\text{{ {u_f}}},\quad "
            rf"V_2 = {res_c['v_2']:+.4f}\text{{ {u_f}}},\quad "
            rf"T = {res_c['torque']:+.4f}\text{{ {u_m}}},\quad "
            rf"M_1 = {res_c['m_1']:+.4f}\text{{ {u_m}}},\quad "
            rf"M_2 = {res_c['m_2']:+.4f}\text{{ {u_m}}}"
        )

        st.markdown("**3. Propiedades de sección y esfuerzos combinados en el punto evaluado**")
        j_txt = f"J = {sec['j_polar']:.4f}\\text{{ {u_sec}}}^4" if sec["j_polar"] is not None else "J = \\text{Saint-Venant}"
        st.latex(
            rf"A = {sec['area']:.4f}\text{{ {u_sec}}}^2, \qquad "
            rf"I_1 = {sec['i_1']:.4f}\text{{ {u_sec}}}^4, \qquad "
            rf"I_2 = {sec['i_2']:.4f}\text{{ {u_sec}}}^4, \qquad {j_txt}"
        )
        if sec["tipo"] == "perfil_t":
            dims_t = sec["dimensiones"]
            st.latex(
                rf"\bar{{y}} = {dims_t['y_bar']:.2f}\text{{ {u_sec}}}, \qquad "
                rf"y_{{\text{{sup}}}} = {dims_t['y_sup']:+.2f}\text{{ {u_sec}}}, \qquad "
                rf"y_{{\text{{inf}}}} = {dims_t['y_inf']:+.2f}\text{{ {u_sec}}}"
            )
        if res.get("tramos_geometria") is not None:
            st.caption(
                f"Longitud total de la pieza por tramos: **{res['tramos_geometria']['longitud_total']:.3f} {u_coord}** · "
                f"Extremo final: `{res['tramos_geometria']['extremo_final']}`."
            )
        st.latex(
            rf"\sigma = \frac{{F_a}}{{A}} + \frac{{M_1 c_2}}{{I_1}} - \frac{{M_2 c_1}}{{I_2}} "
            rf"= {pt_h['sigma_axial']:+.4f} + {_fmt_par(pt_h['sigma_flex_1'], 4)} + {_fmt_par(pt_h['sigma_flex_2'], 4)} "
            rf"= {pt_h['sigma_total']:+.4f}\text{{ {u}}}"
        )
        st.latex(
            rf"|\tau_{{\text{{tors}}}}| = {pt_h['tau_torsion_mag']:.4f}\text{{ {u}}}, \quad "
            rf"|\tau_{{\text{{cort}}}}| = {pt_h['tau_cortante_mag']:.4f}\text{{ {u}}}, \quad "
            rf"\tau_{{H}} = {pt_h['tau_total']:+.4f}\text{{ {u}}}"
        )
        if ent_m.get("concentrador_activo"):
            st.latex(
                rf"\sigma_{{H,\text{{eff}}}} = K_t\,\sigma_H = {ent_m['kt']:.2f}\cdot{_fmt_par(pt_h['sigma_total'], 4)} = {ent_m['sigma_x']:+.4f}\text{{ {u}}}, \qquad "
                rf"\tau_{{H,\text{{eff}}}} = K_{{ts}}\,\tau_H = {ent_m['kts']:.2f}\cdot{_fmt_par(pt_h['tau_total'], 4)} = {ent_m['tau_xy']:+.4f}\text{{ {u}}}"
            )

        st.markdown("**4. Esfuerzos principales en el punto H (Mohr 2D)**")
        st.latex(
            rf"\sigma_1 = {mohr_pri['sigma_1']:+.4f}\text{{ {u}}}, \qquad "
            rf"\sigma_2 = {mohr_pri['sigma_2']:+.4f}\text{{ {u}}}, \qquad "
            rf"\tau_{{\max,\text{{abs}}}} = {mohr_pri['tau_max_abs']:.4f}\text{{ {u}}}, \qquad "
            rf"\theta_{{p1}} = {mohr_pri['theta_p1_deg']:.2f}^\circ"
        )
        if falla is not None:
            _renderizar_paso_a_paso_falla_mohr(
                falla,
                float(mohr_pri["sigma_1"]),
                float(mohr_pri["sigma_2"]),
                u,
                titulo="**5. Criterios de falla estática (Mohr 2D)**",
            )


def _renderizar_modulo_combinados_3d() -> None:
    """Renderiza el módulo de Esfuerzos Combinados 3D con modelador visual y búsqueda de críticos."""
    st.caption(
        "Cálculos vectoriales 100% deterministas en NumPy (0 tokens) · Modela libremente la pieza y cargas, "
        "recibe sugerencias automáticas de puntos críticos e inspecciona cualquier punto de la pieza."
    )
    _renderizar_mensajes_transicion()
    clic_sec = st.session_state.pop("c3d_pendiente_clic_sec", None)
    if clic_sec is not None:
        st.session_state["c3d_insp_auto_crit"] = False
        st.session_state["c3d_h_modo"] = "coordenadas"
        st.session_state["c3d_h_c1"] = float(clic_sec[0])
        st.session_state["c3d_h_c2"] = float(clic_sec[1])
        st.session_state["c3d_h_etiqueta"] = str(clic_sec[2] or f"({float(clic_sec[0]):.2f}, {float(clic_sec[1]):.2f})")

    c3d_activo = bool(st.session_state.get("c3d_analisis_activo", False))

    with st.sidebar:
        st.subheader("📚 Casos clásicos 3D")
        st.button(
            PRESETS_3D["beer_p873_h"]["nombre"],
            key="preset_3d_h",
            width="stretch",
            on_click=_aplicar_preset_3d,
            args=("beer_p873_h",),
        )
        st.button(
            PRESETS_3D["beer_p873_k"]["nombre"],
            key="preset_3d_k",
            width="stretch",
            on_click=_aplicar_preset_3d,
            args=("beer_p873_k",),
        )
        st.button(
            PRESETS_3D["mensula_rect_mpa"]["nombre"],
            key="preset_3d_rect",
            width="stretch",
            on_click=_aplicar_preset_3d,
            args=("mensula_rect_mpa",),
        )
        st.button(
            PRESETS_3D["mensula_perfil_t_mpa"]["nombre"],
            key="preset_3d_t",
            width="stretch",
            on_click=_aplicar_preset_3d,
            args=("mensula_perfil_t_mpa",),
        )
        st.divider()
        st.subheader("🎛️ Unidades")
        unidades = st.radio(
            "Sistema de unidades",
            options=["ksi", "MPa"],
            horizontal=True,
            key="c3d_unidades",
            on_change=_al_cambiar_unidades_modulo,
            args=("c3d_",),
        )
        u_coord = "m" if unidades == "MPa" else "in"
        u_sec = "mm" if unidades == "MPa" else "in"
        u_f = "kN" if unidades == "MPa" else "kip"

        diseno = _renderizar_panel_diseno_estatico("c3d_", unidades)

        st.divider()
        if not c3d_activo:
            st.button(
                "🚀 Calcular / Analizar",
                type="primary",
                width="stretch",
                key="c3d_btn_calc_side",
                on_click=_activar_analisis,
                args=("c3d_analisis_activo",),
            )
        else:
            st.button(
                "🧹 Volver a la guía del módulo",
                width="stretch",
                key="c3d_btn_limpiar_side",
                on_click=_desactivar_analisis,
                args=("c3d_analisis_activo",),
            )

    tab_mod, tab_foto, tab_tutor = st.tabs(_PESTANAS_MODULO)
    res: dict[str, Any] | None = None

    with tab_mod:
        plantilla = st.session_state.get("c3d_plantilla", "poste_l")
        sec_tipo = st.session_state.get("c3d_sec_tipo", "circular_maciza")

        # Paso 1: Geometría visual de pieza y sección transversal
        with st.container(border=True):
            st.markdown("#### 🧱 Paso 1 · Geometría visual de la pieza y sección transversal (0 tokens)")
            renderizar_selector_tarjetas_svg(
                TARJETAS_PLANTILLAS_3D,
                valor_actual=plantilla,
                key_prefix="c3d_card_tpl",
                on_select_cb=_seleccionar_plantilla_3d,
            )

            col_geo, col_prev = st.columns([1.15, 1.05], gap="large")
            with col_geo:
                ejes_opts = ["+y", "+x", "+z", "-y", "-x", "-z"]
                u_tramo_3d = st.selectbox(
                    "Unidad de longitud de tramos",
                    options=UNIDADES_LONGITUD,
                    key="c3d_u_tramo",
                    on_change=_aplicar_plantilla_tramos_3d,
                )
                step_tr3d = 0.05 if u_tramo_3d in ("m", "ft") else 5.0
                fmt_tr3d = "%.3f" if u_tramo_3d in ("m", "ft") else "%.2f"
                if plantilla in ("barra_recta", "poste_l", "mensula_z"):
                    st.caption(f"Longitud y orientación desde O=(0,0,0) en `{u_tramo_3d}` (modelo en `{u_coord}`):")
                    r1_a, r1_b = st.columns(2)
                    r1_a.number_input(f"Tramo 1 L₁ ({u_tramo_3d})", min_value=0.005, step=step_tr3d, format=fmt_tr3d, key="c3d_tpl_l1", on_change=_aplicar_plantilla_tramos_3d)
                    r1_b.selectbox("Dirección 1", options=ejes_opts, key="c3d_tpl_eje1", on_change=_aplicar_plantilla_tramos_3d)
                    if plantilla in ("poste_l", "mensula_z"):
                        r2_a, r2_b = st.columns(2)
                        r2_a.number_input(f"Brazo 2 L₂ ({u_tramo_3d})", min_value=0.005, step=step_tr3d, format=fmt_tr3d, key="c3d_tpl_l2", on_change=_aplicar_plantilla_tramos_3d)
                        r2_b.selectbox("Dirección 2", options=ejes_opts, key="c3d_tpl_eje2", on_change=_aplicar_plantilla_tramos_3d)
                    if plantilla == "mensula_z":
                        r3_a, r3_b = st.columns(2)
                        r3_a.number_input(f"Brazo 3 L₃ ({u_tramo_3d})", min_value=0.005, step=step_tr3d, format=fmt_tr3d, key="c3d_tpl_l3", on_change=_aplicar_plantilla_tramos_3d)
                        r3_b.selectbox("Dirección 3", options=ejes_opts, key="c3d_tpl_eje3", on_change=_aplicar_plantilla_tramos_3d)
                else:
                    st.caption(f"Agrega tramos conectados en cualquier eje (entrada en `{u_tramo_3d}`, pieza en `{u_coord}`):")
                    tl1, tl2, tl3, tl4 = st.columns([1.1, 0.9, 1.0, 0.9])
                    tl1.text_input("Nombre", placeholder="Brazo", key="c3d_libre_etq")
                    tl2.selectbox("Eje", options=ejes_opts, key="c3d_libre_eje")
                    tl3.number_input(f"Long. ({u_tramo_3d})", min_value=0.005, step=step_tr3d, format=fmt_tr3d, key="c3d_libre_len")
                    tl4.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
                    tl4.button("➕ Tramo", width="stretch", key="c3d_btn_add_tramo", on_click=_agregar_tramo_libre_3d)

                    tramos_lista_ui = st.session_state.get("c3d_tramos_borrador") or st.session_state["c3d_tramos"]
                    for idx_t, tr_it in enumerate(tramos_lista_ui):
                        ct_txt, ct_del = st.columns([5, 0.8])
                        ct_txt.caption(
                            f"**{idx_t + 1}. {tr_it.get('etiqueta', f'Tramo {idx_t + 1}')}:** "
                            f"(dx={float(tr_it.get('dx', 0)):+.2f}, dy={float(tr_it.get('dy', 0)):+.2f}, dz={float(tr_it.get('dz', 0)):+.2f}) {u_coord}"
                        )
                        if len(tramos_lista_ui) > 1:
                            ct_del.button("🗑️", key=f"c3d_del_tr_{idx_t}", on_click=_eliminar_tramo_3d, args=(idx_t,))

            tramos_act = st.session_state.get("c3d_tramos_borrador") or st.session_state["c3d_tramos"]
            cargas_act = st.session_state.get("c3d_cargas_borrador") or st.session_state["c3d_cargas"]
            try:
                geo_prev = construir_geometria_tramos_3d(tramos_act)
                nodos_geo = geo_prev["nodos"]
            except ValueError:
                nodos_geo = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]

            with col_prev:
                try:
                    fig_prev = crear_vista_previa_pieza_3d(tramos_act, cargas_act, u_coord, u_f)
                    st.plotly_chart(fig_prev, width="stretch", theme=None, key="c3d_preview_live")
                except ValueError as exc:
                    st.warning(f"⚠️ Vista previa pendiente: {exc}")

            cs3d_1, cs3d_2 = st.columns([2.2, 0.9])
            cs3d_1.markdown(f"**Sección transversal (salida canónica en {u_sec})**")
            u_sec_3d = cs3d_2.selectbox("Unidad sección", options=UNIDADES_LONGITUD, key="c3d_u_sec")
            renderizar_selector_tarjetas_svg(
                TARJETAS_SECCIONES,
                valor_actual=sec_tipo,
                key_prefix="c3d_card_sec",
                on_select_cb=_seleccionar_seccion_3d,
            )
            _asegurar_geometria_seccion_3d()
            fmt_sec3d = "%.4f" if u_sec_3d in ("m", "ft") else "%.3f"
            step_sec3d = 0.01 if u_sec_3d in ("m", "ft") else 0.2
            if sec_tipo == "circular_maciza":
                dim_d = st.number_input(f"Diámetro D ({u_sec_3d})", min_value=0.001, step=step_sec3d, format=fmt_sec3d, key="c3d_d")
                sec_dict: dict[str, Any] = {"tipo": "circular_maciza", "d": convertir_longitud(float(dim_d), u_sec_3d, u_sec)}
            elif sec_tipo == "circular_hueca":
                sc1, sc2 = st.columns(2)
                dim_do = sc1.number_input(f"D_ext ({u_sec_3d})", min_value=0.002, step=step_sec3d, format=fmt_sec3d, key="c3d_do")
                dim_di = sc2.number_input(f"D_int ({u_sec_3d})", min_value=0.001, step=step_sec3d, format=fmt_sec3d, key="c3d_di")
                sec_dict = {
                    "tipo": "circular_hueca",
                    "d_o": convertir_longitud(float(dim_do), u_sec_3d, u_sec),
                    "d_i": convertir_longitud(float(dim_di), u_sec_3d, u_sec),
                }
            elif sec_tipo == "rectangular":
                sc1, sc2 = st.columns(2)
                dim_b1 = sc1.number_input(f"Ancho b₁ ({u_sec_3d})", min_value=0.001, step=step_sec3d, format=fmt_sec3d, key="c3d_b1")
                dim_b2 = sc2.number_input(f"Alto b₂ ({u_sec_3d})", min_value=0.001, step=step_sec3d, format=fmt_sec3d, key="c3d_b2")
                sec_dict = {
                    "tipo": "rectangular",
                    "b1": convertir_longitud(float(dim_b1), u_sec_3d, u_sec),
                    "b2": convertir_longitud(float(dim_b2), u_sec_3d, u_sec),
                }
            else:
                sc1, sc2, sc3, sc4 = st.columns(4)
                dim_h = sc1.number_input(f"h ({u_sec_3d})", min_value=0.004, step=step_sec3d, format=fmt_sec3d, key="c3d_h")
                dim_bf = sc2.number_input(f"b_f ({u_sec_3d})", min_value=0.004, step=step_sec3d, format=fmt_sec3d, key="c3d_bf")
                dim_tf = sc3.number_input(f"t_f ({u_sec_3d})", min_value=0.001, step=step_sec3d * 0.25, format=fmt_sec3d, key="c3d_tf")
                dim_tw = sc4.number_input(f"t_w ({u_sec_3d})", min_value=0.001, step=step_sec3d * 0.25, format=fmt_sec3d, key="c3d_tw")
                sec_dict = {
                    "tipo": sec_tipo,
                    "h": convertir_longitud(float(dim_h), u_sec_3d, u_sec),
                    "b_f": convertir_longitud(float(dim_bf), u_sec_3d, u_sec),
                    "t_f": convertir_longitud(float(dim_tf), u_sec_3d, u_sec),
                    "t_w": convertir_longitud(float(dim_tw), u_sec_3d, u_sec),
                }

        # Paso 2: Constructor guiado de cargas 3D
        with st.container(border=True):
            st.markdown(f"#### ⚡ Paso 2 · Cargas aplicadas en 3D (fuerzas en {u_f}, coordenadas en {u_coord})")
            opciones_nodo: list[Any] = [-1] + list(range(len(nodos_geo))) + ["custom"]
            if st.session_state.get("c3d_ql_nodo") not in opciones_nodo:
                st.session_state["c3d_ql_nodo"] = -1

            def _fmt_nodo_opt(op: Any) -> str:
                if op == -1:
                    pt = nodos_geo[-1]
                    return f"Extremo libre ({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f})"
                if op == "custom":
                    return "Coordenada personalizada (Dx, Dy, Dz)"
                idx_n = int(op)
                pt = nodos_geo[idx_n]
                nombre_n = "O (Base)" if idx_n == 0 else chr(ord("A") + idx_n - 1)
                return f"Nodo {nombre_n} ({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f})"

            qc1, qc2, qc3, qc4 = st.columns([0.9, 1.5, 1.3, 0.9])
            qc1.text_input("Etiqueta", key="c3d_ql_etq")
            sel_nodo = qc2.selectbox("¿Dónde actúa?", options=opciones_nodo, format_func=_fmt_nodo_opt, key="c3d_ql_nodo")
            modo_ql = qc3.selectbox(
                "Forma de definirla",
                options=["eje", "direccion", "componentes", "momento"],
                format_func=lambda m: {
                    "eje": "Por eje (↑↓←→)",
                    "direccion": "Cable / 2 puntos (D → E)",
                    "componentes": "Vector (Fx, Fy, Fz)",
                    "momento": "Momento libre (Mx, My, Mz)",
                }[m],
                key="c3d_ql_modo",
            )
            qc4.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
            qc4.button(
                "➕ Agregar carga",
                width="stretch",
                key="c3d_btn_add_carga",
                on_click=_agregar_carga_guiada_3d,
                args=(nodos_geo,),
            )

            if sel_nodo == "custom" or modo_ql == "direccion":
                cu_r1, _ = st.columns([1.1, 2.2])
                u_ql_coord = cu_r1.selectbox("Unidad coordenadas D / E", options=UNIDADES_LONGITUD, key="c3d_ql_u_coord")
            else:
                u_ql_coord = str(st.session_state.get("c3d_ql_u_coord", u_coord))

            if sel_nodo == "custom":
                cd1, cd2, cd3 = st.columns(3)
                cd1.number_input(f"Dx ({u_ql_coord})", step=0.5, format="%.3f", key="c3d_ql_dx")
                cd2.number_input(f"Dy ({u_ql_coord})", step=0.5, format="%.3f", key="c3d_ql_dy")
                cd3.number_input(f"Dz ({u_ql_coord})", step=0.5, format="%.3f", key="c3d_ql_dz")

            if modo_ql == "eje":
                qe1, qe2, qe3 = st.columns([1.3, 1.0, 0.8])
                qe1.selectbox(
                    "Dirección de la fuerza",
                    options=["-y", "+y", "-x", "+x", "-z", "+z"],
                    format_func=lambda e: {
                        "-y": "-Y (hacia abajo ↓)",
                        "+y": "+Y (hacia arriba ↑)",
                        "-x": "-X (izquierda ←)",
                        "+x": "+X (derecha →)",
                        "-z": "-Z (entrante)",
                        "+z": "+Z (saliente)",
                    }[e],
                    key="c3d_ql_eje",
                )
                u_ql_f = qe3.selectbox("Unidad F", options=UNIDADES_FUERZA, key="c3d_ql_u_f")
                qe2.number_input(f"Magnitud ({u_ql_f})", step=1.0, format="%.3f", key="c3d_ql_mag")
            elif modo_ql == "direccion":
                qd0, qd0u, qd1, qd2, qd3 = st.columns([1.0, 0.78, 0.9, 0.9, 0.9])
                u_ql_f = qd0u.selectbox("Unidad F", options=UNIDADES_FUERZA, key="c3d_ql_u_f")
                qd0.number_input(f"|F| ({u_ql_f})", step=0.5, format="%.3f", key="c3d_ql_mag")
                qd1.number_input(f"Destino Ex ({u_ql_coord})", step=0.5, format="%.3f", key="c3d_ql_ex")
                qd2.number_input(f"Destino Ey ({u_ql_coord})", step=0.5, format="%.3f", key="c3d_ql_ey")
                qd3.number_input(f"Destino Ez ({u_ql_coord})", step=0.5, format="%.3f", key="c3d_ql_ez")
            else:
                etiq_c = "M" if modo_ql == "momento" else "F"
                qf1, qf2, qf3, qfu = st.columns([1.0, 1.0, 1.0, 0.85])
                if modo_ql == "momento":
                    u_ql_cm = qfu.selectbox("Unidad M", options=UNIDADES_MOMENTO, key="c3d_ql_u_m")
                else:
                    u_ql_cm = qfu.selectbox("Unidad F", options=UNIDADES_FUERZA, key="c3d_ql_u_f")
                qf1.number_input(f"{etiq_c}x ({u_ql_cm})", step=1.0, format="%.3f", key="c3d_ql_fx")
                qf2.number_input(f"{etiq_c}y ({u_ql_cm})", step=1.0, format="%.3f", key="c3d_ql_fy")
                qf3.number_input(f"{etiq_c}z ({u_ql_cm})", step=1.0, format="%.3f", key="c3d_ql_fz")

            st.markdown("**Cargas activas en la pieza:**")
            for idx_cg, cg in enumerate(cargas_act):
                col_c_txt, col_c_del = st.columns([5, 0.7])
                etq_cg = cg.get("etiqueta", f"F{idx_cg + 1}")
                modo_cg = cg.get("modo", "componentes")
                if modo_cg == "direccion":
                    resumen_cg = (
                        f"**{etq_cg}** (D→E): |F|={float(cg.get('magnitud', 0.0)):.2f} {u_f} "
                        f"desde `{cg.get('punto_aplicacion')}` → `{cg.get('punto_destino')}`"
                    )
                elif modo_cg == "momento":
                    resumen_cg = f"**{etq_cg}** (Momento): `M={cg.get('componentes')}`"
                else:
                    resumen_cg = (
                        f"**{etq_cg}** (Vector): `F={cg.get('componentes')} {u_f}` "
                        f"en `{cg.get('punto_aplicacion', 'extremo')}`"
                    )
                col_c_txt.caption(resumen_cg)
                if len(cargas_act) > 1:
                    col_c_del.button("🗑️", key=f"c3d_del_cg_{idx_cg}", on_click=_eliminar_carga_3d, args=(idx_cg,))

        with st.expander(f"📋 Tabla avanzada de cargas y tramos 3D (edición masiva)", expanded=False):
            origen_ref_tbl = nodos_geo[0] if nodos_geo else [0.0, 0.0, 0.0]
            df_cargas_base = _cargas_3d_a_dataframe(st.session_state["c3d_cargas"], origen_ref_tbl)
            df_cargas_edit = st.data_editor(
                df_cargas_base,
                key=f"c3d_cargas_editor_{st.session_state['c3d_editor_version']}",
                num_rows="dynamic",
                width="stretch",
                column_config={
                    "Etiqueta": st.column_config.TextColumn("Etiqueta", required=True),
                    "Modo": st.column_config.SelectboxColumn("Modo", options=["direccion", "componentes", "momento"], required=True),
                    "Magnitud": st.column_config.NumberColumn(f"|F| ({u_f})", format="%.3f"),
                    "Fx_Mx": st.column_config.NumberColumn("Fx / Mx", format="%.3f"),
                    "Fy_My": st.column_config.NumberColumn("Fy / My", format="%.3f"),
                    "Fz_Mz": st.column_config.NumberColumn("Fz / Mz", format="%.3f"),
                    "Dx": st.column_config.NumberColumn(f"Dx ({u_coord})", format="%.3f"),
                    "Dy": st.column_config.NumberColumn(f"Dy ({u_coord})", format="%.3f"),
                    "Dz": st.column_config.NumberColumn(f"Dz ({u_coord})", format="%.3f"),
                    "Ex": st.column_config.NumberColumn(f"Ex ({u_coord})", format="%.3f"),
                    "Ey": st.column_config.NumberColumn(f"Ey ({u_coord})", format="%.3f"),
                    "Ez": st.column_config.NumberColumn(f"Ez ({u_coord})", format="%.3f"),
                },
            )
            cargas_limpias = _dataframe_a_cargas_3d(df_cargas_edit)
            st.session_state["c3d_cargas_borrador"] = copy.deepcopy(cargas_limpias)

            df_tramos_base = _tramos_3d_a_dataframe(st.session_state["c3d_tramos"])
            df_tramos_edit = st.data_editor(
                df_tramos_base,
                key=f"c3d_tramos_editor_{st.session_state['c3d_editor_version']}",
                num_rows="dynamic",
                width="stretch",
                column_config={
                    "Etiqueta": st.column_config.TextColumn("Etiqueta", required=True),
                    "dx": st.column_config.NumberColumn(f"dx ({u_coord})", format="%.3f"),
                    "dy": st.column_config.NumberColumn(f"dy ({u_coord})", format="%.3f"),
                    "dz": st.column_config.NumberColumn(f"dz ({u_coord})", format="%.3f"),
                },
            )
            tramos_limpios, avisos_tramos = _dataframe_a_tramos_3d(df_tramos_edit)
            for av_tr in avisos_tramos:
                st.warning(f"⚠️ {av_tr}")
            if tramos_limpios:
                st.session_state["c3d_tramos_borrador"] = copy.deepcopy(tramos_limpios)

        # Paso 3: Guía introductoria o Análisis automático de puntos críticos + Inspector libre
        if not c3d_activo:
            _renderizar_guia_introductoria("combinado_3d", "c3d_analisis_activo", "btn_calc_c3d_main")
        else:
            st.button(
                "🧹 Volver a la guía del módulo",
                key="btn_limpiar_c3d_main",
                on_click=_desactivar_analisis,
                args=("c3d_analisis_activo",),
            )
            tramos_eval = tramos_limpios or st.session_state["c3d_tramos"]
            auto_crit = bool(st.session_state.get("c3d_insp_auto_crit", True))

            if auto_crit:
                est_req = None
                pt_req = None
            else:
                t_idx_cl = min(max(int(st.session_state.get("c3d_insp_tramo_idx", 0)), 0), len(tramos_eval) - 1)
                frac_cl = float(min(max(float(st.session_state.get("c3d_insp_frac", 0.0)), 0.0), 1.0))
                st.session_state["c3d_insp_tramo_idx"] = t_idx_cl
                st.session_state["c3d_insp_frac"] = frac_cl
                est_req = {"tramo_idx": t_idx_cl, "fraccion": frac_cl}

                h_modo_cur = st.session_state.get("c3d_h_modo", "preset")
                h_etq_cur = (st.session_state.get("c3d_h_etiqueta") or "H").strip() or "H"
                if h_modo_cur == "coordenadas":
                    pt_req = {
                        "etiqueta": h_etq_cur,
                        "c1": float(st.session_state.get("c3d_h_c1", 0.0)),
                        "c2": float(st.session_state.get("c3d_h_c2", 0.0)),
                    }
                elif h_modo_cur == "angulo" and sec_tipo in ("circular_maciza", "circular_hueca"):
                    pt_req = {
                        "etiqueta": h_etq_cur,
                        "angulo_deg": float(st.session_state.get("c3d_h_angulo", 0.0)),
                    }
                else:
                    pt_req = {
                        "etiqueta": h_etq_cur,
                        "posicion": str(st.session_state.get("c3d_h_posicion", "borde_e1_pos")),
                    }

            try:
                analisis = analizar_pieza_3d(
                    tramos=tramos_eval,
                    seccion=sec_dict,
                    cargas=cargas_limpias,
                    unidades=unidades,
                    sy=diseno["sy"],
                    syc=diseno["syc"],
                    sut=diseno["sut"],
                    suc=diseno["suc"],
                    tipo_material=diseno["tipo_material"],
                    kt=diseno["kt"],
                    kts=diseno["kts"],
                    estacion_inspeccion=est_req,
                    punto_seccion=pt_req,
                )
            except ValueError as exc:
                st.error(f"Parámetros 3D inválidos: {exc}")
            else:
                criticos = analisis["puntos_criticos_sugeridos"]
                insp = analisis["inspeccion"]
                res = insp["resultado_3d"]
                candidatos_sec = analisis["candidatos_seccion"]
                segmentos_geo = analisis["geometria_tramos"]["segmentos"]

                if auto_crit:
                    st.session_state["c3d_insp_tramo_idx"] = int(insp["tramo_idx"])
                    st.session_state["c3d_insp_frac"] = float(insp["fraccion"])
                    st.session_state["c3d_h_etiqueta"] = str(criticos[0]["etiqueta"])
                    st.session_state["c3d_h_modo"] = "coordenadas"
                    st.session_state["c3d_h_c1"] = float(criticos[0]["c1"])
                    st.session_state["c3d_h_c2"] = float(criticos[0]["c2"])

                # Puntos críticos sugeridos automáticamente
                with st.container(border=True):
                    st.markdown("#### 🎯 Puntos críticos sugeridos automáticamente en toda la pieza")
                    cols_crit = st.columns(min(3, len(criticos)) + 1)
                    for idx_cr, cr in enumerate(criticos[:3]):
                        fs_str = f"n={cr['factor_seguridad']:.2f}" if cr.get("factor_seguridad") else f"σ'={cr['sigma_vm']:.1f}"
                        cols_crit[idx_cr].button(
                            f"⭐ #{cr['ranking']} {cr['tramo_nombre']} ({fs_str})",
                            key=f"c3d_btn_crit_{idx_cr}",
                            width="stretch",
                            on_click=_inspeccionar_critico_3d,
                            args=(cr,),
                        )
                    cols_crit[-1].button(
                        "🎯 Enfocar #1",
                        key="c3d_btn_auto_crit",
                        width="stretch",
                        on_click=_activar_inspector_auto_crit_3d,
                    )
                    filas_cr = [
                        {
                            "#": cr["ranking"],
                            "Tramo": cr["tramo_nombre"],
                            f"s ({u_coord})": round(cr["s_local"], 3),
                            "Punto sección": cr["etiqueta"],
                            f"σ ({unidades})": round(cr["sigma_total"], 2),
                            f"τ ({unidades})": round(cr["tau_total"], 2),
                            f"σ'_VM ({unidades})": round(cr["sigma_vm"], 2),
                            "Criterio": cr["criterio_dominante"],
                            "n": round(cr["factor_seguridad"], 2) if cr["factor_seguridad"] is not None else "—",
                        }
                        for cr in criticos
                    ]
                    st.dataframe(pd.DataFrame(filas_cr), width="stretch", hide_index=True)

                # Inspector libre de cualquier tramo y punto (crítico o no)
                with st.container(border=True):
                    st.markdown("#### 🔍 Inspector libre de cualquier punto (crítico o no)")
                    col_tr, col_fr = st.columns([1.2, 1.8], gap="large")
                    t_sel_idx = col_tr.selectbox(
                        "Tramo a inspeccionar",
                        options=list(range(len(segmentos_geo))),
                        format_func=lambda i: f"{i + 1}. {segmentos_geo[i]['etiqueta']} (L={segmentos_geo[i]['longitud']:.2f} {u_coord})",
                        key="c3d_insp_tramo_idx",
                        on_change=_al_cambiar_tramo_inspector_3d,
                    )
                    l_seg_sel = float(segmentos_geo[t_sel_idx]["longitud"])
                    frac_sel = col_fr.slider(
                        f"Posición s a lo largo del tramo (s = {insp['s_local']:.2f} / {l_seg_sel:.2f} {u_coord})",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.02,
                        key="c3d_insp_frac",
                        on_change=_al_cambiar_estacion_inspector_3d,
                    )
                    _ = frac_sel

                pt_h = res["punto_h_resultado"]
                mohr = res["mohr_2d"]
                pri = mohr["principales"]
                falla = mohr["falla"]
                res_c = res["resultantes_corte"]
                u_m = res["entradas"]["unidad_momento"]
                base_loc = res["base_local"]

                for av in res["advertencias"]:
                    st.warning(f"⚠️ {av}")

                estado_crit = (
                    "⭐ **Inspeccionando zona crítica sugerida**"
                    if insp["es_critico"]
                    else f"🔎 **Inspeccionando punto arbitrario** (crítico #1 en `{criticos[0]['tramo_nombre']}`, s={criticos[0]['s_local']:.2f} {u_coord}, `{criticos[0]['etiqueta']}`)"
                )
                st.info(
                    f"{estado_crit} · Corte en `{insp['tramo_nombre']}` (`s={insp['s_local']:.2f} {u_coord}`) · "
                    f"$F_a = {res_c['f_axial']:+.2f}\\text{{ {u_f}}}$, "
                    f"$V = ({res_c['v_1']:+.2f},\\,{res_c['v_2']:+.2f})\\text{{ {u_f}}}$, "
                    f"$T = {res_c['torque']:+.2f}\\text{{ {u_m}}}$, "
                    f"$M = ({res_c['m_1']:+.2f},\\,{res_c['m_2']:+.2f})\\text{{ {u_m}}}$."
                )
                _renderizar_banner_concentradores(mohr)

                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric(f"σ en {pt_h['etiqueta']}", f"{pt_h['sigma_total']:+.3f} {unidades}")
                m2.metric(f"τ en {pt_h['etiqueta']}", f"{pt_h['tau_total']:+.3f} {unidades}")
                m3.metric("σ₁ principal", f"{pri['sigma_1']:+.3f} {unidades}")
                m4.metric("σ₂ principal", f"{pri['sigma_2']:+.3f} {unidades}")
                m5.metric("τ_max,abs", f"{pri['tau_max_abs']:.3f} {unidades}")
                if falla is not None and falla.get("von_mises") is not None:
                    m6.metric("n (Von Mises)", _fmt_fs(falla["von_mises"]["factor_seguridad"]))
                elif falla is not None and falla.get("mohr_modificado") is not None:
                    m6.metric("n (Mohr Mod.)", _fmt_fs(falla["mohr_modificado"]["factor_seguridad"]))
                else:
                    m6.metric("θp1", f"{pri['theta_p1_deg']:.2f}°")

                if falla is not None:
                    st.divider()
                    _renderizar_indicador_seguridad(falla, unidades)

                st.divider()
                col_3d, col_sec = st.columns([3, 2], gap="large")
                with col_3d:
                    st.plotly_chart(
                        crear_grafico_esquema_3d(res, puntos_criticos=criticos),
                        width="stretch",
                        theme=None,
                        key="c3d_esquema_res_3d",
                    )
                with col_sec:
                    ev_sec = st.plotly_chart(
                        crear_grafico_seccion_3d(res, puntos_seleccionables=candidatos_sec),
                        width="stretch",
                        theme=None,
                        key="c3d_sec_click_chart",
                        on_select="rerun",
                        selection_mode="points",
                    )
                    pts_sec = (ev_sec or {}).get("selection", {}).get("points", [])
                    for pt_s in pts_sec:
                        cd = pt_s.get("customdata")
                        if cd and len(cd) >= 3:
                            clave_c = (round(float(cd[0]), 6), round(float(cd[1]), 6))
                            if st.session_state.get("c3d_ultimo_clic_sec") != clave_c:
                                st.session_state["c3d_ultimo_clic_sec"] = clave_c
                                st.session_state["c3d_pendiente_clic_sec"] = [float(cd[0]), float(cd[1]), str(cd[2])]
                                st.rerun()
                            break

                with st.expander("🎯 Ajuste manual preciso del punto sobre la sección transversal", expanded=False):
                    hf1, hf2 = st.columns([1, 1.5])
                    hf1.text_input("Etiqueta del punto", key="c3d_h_etiqueta", on_change=_al_cambiar_estacion_inspector_3d)
                    modos_h = ["preset", "angulo", "coordenadas"] if sec_tipo in ("circular_maciza", "circular_hueca") else ["preset", "coordenadas"]
                    if st.session_state.get("c3d_h_modo") not in modos_h:
                        st.session_state["c3d_h_modo"] = "preset"
                    h_modo = hf2.radio(
                        "Modo de punto",
                        options=modos_h,
                        format_func=lambda m: {"preset": "Posición notable", "angulo": "Ángulo (°)", "coordenadas": "Coords (c₁, c₂)"}[m],
                        horizontal=True,
                        key="c3d_h_modo",
                        on_change=_al_cambiar_estacion_inspector_3d,
                    )
                    if h_modo == "preset":
                        if sec_tipo in ("circular_maciza", "circular_hueca"):
                            opts_pos = {
                                "borde_e1_pos": f"Borde +{base_loc['label_1']} (+e₁)",
                                "borde_e1_neg": f"Borde -{base_loc['label_1']} (-e₁)",
                                "borde_e2_pos": f"Borde +{base_loc['label_2']} (+e₂)",
                                "borde_e2_neg": f"Borde -{base_loc['label_2']} (-e₂)",
                                "centroide": "Centroide (0, 0)",
                            }
                        elif sec_tipo == "rectangular":
                            opts_pos = {
                                "centro_borde_e1_pos": f"Centro borde +{base_loc['label_1']}",
                                "centro_borde_e1_neg": f"Centro borde -{base_loc['label_1']}",
                                "centro_borde_e2_pos": f"Centro borde +{base_loc['label_2']}",
                                "centro_borde_e2_neg": f"Centro borde -{base_loc['label_2']}",
                                "esquina_pos_pos": f"Esquina (+{base_loc['label_1']}, +{base_loc['label_2']})",
                                "esquina_neg_pos": f"Esquina (-{base_loc['label_1']}, +{base_loc['label_2']})",
                                "esquina_neg_neg": f"Esquina (-{base_loc['label_1']}, -{base_loc['label_2']})",
                                "esquina_pos_neg": f"Esquina (+{base_loc['label_1']}, -{base_loc['label_2']})",
                                "centroide": "Centroide (0, 0)",
                            }
                        elif sec_tipo == "perfil_i":
                            opts_pos = {
                                "union_alma_patin_sup": "Unión alma-patín sup. (+h_w/2)",
                                "union_alma_patin_inf": "Unión alma-patín inf. (-h_w/2)",
                                "fibra_sup_centro": "Fibra sup. centro (+h/2)",
                                "fibra_inf_centro": "Fibra inf. centro (-h/2)",
                                "borde_patin_sup_pos": "Borde patín sup. (+bf/2, +h/2)",
                                "borde_patin_sup_neg": "Borde patín sup. (-bf/2, +h/2)",
                                "eje_neutro": "Eje neutro (0, 0)",
                            }
                        else:
                            opts_pos = {
                                "union_alma_patin": "Unión alma-patín (y_union)",
                                "fibra_sup_centro": "Fibra sup. centro (+y_sup)",
                                "fibra_inf_centro": "Fibra inf. centro (y_inf)",
                                "borde_patin_sup_pos": "Borde patín sup. (+bf/2, +y_sup)",
                                "borde_patin_sup_neg": "Borde patín sup. (-bf/2, +y_sup)",
                                "eje_neutro": "Eje neutro (0, 0)",
                            }
                        st.selectbox(
                            "Ubicación sobre la sección",
                            options=list(opts_pos.keys()),
                            format_func=lambda k: opts_pos[k],
                            key="c3d_h_posicion",
                            on_change=_al_cambiar_estacion_inspector_3d,
                        )
                    elif h_modo == "angulo":
                        st.slider(
                            f"Ángulo desde {base_loc['label_1']} hacia {base_loc['label_2']} (°)",
                            -180.0,
                            180.0,
                            step=5.0,
                            key="c3d_h_angulo",
                            on_change=_al_cambiar_estacion_inspector_3d,
                        )
                    else:
                        cc1, cc2 = st.columns(2)
                        cc1.number_input(f"c₁ ({base_loc['label_1']}, {u_sec})", step=0.1, format="%.3f", key="c3d_h_c1", on_change=_al_cambiar_estacion_inspector_3d)
                        cc2.number_input(f"c₂ ({base_loc['label_2']}, {u_sec})", step=0.1, format="%.3f", key="c3d_h_c2", on_change=_al_cambiar_estacion_inspector_3d)

                col_m_3d, col_env_3d = st.columns([3, 2], gap="large")
                with col_m_3d:
                    st.plotly_chart(crear_grafico_circulo_mohr(mohr), width="stretch", theme=None)
                with col_env_3d:
                    if falla is not None:
                        fig_env = crear_grafico_envolvente_falla(mohr)
                        if fig_env is not None:
                            st.plotly_chart(fig_env, width="stretch", theme=None)
                    else:
                        st.info(
                            "Activa los criterios dúctiles (`Sy`) o frágiles (`Sut, Suc`) en "
                            "**Análisis de diseño estático** para visualizar la envolvente de falla."
                        )

                st.button(
                    f"📤 Explorar punto {pt_h['etiqueta']} en módulo Mohr 2D",
                    width="stretch",
                    on_click=_enviar_punto_a_mohr,
                    args=(mohr, f"3D {insp['tramo_nombre']} · {pt_h['etiqueta']}"),
                )

                _renderizar_paso_a_paso_3d(res)

        _renderizar_exportar_importar_modelo(
            modulo_id="combinado_3d",
            parametros={
                "c3d_unidades": unidades,
                "c3d_u_tramo": u_tramo_3d,
                "c3d_u_sec": u_sec_3d,
                "c3d_eje_corte": res["entradas"]["eje_corte"] if res else st.session_state.get("c3d_eje_corte", "+y"),
                "c3d_ox": float(res["entradas"]["origen_corte"][0]) if res else float(st.session_state.get("c3d_ox", 0.0)),
                "c3d_oy": float(res["entradas"]["origen_corte"][1]) if res else float(st.session_state.get("c3d_oy", 0.0)),
                "c3d_oz": float(res["entradas"]["origen_corte"][2]) if res else float(st.session_state.get("c3d_oz", 0.0)),
                "c3d_plantilla": plantilla,
                "c3d_sec_tipo": sec_tipo,
                "c3d_d": float(st.session_state["c3d_d"]),
                "c3d_do": float(st.session_state["c3d_do"]),
                "c3d_di": float(st.session_state["c3d_di"]),
                "c3d_b1": float(st.session_state["c3d_b1"]),
                "c3d_b2": float(st.session_state["c3d_b2"]),
                "c3d_h": float(st.session_state["c3d_h"]),
                "c3d_bf": float(st.session_state["c3d_bf"]),
                "c3d_tf": float(st.session_state["c3d_tf"]),
                "c3d_tw": float(st.session_state["c3d_tw"]),
                "c3d_h_etiqueta": str(st.session_state["c3d_h_etiqueta"]),
                "c3d_h_modo": str(st.session_state["c3d_h_modo"]),
                "c3d_h_posicion": str(st.session_state["c3d_h_posicion"]),
                "c3d_h_angulo": float(st.session_state["c3d_h_angulo"]),
                "c3d_h_c1": float(st.session_state["c3d_h_c1"]),
                "c3d_h_c2": float(st.session_state["c3d_h_c2"]),
                "c3d_usar_sy": bool(diseno["usar_sy"]),
                "c3d_sy": float(st.session_state["c3d_sy"]),
                "c3d_material_sel": str(st.session_state["c3d_material_sel"]),
                "c3d_tipo_material": str(diseno["tipo_material"]),
                "c3d_syc": float(st.session_state["c3d_syc"]),
                "c3d_usar_fragiles": bool(diseno["usar_fragiles"]),
                "c3d_sut": float(st.session_state["c3d_sut"]),
                "c3d_suc": float(st.session_state["c3d_suc"]),
                "c3d_usar_kt": bool(diseno["usar_kt"]),
                "c3d_kt_preset": str(st.session_state["c3d_kt_preset"]),
                "c3d_kt": float(diseno["kt"]),
                "c3d_kts": float(diseno["kts"]),
                "c3d_tramos": copy.deepcopy(tramos_limpios or st.session_state["c3d_tramos"]),
                "c3d_nodos_tramos": res["tramos_geometria"]["nodos"] if res and res.get("tramos_geometria") else nodos_geo,
                "c3d_cargas": copy.deepcopy(cargas_limpias),
            },
            nombre_archivo="modelo_combinado_3d.json",
            tutor_prefijo="c3d_tutor",
            key_prefix="c3d_json",
        )

    with tab_foto:
        _renderizar_lector_imagen()

    with tab_tutor:
        if not c3d_activo:
            st.info(
                "Ejecuta primero el cálculo en **Modelador y Cálculo** o elige un **Preset clásico** "
                "para activar el Tutor IA contextual."
            )
        elif res is None:
            st.info("Corrige los parámetros en la pestaña **Modelador y Cálculo** para consultar al Tutor IA.")
        else:
            _renderizar_seccion_tutor_ia(
                resultado=res,
                prefijo="c3d_tutor",
                firma_actual=_firma_estado_3d(res),
                explicar_fn=lambda tutor, datos: tutor.explicar_combinado_3d(datos),
                placeholder_chat="Pregunta al Tutor IA sobre este ejercicio 3D (ej. ¿Por qué el momento Mx produce compresión o tracción en H?)",
            )


def _renderizar_hoja_de_ruta() -> None:
    """Muestra la arquitectura modular y futuros módulos de la plataforma."""
    st.markdown(
        """
        Esta plataforma está diseñada bajo la regla de oro **Python calcula, la IA explica**:
        - **Módulos activos (100% deterministas en Python/NumPy — 0 tokens):**
          1. Esfuerzos Planos, Círculo de Mohr 2D, Von Mises y Tresca.
          2. Recipientes a Presión (Cilindro y Esfera — Pared Delgada y Lamé).
          3. Vigas, Ejes y Esfuerzos Combinados con Ecuaciones de Singularidad (Macaulay), Perfil I y Perfil T.
          4. Esfuerzos Combinados en 3D (postes acodados, ménsulas en L y cargas D→E con análisis en punto H).
          5. Exportación e importación portátil de modelos `.json` y pestañas opcionales de lectura por foto + Tutor IA.
        - **Próximas expansiones sugeridas:**
          1. Pandeo de columnas (Euler y Johnson) y carga excéntrica.
          2. Fatiga de alto ciclaje (Goodman, Gerber y Soderberg).
          3. Deflexiones de vigas por doble integración de Macaulay.
        """
    )


def _aplicar_estilo_visual() -> None:
    """Inyecta estilos CSS modernos con paleta militar/táctica para cabecera y navegación."""
    st.markdown(
        """
        <style>
        /* Marca en barra lateral (paleta militar: oliva oscuro, salvia y arena) */
        .mlab-brand {
            background: linear-gradient(135deg, #141a12 0%, #283622 60%, #3a4d30 100%);
            border: 1px solid rgba(194, 178, 128, 0.35);
            border-radius: 14px;
            padding: 1rem 1.05rem 0.9rem 1.05rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 8px 20px rgba(10, 14, 9, 0.38);
        }
        .mlab-brand-top {
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }
        .mlab-logo {
            font-size: 1.45rem;
            line-height: 1;
        }
        .mlab-title {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #f5f4ed 0%, #c2b280 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .mlab-sub {
            color: #d6d3c4;
            font-size: 0.78rem;
            margin: 0.3rem 0 0.55rem 0;
            line-height: 1.3;
        }
        .mlab-pill {
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #e6dec3;
            background: rgba(194, 178, 128, 0.16);
            border: 1px solid rgba(194, 178, 128, 0.42);
            border-radius: 999px;
            padding: 0.15rem 0.55rem;
        }
        .mlab-nav-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #a3b18a;
            margin: 0.2rem 0 0.45rem 0.1rem;
        }
        /* Botones de navegación en sidebar */
        section[data-testid="stSidebar"] div.stButton > button {
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.52rem 0.8rem !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            transition: all 0.16s ease-in-out !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
            background: rgba(163, 177, 138, 0.09) !important;
            border: 1px solid rgba(163, 177, 138, 0.24) !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
            border-color: rgba(194, 178, 128, 0.65) !important;
            background: rgba(194, 178, 128, 0.16) !important;
            transform: translateX(2px);
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #3a4d30 0%, #526842 100%) !important;
            border: 1px solid rgba(194, 178, 128, 0.65) !important;
            color: #f8f7f2 !important;
            box-shadow: 0 4px 12px rgba(40, 54, 34, 0.45) !important;
        }
        /* Hero superior en página principal */
        .mlab-hero {
            background: linear-gradient(120deg, rgba(20, 26, 18, 0.95) 0%, rgba(45, 59, 39, 0.92) 65%, rgba(68, 84, 54, 0.88) 100%);
            border: 1px solid rgba(194, 178, 128, 0.35);
            border-radius: 16px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(10, 14, 9, 0.24);
        }
        .mlab-hero-kicker {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #d4c598;
            margin-bottom: 0.25rem;
        }
        .mlab-hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #f5f4ed;
            margin: 0;
            line-height: 1.2;
        }
        .mlab-hero-desc {
            font-size: 0.92rem;
            color: #dcd9ca;
            margin: 0.35rem 0 0 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _renderizar_hero_modulo(titulo: str, descripcion: str) -> None:
    """Renderiza una cabecera moderna y uniforme para el módulo activo."""
    st.markdown(
        f"""
        <div class="mlab-hero">
            <div class="mlab-hero-kicker">MecánikLab · Diseño Mecánico &amp; Mecánica de Materiales</div>
            <h1 class="mlab-hero-title">{titulo}</h1>
            <p class="mlab-hero-desc">{descripcion}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _seleccionar_modulo(valor_modulo: str) -> None:
    """Callback para cambiar el módulo activo desde los botones de navegación."""
    st.session_state["modulo_activo"] = valor_modulo


def main() -> None:
    """Punto de entrada principal de la aplicación Streamlit."""
    st.set_page_config(
        page_title="MecánikLab — Diseño y Mecánica de Materiales",
        page_icon="⚙️",
        layout="wide",
    )
    _inicializar_estado()
    _aplicar_estilo_visual()

    botones_nav = [
        ("⚙️ Mohr 2D y Falla Estática", MODULO_MOHR),
        ("🛢️ Cilindros y Esferas", MODULO_CILINDROS),
        ("📏 Vigas y Ejes (Singularidad)", MODULO_VIGAS),
        ("🧊 Combinados 3D (Ménsulas)", MODULO_3D),
        ("📖 Tutoriales Paso a Paso", MODULO_TUTORIALES),
        ("🗺️ Hoja de Ruta", MODULO_RUTA),
    ]

    with st.sidebar:
        st.markdown(
            """
            <div class="mlab-brand">
                <div class="mlab-brand-top">
                    <span class="mlab-logo">⚙️</span>
                    <span class="mlab-title">MecánikLab</span>
                </div>
                <p class="mlab-sub">Laboratorio interactivo de diseño mecánico y resistencia de materiales.</p>
                <span class="mlab-pill">Python Determinista · 0 Tokens</span>
            </div>
            <div class="mlab-nav-label">Módulos de Análisis</div>
            """,
            unsafe_allow_html=True,
        )
        modulo_actual = st.session_state.get("modulo_activo", MODULO_MOHR)
        for idx, (etiqueta, valor_modulo) in enumerate(botones_nav):
            es_activo = modulo_actual == valor_modulo
            st.button(
                etiqueta,
                key=f"nav_btn_{idx}",
                use_container_width=True,
                type="primary" if es_activo else "secondary",
                on_click=_seleccionar_modulo,
                args=(valor_modulo,),
            )

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        with st.expander("🔑 API Key Gemini (opcional)", expanded=False):
            st.text_input(
                "GEMINI_API_KEY de sesión",
                type="password",
                key="usuario_gemini_api_key",
                placeholder="Vacío = usa Secrets / .env",
                help=(
                    "Opcional: pega tu propia clave en memoria de sesión (tiene prioridad sobre Secrets y .env). "
                    "Todo el cálculo determinista funciona con 0 tokens sin necesidad de clave."
                ),
            )
        st.divider()

    modulo = st.session_state.get("modulo_activo", MODULO_MOHR)

    if modulo == MODULO_MOHR:
        _renderizar_hero_modulo(
            "⚙️ Esfuerzos Planos, Círculo de Mohr y Falla Estática",
            "Transformación de esfuerzos 2D, planos principales y criterios de fluencia de Von Mises y Tresca.",
        )
        _renderizar_modulo_mohr()
    elif modulo == MODULO_CILINDROS:
        _renderizar_hero_modulo(
            "🛢️ Recipientes a Presión (Cilindro y Esfera)",
            "Análisis de pared delgada y solución exacta de Lamé para pared gruesa con distribución radial.",
        )
        _renderizar_modulo_cilindros()
    elif modulo == MODULO_VIGAS:
        _renderizar_hero_modulo(
            "📏 Vigas, Ejes y Esfuerzos Combinados",
            "Diagramas por ecuaciones de singularidad (Macaulay), perfiles I/T y búsqueda automática del punto crítico.",
        )
        _renderizar_modulo_vigas()
    elif modulo == MODULO_3D:
        _renderizar_hero_modulo(
            "🧊 Esfuerzos Combinados en 3D",
            "Modelado espacial de postes acodados y ménsulas con traslación vectorial M = r × F al punto de análisis H.",
        )
        _renderizar_modulo_combinados_3d()
    elif modulo == MODULO_TUTORIALES:
        _renderizar_hero_modulo(
            "📖 Tutoriales Paso a Paso",
            "Guías visuales y analíticas para dibujar el Círculo de Mohr, resolver vigas por singularidad, recipientes y 3D.",
        )
        renderizar_modulo_tutoriales(
            on_navegar=_seleccionar_modulo,
            modulo_mohr=MODULO_MOHR,
            modulo_cilindros=MODULO_CILINDROS,
            modulo_vigas=MODULO_VIGAS,
            modulo_3d=MODULO_3D,
        )
    else:
        _renderizar_hero_modulo(
            "🗺️ Arquitectura Modular y Hoja de Ruta",
            "Visión general del laboratorio determinista y próximas herramientas educativas.",
        )
        _renderizar_hoja_de_ruta()


if __name__ == "__main__":
    main()
