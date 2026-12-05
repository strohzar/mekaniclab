"""Componentes visuales e interfaz gráfica para la aplicación educativa."""

from ui.graficos import (
    crear_grafico_circulo_mohr,
    crear_grafico_dcl_viga,
    crear_grafico_diagramas_v_m,
    crear_grafico_distribucion_cilindro,
    crear_grafico_elemento_diferencial,
    crear_grafico_envolvente_falla,
    crear_grafico_seccion_viga,
)
from ui.graficos_3d import (
    crear_grafico_esquema_3d,
    crear_grafico_seccion_3d,
)

__all__ = [
    "crear_grafico_circulo_mohr",
    "crear_grafico_dcl_viga",
    "crear_grafico_diagramas_v_m",
    "crear_grafico_distribucion_cilindro",
    "crear_grafico_elemento_diferencial",
    "crear_grafico_envolvente_falla",
    "crear_grafico_esquema_3d",
    "crear_grafico_seccion_3d",
    "crear_grafico_seccion_viga",
]
