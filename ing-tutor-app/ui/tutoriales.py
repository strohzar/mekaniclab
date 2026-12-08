"""Módulo educativo de tutoriales paso a paso con ejemplos ilustrados para MecánikLab."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from core.cilindros import calcular_cilindro_presion
from core.combinados_3d import calcular_combinados_3d
from core.mohr import calcular_mohr_2d
from core.vigas import calcular_viga_singularidad
from ui.graficos import (
    crear_grafico_circulo_mohr,
    crear_grafico_dcl_viga,
    crear_grafico_diagramas_v_m,
    crear_grafico_distribucion_cilindro,
    crear_grafico_elemento_diferencial,
    crear_grafico_envolvente_falla,
)
from ui.graficos_3d import crear_grafico_esquema_3d


def _boton_ir_a_modulo(
    etiqueta: str,
    clave: str,
    valor_modulo: str,
    on_navegar: Callable[[str], None],
) -> None:
    """Botón limpio para saltar desde un tutorial al módulo de cálculo correspondiente."""
    st.button(
        etiqueta,
        key=clave,
        type="primary",
        on_click=on_navegar,
        args=(valor_modulo,),
    )


def _tutorial_circulo_mohr(on_navegar: Callable[[str], None], modulo_mohr: str) -> None:
    """Guía paso a paso con ejemplo ilustrado para el Círculo de Mohr 2D."""
    st.subheader("⚙️ Cómo dibujar y leer el Círculo de Mohr 2D")
    st.markdown(
        "El Círculo de Mohr convierte las ecuaciones trigonométricas de transformación de esfuerzos "
        "en una construcción geométrica sencilla sobre el plano $(\\sigma, \\tau)$."
    )

    st.markdown("#### Paso 1: Verifica la convención de signos en tu elemento diferencial")
    st.markdown(
        "- **Esfuerzos normales ($\\sigma_x, \\sigma_y$):** positivos en **tracción** (salen de la cara) y negativos en **compresión** (entran).\n"
        "- **Esfuerzo cortante ($\\tau_{xy}$):** positivo si apunta hacia **arriba** en la cara $+x$ (genera un par antihorario sobre las caras $x$).\n"
        "- **Ejes del círculo:** eje horizontal $\\sigma$ positivo a la derecha y eje vertical $\\tau$ **positivo hacia abajo** (convención Hibbeler/Shigley para que un giro $\\theta$ antihorario en la pieza sea $2\\theta$ antihorario en el círculo)."
    )

    st.markdown("#### Paso 2: Ubica el centro $C$ y los puntos de referencia $X$ e $Y$")
    st.latex(
        r"\sigma_{\text{prom}} = \frac{\sigma_x + \sigma_y}{2}, \qquad "
        r"X = (\sigma_x,\; \tau_{xy}), \qquad Y = (\sigma_y,\; -\tau_{xy})"
    )

    st.markdown("#### Paso 3: Calcula el radio $R$, esfuerzos principales y rotación $2\\theta$")
    st.latex(
        r"R = \sqrt{\left(\frac{\sigma_x - \sigma_y}{2}\right)^2 + \tau_{xy}^2}, \qquad "
        r"\sigma_1 = \sigma_{\text{prom}} + R, \qquad \sigma_2 = \sigma_{\text{prom}} - R"
    )
    st.latex(
        r"2\theta_{p1} = \operatorname{atan2}\!\left(2\tau_{xy},\; \sigma_x - \sigma_y\right) "
        r"\implies \theta_s = \theta_{p1} - 45^\circ"
    )

    st.divider()
    st.markdown("### 📝 Ejemplo resuelto e ilustrado (Beer & Johnston)")
    st.info(
        "**Enunciado:** Un elemento en esfuerzo plano está sometido a $\\sigma_x = +50\\text{ MPa}$ (tracción), "
        "$\\sigma_y = -10\\text{ MPa}$ (compresión) y $\\tau_{xy} = +40\\text{ MPa}$. "
        "Determina los esfuerzos principales, el plano principal y los esfuerzos al rotar $\\theta = +30^\\circ$ (antihorario)."
    )

    st.markdown("1. **Centro y puntos de referencia:**")
    st.latex(
        r"\sigma_{\text{prom}} = \frac{50 + (-10)}{2} = 20\text{ MPa}, \qquad "
        r"X = (50,\; 40), \qquad Y = (-10,\; -40)"
    )
    st.markdown("2. **Radio $R$ (triángulo clásico 3-4-5) y principales:**")
    st.latex(
        r"R = \sqrt{\left(\frac{50 - (-10)}{2}\right)^2 + 40^2} = \sqrt{30^2 + 40^2} = 50\text{ MPa}"
    )
    st.latex(
        r"\sigma_1 = 20 + 50 = 70\text{ MPa}, \qquad \sigma_2 = 20 - 50 = -30\text{ MPa}, \qquad "
        r"\tau_{\max,\text{plano}} = 50\text{ MPa}"
    )
    st.markdown("3. **Ángulo principal $\\theta_{p1}$ y rotación a $\\theta = 30^\\circ$ ($2\\theta = 60^\\circ$ antihorario):**")
    st.latex(
        r"2\theta_{p1} = \operatorname{atan2}(80,\; 60) = 53.13^\circ \implies \theta_{p1} = 26.57^\circ"
    )
    st.latex(
        r"\sigma_{x'} = 20 + 30\cos(60^\circ) + 40\sin(60^\circ) = 69.64\text{ MPa}, \qquad "
        r"\tau_{x'y'} = -30\sin(60^\circ) + 40\cos(60^\circ) = -5.98\text{ MPa}"
    )

    res_ej = calcular_mohr_2d(50.0, -10.0, 40.0, theta_deg=30.0, sy=250.0, unidades="MPa")
    col_g1, col_g2 = st.columns([3, 2])
    with col_g1:
        st.plotly_chart(crear_grafico_circulo_mohr(res_ej), width="stretch", theme=None)
    with col_g2:
        st.plotly_chart(crear_grafico_elemento_diferencial(res_ej), width="stretch", theme=None)

    st.warning(
        "**Errores típicos de examen:** (1) Olvidar que un ángulo $\\theta$ en la pieza equivale a **$2\\theta$** en el círculo; "
        "(2) usar $\\tau_{\\max,\\text{plano}} = R$ para Tresca cuando $\\sigma_1$ y $\\sigma_2$ tienen el mismo signo "
        "(en ese caso $\\sigma_3 = 0$ domina y $\\tau_{\\max,\\text{abs}} = \\max(|\\sigma_1|, |\\sigma_2|)/2$)."
    )
    _boton_ir_a_modulo("🎯 Practicar en Mohr 2D", "tut_go_mohr", modulo_mohr, on_navegar)


def _tutorial_vigas_ejes(on_navegar: Callable[[str], None], modulo_vigas: str) -> None:
    """Guía paso a paso con tabla de funciones de singularidad por tipo de carga y ejemplo ilustrado."""
    st.subheader("📏 Cómo resolver Vigas y Ejes (Ecuaciones de Singularidad)")
    st.markdown(
        "Las funciones de singularidad de **Macaulay** $\\langle x - a \\rangle^n$ permiten escribir "
        "$V(x)$ y $M(x)$ en una **sola ecuación válida para toda la viga**, sin dividir por tramos manualmente."
    )
    st.latex(
        r"\langle x - a \rangle^n = \begin{cases} 0 & \text{si } x < a \\ (x - a)^n & \text{si } x \ge a \end{cases}"
    )

    st.markdown("#### Paso 1: Reacciones en los apoyos (DCL global)")
    st.latex(r"\sum F_y = 0, \qquad \sum M_A = 0, \qquad \sum F_x = 0")

    st.markdown("#### Paso 2: Cómo se escribe CADA tipo de carga en $q(x)$, $V(x)$ y $M(x)$")
    st.markdown(
        "Convención del simulador: fuerzas hacia arriba $+y$, momento aplicado antihorario (CCW) $+M_0$, "
        "$V(x) = \\int q(x)\\,dx$ y $M(x) = \\int V(x)\\,dx$:"
    )

    with st.expander("1️⃣ Carga puntual hacia abajo: P en x = a (ej. P = 20 kN en a = 2 m)", expanded=True):
        st.latex(
            r"q(x) = -P\langle x - a \rangle^{-1} \;\implies\; "
            r"V(x) = -P\langle x - a \rangle^{0} \;\implies\; "
            r"M(x) = -P\langle x - a \rangle^{1}"
        )
        st.caption("Ejemplo: V_carga(x) = -20⟨x - 2⟩⁰ kN (salto vertical hacia abajo en x = 2 m) y M_carga(x) = -20⟨x - 2⟩¹ kN·m.")

    with st.expander("2️⃣ Momento concentrado: M₀ aplicado en x = a (ej. M₀ = +12 kN·m antihorario en a = 1.5 m)", expanded=True):
        st.latex(
            r"q(x) = -M_0\langle x - a \rangle^{-2} \;\implies\; "
            r"V(x) = 0 \text{ (no altera cortante)} \;\implies\; "
            r"M(x) = -M_0\langle x - a \rangle^{0}"
        )
        st.caption("Ejemplo: un momento CCW de +12 kN·m en x = 1.5 m genera un salto de -12⟨x - 1.5⟩⁰ kN·m en M(x). Si es horario (-12), el salto es +12⟨x - 1.5⟩⁰.")

    with st.expander("3️⃣ Carga distribuida uniforme: w entre x = a y x = b (ej. w = 5 kN/m hacia abajo de 2 m a 4 m)", expanded=True):
        st.latex(
            r"q(x) = -w\bigl(\langle x - a \rangle^{0} - \langle x - b \rangle^{0}\bigr) \;\implies\; "
            r"V(x) = -w\bigl(\langle x - a \rangle^{1} - \langle x - b \rangle^{1}\bigr) \;\implies\; "
            r"M(x) = -\frac{w}{2}\bigl(\langle x - a \rangle^{2} - \langle x - b \rangle^{2}\bigr)"
        )
        st.caption("Nota clave: si la carga termina en x = b (antes del extremo de la viga), DEBES restar el término de cierre en b para cancelar el efecto después de b.")

    with st.expander("4️⃣ Carga triangular / rampa creciente: de 0 en a hasta w₀ hacia abajo en b (ej. 0 a 12 kN/m de 1 m a 4 m)", expanded=True):
        st.markdown(
            "Pendiente $m = \\frac{-w_0}{b - a} = \\frac{-12}{3} = -4\\text{ kN/m}^2$. Para apagar la rampa en $b$, "
            "restas la rampa desde $b$ y compensas el escalón $w_0$ que ya alcanzó:"
        )
        st.latex(
            r"q(x) = m\langle x - a \rangle^{1} - m\langle x - b \rangle^{1} + w_0\langle x - b \rangle^{0}"
        )
        st.latex(
            r"V(x) = \frac{m}{2}\langle x - a \rangle^{2} - \frac{m}{2}\langle x - b \rangle^{2} + w_0\langle x - b \rangle^{1}"
        )
        st.latex(
            r"M(x) = \frac{m}{6}\langle x - a \rangle^{3} - \frac{m}{6}\langle x - b \rangle^{3} + \frac{w_0}{2}\langle x - b \rangle^{2}"
        )
        st.caption("Aquí V(x) es parabólica (grado 2) y M(x) es cúbica (grado 3) entre a y b.")

    with st.expander("5️⃣ Cargas de Eje: Axial N(x) y Par Torsor T(x)", expanded=False):
        st.latex(
            r"\sigma_{\text{axial}} = \frac{N(x)}{A}, \qquad \tau_{\text{torsión}} = \frac{T(x)\,r}{J}"
        )

    st.divider()
    st.markdown("### 📝 Ejemplo completo resuelto e ilustrado (Viga mixta)")
    st.info(
        "**Enunciado:** Viga simplemente apoyada de $L = 4\\text{ m}$ (pasador en $x=0$, rodillo en $x=4\\text{ m}$), "
        "sección rectangular $b = 100\\text{ mm}, h = 200\\text{ mm}$. Soporta una carga puntual $P = 20\\text{ kN}$ hacia abajo en $x = 2\\text{ m}$ "
        "y una carga distribuida uniforme $w = 6\\text{ kN/m}$ hacia abajo de $x = 2\\text{ m}$ a $x = 4\\text{ m}$."
    )
    st.markdown("1. **Reacciones por equilibrio:**")
    st.latex(
        r"\sum M_A = 0:\; R_B(4) - 20(2) - (6\cdot 2)(3) = 0 \implies R_B = 19.0\text{ kN}, \qquad "
        r"R_A = 20 + 12 - 19 = 13.0\text{ kN}"
    )
    st.markdown("2. **Ecuaciones de singularidad completas ($0 \\le x \\le 4\\text{ m}$):**")
    st.latex(
        r"V(x) = 13\langle x \rangle^{0} - 20\langle x - 2 \rangle^{0} - 6\langle x - 2 \rangle^{1} + 19\langle x - 4 \rangle^{0}\;\text{ [kN]}"
    )
    st.latex(
        r"M(x) = 13\langle x \rangle^{1} - 20\langle x - 2 \rangle^{1} - 3\langle x - 2 \rangle^{2}\;\text{ [kN}\cdot\text{m]}"
    )
    st.markdown("3. **Esfuerzo máximo en el punto crítico ($x = 2\\text{ m}$, $M_{\\max} = 26\\text{ kN}\\cdot\\text{m}$, $y = \\pm 100\\text{ mm}$):**")
    st.latex(
        r"I = \frac{bh^3}{12} = \frac{100(200)^3}{12} = 66.67\times 10^6\text{ mm}^4 \implies "
        r"|\sigma_{\max}| = \frac{M_{\max}\,c}{I} = \frac{26\times 10^6 \cdot 100}{66.67\times 10^6} = 39.0\text{ MPa}"
    )

    apoyos_ej = [{"tipo": "pasador", "x": 0.0}, {"tipo": "rodillo", "x": 4.0}]
    cargas_ej = [
        {"tipo": "puntual", "valor": -20.0, "x": 2.0},
        {"tipo": "distribuida", "valor": -6.0, "valor_fin": -6.0, "x_inicio": 2.0, "x_fin": 4.0},
    ]
    res_viga = calcular_viga_singularidad(
        longitud=4.0,
        apoyos=apoyos_ej,
        cargas=cargas_ej,
        seccion={"tipo": "rectangular", "b": 100.0, "h": 200.0},
        unidades="MPa",
        sy=250.0,
    )
    st.plotly_chart(
        crear_grafico_dcl_viga(
            longitud=4.0,
            apoyos=apoyos_ej,
            cargas=cargas_ej,
            reacciones=res_viga["reacciones"],
            unidades="MPa",
            x_crit=res_viga["punto_critico"]["x"],
        ),
        width="stretch",
        theme=None,
    )
    st.plotly_chart(crear_grafico_diagramas_v_m(res_viga), width="stretch", theme=None)

    st.warning(
        "**Errores típicos de examen:** (1) No cerrar una carga distribuida que termina en $x_2$ restando el término "
        "$-w\\langle x - x_2 \\rangle^0$; (2) asumir que el punto crítico siempre está en $M_{\\max}$ e ignorar vigas cortas o perfiles I donde domina el cortante en el alma."
    )
    _boton_ir_a_modulo("🎯 Practicar en Vigas y Ejes", "tut_go_vigas", modulo_vigas, on_navegar)


def _tutorial_cilindros_esferas(on_navegar: Callable[[str], None], modulo_cil: str) -> None:
    """Guía paso a paso con ejemplo ilustrado para recipientes a presión."""
    st.subheader("🛢️ Cómo resolver Cilindros y Esferas a Presión")
    st.markdown(
        "Antes de aplicar fórmulas, siempre debes comprobar la relación de esbeltez entre el radio interno $r_i$ y el espesor $t = r_o - r_i$."
    )

    st.markdown("#### Paso 1: Clasifica el recipiente ($r_i / t$)")
    st.latex(
        r"\frac{r_i}{t} \ge 10 \implies \text{Pared Delgada}, \qquad "
        r"\frac{r_i}{t} < 10 \implies \text{Pared Gruesa (Ecuaciones de Lamé)}"
    )

    st.markdown("#### Paso 2A: Pared Delgada ($r_i / t \\ge 10$)")
    st.latex(
        r"\text{Cilindro: }\;\sigma_\theta = \frac{(p_i - p_o)\,r_i}{t},\quad "
        r"\sigma_z = \frac{(p_i - p_o)\,r_i}{2t},\quad \sigma_r \approx 0"
    )
    st.latex(
        r"\text{Esfera: }\;\sigma_\theta = \sigma_\phi = \frac{(p_i - p_o)\,r_i}{2t},\quad \sigma_r \approx 0"
    )

    st.markdown("#### Paso 2B: Pared Gruesa — Ecuaciones de Lamé ($r_i / t < 10$)")
    st.latex(
        r"C_1 = \frac{p_i r_i^2 - p_o r_o^2}{r_o^2 - r_i^2}, \qquad "
        r"C_2 = \frac{(p_i - p_o)\,r_i^2 r_o^2}{r_o^2 - r_i^2}, \qquad "
        r"\sigma_\theta(r) = C_1 + \frac{C_2}{r^2}, \quad \sigma_r(r) = C_1 - \frac{C_2}{r^2}"
    )

    st.divider()
    st.markdown("### 📝 Ejemplo resuelto e ilustrado (Cilindro de pared gruesa — Lamé)")
    st.info(
        "**Enunciado:** Un cilindro hidráulico con tapas cerradas tiene $r_i = 4\\text{ in}$, $r_o = 6\\text{ in}$ "
        "y soporta una presión interna $p_i = 10\\text{ ksi}$ ($p_o = 0$). Calcula los esfuerzos máximos en la pared interna."
    )
    st.markdown("1. **Clasificación:** $t = 6 - 4 = 2\\text{ in} \\implies \\frac{r_i}{t} = \\frac{4}{2} = 2.0 < 10 \\implies$ **Pared Gruesa (Lamé)**.")
    st.markdown("2. **Constantes de Lamé y esfuerzos en $r = r_i = 4\\text{ in}$:**")
    st.latex(
        r"C_1 = \frac{10(4^2) - 0}{6^2 - 4^2} = \frac{160}{20} = 8.0\text{ ksi}, \qquad "
        r"C_2 = \frac{10(4^2)(6^2)}{20} = 288.0\text{ ksi}\cdot\text{in}^2"
    )
    st.latex(
        r"\sigma_\theta(4) = 8 + \frac{288}{16} = +26.0\text{ ksi}, \qquad "
        r"\sigma_r(4) = 8 - \frac{288}{16} = -10.0\text{ ksi}, \qquad \sigma_z = 8.0\text{ ksi}"
    )

    res_cil = calcular_cilindro_presion(
        r_i=4.0,
        r_o=6.0,
        p_i=10.0,
        p_o=0.0,
        extremos_cerrados=True,
        unidades="ksi",
        sy=60.0,
    )
    st.plotly_chart(crear_grafico_distribucion_cilindro(res_cil), width="stretch", theme=None)

    st.warning(
        "**Errores típicos de examen:** (1) Usar diámetro en vez de radio en $\\sigma_\\theta = p r / t$; "
        "(2) olvidar $\\sigma_r = -p_i$ en la pared interna cuando se evalúa Tresca o Von Mises en 3D."
    )
    _boton_ir_a_modulo("🎯 Practicar en Cilindros y Esferas", "tut_go_cil", modulo_cil, on_navegar)


def _tutorial_combinados_3d(on_navegar: Callable[[str], None], modulo_3d: str) -> None:
    """Guía paso a paso con ejemplo ilustrado para postes acodados y ménsulas en 3D."""
    st.subheader("🧊 Cómo resolver Esfuerzos Combinados en 3D (Postes y Ménsulas)")
    st.markdown(
        "Ideal para ejercicios espaciales tipo **Beer & Johnston Cap. 8** (postes en L o ejes con cargas inclinadas en $(x,y,z)$)."
    )

    st.markdown("#### Paso 1: Vector fuerza $\\vec{F}$ y producto vectorial $\\vec{M}_O = \\vec{r} \\times \\vec{F}$")
    st.latex(
        r"\vec{F} = F\,\frac{\vec{r}_{DE}}{\|\vec{r}_{DE}\|}, \qquad "
        r"\vec{F}_{\text{int}} = \sum \vec{F}_i, \qquad "
        r"\vec{M}_O = \sum \bigl(\vec{r}_i \times \vec{F}_i\bigr)"
    )

    st.markdown("#### Paso 2: Superposición en el punto $H$ y paso a Mohr 2D")
    st.latex(
        r"\sigma_H = \frac{F_a}{A} \pm \frac{M_1\,d_1}{I_1} \pm \frac{M_2\,d_2}{I_2}, \qquad "
        r"\tau_H = \tau_{\text{torsión}}(T) + \tau_{\text{cortante}}(V_1, V_2)"
    )

    st.divider()
    st.markdown("### 📝 Ejemplo resuelto e ilustrado (Beer & Johnston P8.73)")
    st.info(
        "**Enunciado:** Al poste circular $ABD$ ($D = 2.4\\text{ in}$) se le aplica en $D(6, 12, 0)\\text{ in}$ "
        "una fuerza de $2.8\\text{ kips}$ dirigida hacia $E(6, 0, -5)\\text{ in}$. "
        "Calcula los esfuerzos combinados en el punto $H$ ubicado en la cara $+z$ a $y = 4\\text{ in}$."
    )
    st.markdown("1. **Vector dirección $D \\to E$ (triángulo 5-12-13) y brazo $\\vec{r}_{HD}$ desde $O(0,4,0)$ hasta $D(6,12,0)$:**")
    st.latex(
        r"\vec{F} = 2.8\,\frac{(0, -12, -5)}{13} = (0,\; -2.585,\; -1.077)\text{ kips}, \qquad "
        r"\vec{r} = (6,\; 8,\; 0)\text{ in}"
    )
    st.markdown("2. **Momento interno en el corte $H$ ($\vec{M} = \vec{r} \times \vec{F}$):**")
    st.latex(
        r"\vec{M} = \begin{vmatrix}\hat{i}&\hat{j}&\hat{k}\\6&8&0\\0&-2.585&-1.077\end{vmatrix} "
        r"= (-8.615,\; 6.462,\; -15.508)\text{ kip}\cdot\text{in}"
    )
    st.markdown("3. **Esfuerzos en $H$ ($r = 1.2\\text{ in}$, $A = 4.524\\text{ in}^2$, $I = 1.629\\text{ in}^4$, $J = 3.257\\text{ in}^4$):**")
    st.latex(
        r"\sigma_H = \frac{F_y}{A} - \frac{M_x\,r}{I} = \frac{-2.585}{4.524} - \frac{8.615(1.2)}{1.629} \approx +5.78\text{ ksi}, \qquad "
        r"\tau_H = \frac{T\,r}{J} = \frac{6.462(1.2)}{3.257} \approx 2.38\text{ ksi}"
    )

    res_3d = calcular_combinados_3d(
        eje_corte="+y",
        origen_corte=(0.0, 4.0, 0.0),
        seccion={"tipo": "circular_maciza", "d": 2.4},
        cargas=[
            {
                "etiqueta": "Fuerza F (D -> E)",
                "modo": "direccion",
                "magnitud": 2.8,
                "punto_aplicacion": [6.0, 12.0, 0.0],
                "punto_destino": [6.0, 0.0, -5.0],
            }
        ],
        punto_h={"angulo_deg": 0.0, "etiqueta": "Punto H (+z)"},
        tramos=[
            {"inicio": [0.0, 0.0, 0.0], "fin": [0.0, 12.0, 0.0], "etiqueta": "Poste AB"},
            {"inicio": [0.0, 12.0, 0.0], "fin": [6.0, 12.0, 0.0], "etiqueta": "Brazo BD"},
        ],
        unidades="ksi",
    )
    st.plotly_chart(crear_grafico_esquema_3d(res_3d), width="stretch", theme=None)

    st.warning(
        "**Errores típicos de examen:** (1) Invertir $\\vec{r} \\times \\vec{F}$ como $\\vec{F} \\times \\vec{r}$ (cambia todos los signos del momento); "
        "(2) olvidar que el cortante transversal $VQ/It$ es cero en los extremos donde la flexión es máxima, pero máximo en el eje neutro."
    )
    _boton_ir_a_modulo("🎯 Practicar en Combinados 3D", "tut_go_3d", modulo_3d, on_navegar)


def _tutorial_falla_y_kt(on_navegar: Callable[[str], None], modulo_mohr: str) -> None:
    """Guía rápida con ejemplo ilustrado para falla estática y concentradores Kt/Kts."""
    st.subheader("🛡️ Cómo elegir Criterio de Falla Estática y Concentradores $K_t, K_{ts}$")
    st.markdown(
        "Elegir la teoría correcta depende de si el material es **dúctil** (aceros, aluminio) o **frágil** (hierro fundido gris)."
    )

    st.markdown("#### 1. Materiales Dúctiles ($S_y$) vs. Frágiles ($S_{ut}, S_{uc}$)")
    st.latex(
        r"\text{Von Mises: }\;\sigma' = \sqrt{\sigma_1^2 - \sigma_1\sigma_2 + \sigma_2^2}, \qquad "
        r"\text{Tresca: }\;\sigma_T = \max(|\sigma_1 - \sigma_2|, |\sigma_1|, |\sigma_2|)"
    )
    st.latex(
        r"\text{Mohr-Coulomb Frágil (Q-IV): }\;\frac{\sigma_1}{S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}, \qquad "
        r"\text{Mohr Modificado (}|\sigma_2|>\sigma_1\text{): }\;\frac{(S_{uc}-S_{ut})\sigma_1}{S_{uc}S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}"
    )

    st.divider()
    st.markdown("### 📝 Ejemplo resuelto e ilustrado (Hierro Fundido ASTM No. 30 con concentrador $K_t$)")
    st.info(
        "**Enunciado:** Una pieza de Hierro Fundido ASTM No. 30 ($S_{ut} = 31\\text{ ksi}$, $S_{uc} = 109\\text{ ksi}$) "
        "tiene esfuerzos nominales $\\sigma_1 = 10\\text{ ksi}$ y $\\sigma_2 = -30\\text{ ksi}$ en una zona con agujero ($K_t = 1.5$)."
    )
    st.markdown("1. **Esfuerzos efectivos por concentrador (crítico en material frágil):**")
    st.latex(
        r"\sigma_{1,\text{eff}} = 1.5(10) = 15.0\text{ ksi}, \qquad \sigma_{2,\text{eff}} = 1.5(-30) = -45.0\text{ ksi}"
    )
    st.markdown("2. **Comparación en Cuadrante IV ($|\\sigma_2| = 45 > \\sigma_1 = 15$):**")
    st.latex(
        r"n_{\text{MC-Frágil}} = \frac{1}{\frac{15}{31} - \frac{-45}{109}} = 1.115, \qquad "
        r"n_{\text{Mohr Mod.}} = \frac{1}{\frac{(109 - 31)(15)}{109(31)} - \frac{-45}{109}} = 1.318"
    )

    res_falla = calcular_mohr_2d(
        sigma_x=10.0,
        sigma_y=-30.0,
        tau_xy=0.0,
        sy=None,
        unidades="ksi",
        kt=1.5,
        kts=1.0,
        sut=31.0,
        suc=109.0,
        tipo_material="fragil",
    )
    fig_env = crear_grafico_envolvente_falla(res_falla)
    if fig_env is not None:
        st.plotly_chart(fig_env, width="stretch", theme=None)

    _boton_ir_a_modulo("🎯 Probar criterios y Kt en Mohr 2D", "tut_go_falla", modulo_mohr, on_navegar)


def renderizar_modulo_tutoriales(
    on_navegar: Callable[[str], None],
    modulo_mohr: str,
    modulo_cilindros: str,
    modulo_vigas: str,
    modulo_3d: str,
) -> None:
    """Renderiza el centro de tutoriales paso a paso de MecánikLab (0 tokens)."""
    st.caption(
        "Guías prácticas de estudio (100% locales · 0 tokens) · Recetas paso a paso, ejemplos resueltos e ilustrados, "
        "errores frecuentes de examen y acceso directo al simulador de cada tema."
    )

    tabs = st.tabs(
        [
            "⚙️ Círculo de Mohr 2D",
            "📏 Vigas y Ejes",
            "🛢️ Cilindros y Esferas",
            "🧊 Combinados 3D",
            "🛡️ Falla y Concentradores",
        ]
    )

    with tabs[0]:
        _tutorial_circulo_mohr(on_navegar, modulo_mohr)
    with tabs[1]:
        _tutorial_vigas_ejes(on_navegar, modulo_vigas)
    with tabs[2]:
        _tutorial_cilindros_esferas(on_navegar, modulo_cilindros)
    with tabs[3]:
        _tutorial_combinados_3d(on_navegar, modulo_3d)
    with tabs[4]:
        _tutorial_falla_y_kt(on_navegar, modulo_mohr)
