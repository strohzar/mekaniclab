"""Módulo educativo de tutoriales paso a paso para principiantes en MecánikLab.

Diseñado sin asumir conocimientos previos: cada tema parte de la intuición física,
define sus símbolos y unidades, muestra una receta ordenada, desarrolla el ejemplo
completo sin saltarse álgebra y explica cómo leer cada gráfico determinista.
"""

from __future__ import annotations

from typing import Callable

import streamlit as st

from core.cilindros import calcular_cilindro_presion
from core.combinados_3d import calcular_combinados_3d
from core.mohr import calcular_mohr_2d
from core.vigas import calcular_viga_singularidad
from ui.graficos import (
    crear_grafico_circulo_mohr,
    crear_grafico_concentrador_chaflan,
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
    """Guía desde cero para entender, dibujar y leer el Círculo de Mohr 2D."""
    st.subheader("⚙️ Círculo de Mohr 2D desde cero")

    st.markdown("#### 💡 1. Intuición física (sin fórmulas)")
    st.markdown(
        "- **Esfuerzo normal ($\\sigma$):** imagina tomar un borrador de goma. Si lo **estiras** por sus extremos, "
        "los átomos intentan separarse (**tracción**, signo $+$). Si lo **aplastas**, se aprietan entre sí (**compresión**, signo $-$).\n"
        "- **Esfuerzo cortante ($\\tau$):** imagina una **baraja de cartas** sobre la mesa y empujas la carta superior "
        "hacia un lado mientras la mesa frena la de abajo. Las capas intentan **resbalar** una sobre otra, como unas **tijeras** cortando papel.\n"
        "- **¿Por qué giramos un cuadrito?** Un material casi nunca falla exactamente en dirección horizontal o vertical; "
        "suele agrietarse en planos inclinados (como una viga de madera o una tiza torcida que se parte a $45^\\circ$). "
        "El **Círculo de Mohr** es un mapa visual que te deja ver de un vistazo qué pasa en *todos* los ángulos de corte posibles sin repetir fórmulas trigonométricas una y otra vez."
    )

    st.markdown("#### 🔤 2. Diccionario de símbolos y unidades")
    st.markdown(
        "| Símbolo | Significado en palabras simples | Unidades comunes |\n"
        "|---|---|---|\n"
        "| $\\sigma_x,\\;\\sigma_y$ | Empuje o estirón perpendicular en las caras horizontal ($x$) y vertical ($y$). $+$ tracción, $-$ compresión. | $\\text{MPa}$, $\\text{ksi}$, $\\text{psi}$ |\n"
        "| $\\tau_{xy}$ | Fuerza de resbalamiento paralela a las caras. Positivo si en la cara derecha ($+x$) apunta **hacia arriba**. | $\\text{MPa}$, $\\text{ksi}$, $\\text{psi}$ |\n"
        "| $\\theta$ | Ángulo real que giras el corte dentro de la pieza física ($+$ antihorario). | Grados ($^\\circ$) |\n"
        "| $\\sigma_{\\text{prom}},\\;R$ | Centro horizontal y radio del círculo de Mohr (también coincide con $\\tau_{\\max,\\text{plano}}$). | $\\text{MPa}$, $\\text{ksi}$ |\n"
        "| $\\sigma_1,\\;\\sigma_2$ | **Esfuerzos principales:** el mayor estirón posible ($\\sigma_1$) y el mínimo/mayor compresión ($\\sigma_2$) donde el cortante desaparece. | $\\text{MPa}$, $\\text{ksi}$ |\n"
        "| $\\theta_{p1},\\;\\theta_s$ | Ángulo donde ocurren los esfuerzos principales ($\\theta_{p1}$) y el cortante máximo en el plano ($\\theta_s$). | Grados ($^\\circ$) |"
    )

    with st.container(border=True):
        st.markdown("#### 🔍 Tres claves visuales para entender el círculo sin memorizar")
        st.markdown(
            "1. **¿Por qué el ángulo se duplica ($2\\theta$)?** En el cuadrito físico, la cara $X$ (derecha) y la cara $Y$ (arriba) "
            "están a **$90^\\circ$** entre sí. Pero en el Círculo de Mohr, esas dos caras representan extremos opuestos de un mismo diámetro, "
            "es decir, están separadas **$180^\\circ$** ($2 \\times 90^\\circ$). Por eso cualquier giro $\\theta$ en la pieza real equivale a girar **$2\\theta$** en el círculo.\n"
            "2. **¿Tracción o compresión?** Todo punto a la **derecha** del eje vertical ($\\sigma > 0$) está en **tracción**; todo punto a la **izquierda** ($\\sigma < 0$) está en **compresión**.\n"
            "3. **Cómo leer a ojo los valores máximos:** una vez trazado el círculo, el borde **más a la derecha** es siempre $\\sigma_1$ (donde $\\tau = 0$), "
            "el borde **más a la izquierda** es $\\sigma_2$ (donde $\\tau = 0$), y el punto **más alto o más bajo** tiene altura igual al radio $R = \\tau_{\\max,\\text{plano}}$."
        )

    st.markdown("#### 🧭 3. Paso a paso desde cero")
    st.markdown(
        "1. **Lee los signos de tu cuadrito:** flecha que *sale* de la cara $\\to +$; flecha que *entra* $\\to -$. "
        "En la cara derecha ($+x$), flecha cortante hacia arriba $\\to \\tau_{xy} > 0$ (si apunta abajo, $\\tau_{xy} < 0$).\n"
        "2. **Dibuja los dos puntos opuestos:** eje horizontal $\\sigma$ (derecha $+$) y eje vertical $\\tau$ (**positivo hacia abajo** en convención Beer/Hibbeler). "
        "Marca $X = (\\sigma_x, \\tau_{xy})$ y $Y = (\\sigma_y, -\\tau_{xy})$.\n"
        "3. **Encuentra el centro $C$ y el radio $R$:** $C$ es el punto medio en $\\sigma$, y $R$ se saca por Pitágoras formando un triángulo rectángulo."
    )
    st.latex(
        r"\sigma_{\text{prom}} = \frac{\sigma_x + \sigma_y}{2}, \qquad "
        r"R = \sqrt{\left(\frac{\sigma_x - \sigma_y}{2}\right)^2 + \tau_{xy}^2}"
    )
    st.latex(
        r"\sigma_1 = \sigma_{\text{prom}} + R, \qquad \sigma_2 = \sigma_{\text{prom}} - R, \qquad "
        r"2\theta_{p1} = \operatorname{atan2}\!\left(2\tau_{xy},\; \sigma_x - \sigma_y\right)"
    )

    st.divider()
    st.markdown("### 📝 4. Ejemplo guiado paso a paso (Beer & Johnston)")
    st.info(
        "**Enunciado:** Un punto de una pieza tiene tracción horizontal $\\sigma_x = +50\\text{ MPa}$, "
        "compresión vertical $\\sigma_y = -10\\text{ MPa}$ y cortante $\\tau_{xy} = +40\\text{ MPa}$ (hacia arriba en la cara derecha). "
        "Calcula los esfuerzos principales, el plano principal y los esfuerzos al rotar $\\theta = +30^\\circ$ (antihorario)."
    )

    st.markdown("**Paso A · Ubicar el centro y las coordenadas de las caras $X$ e $Y$:**")
    st.latex(
        r"\sigma_{\text{prom}} = \frac{50 + (-10)}{2} = \frac{40}{2} = 20.0\text{ MPa}"
    )
    st.latex(
        r"X = (\sigma_x,\; \tau_{xy}) = (50,\; +40)\text{ MPa}, \qquad "
        r"Y = (\sigma_y,\; -\tau_{xy}) = (-10,\; -40)\text{ MPa}"
    )

    st.markdown("**Paso B · Calcular los catetos del triángulo y el radio $R$:**")
    st.latex(
        r"a = \frac{\sigma_x - \sigma_y}{2} = \frac{50 - (-10)}{2} = \frac{60}{2} = 30.0\text{ MPa}, \qquad "
        r"b = \tau_{xy} = 40.0\text{ MPa}"
    )
    st.latex(
        r"R = \sqrt{30^2 + 40^2} = \sqrt{900 + 1600} = \sqrt{2500} = 50.0\text{ MPa}"
    )

    st.markdown("**Paso C · Leer $\\sigma_1$, $\\sigma_2$ y $\\tau_{\\max,\\text{plano}}$ directamente desde el centro:**")
    st.latex(
        r"\sigma_1 = 20 + 50 = +70.0\text{ MPa (tracción)}, \qquad "
        r"\sigma_2 = 20 - 50 = -30.0\text{ MPa (compresión)}, \qquad "
        r"\tau_{\max,\text{plano}} = R = 50.0\text{ MPa}"
    )

    st.markdown("**Paso D · Orientación del plano principal ($\\theta_{p1}$) y del plano rotado $\\theta = +30^\\circ$:**")
    st.latex(
        r"2\theta_{p1} = \operatorname{atan2}(2\cdot 40,\; 50 - (-10)) = \operatorname{atan2}(80,\; 60) = 53.13^\circ "
        r"\implies \theta_{p1} = \frac{53.13^\circ}{2} = +26.57^\circ"
    )
    st.markdown(
        "Al girar la pieza $\\theta = +30^\\circ$, en el círculo giramos **$2\\theta = 60^\\circ$** "
        "($\\cos 60^\\circ = 0.5000$, $\\sin 60^\\circ = 0.8660$):"
    )
    st.latex(
        r"\sigma_{x'} = 20 + 30(0.5000) + 40(0.8660) = 20 + 15.0 + 34.64 = +69.64\text{ MPa}"
    )
    st.latex(
        r"\sigma_{y'} = 20 - 30(0.5000) - 40(0.8660) = 20 - 15.0 - 34.64 = -29.64\text{ MPa}"
    )
    st.latex(
        r"\tau_{x'y'} = -30(0.8660) + 40(0.5000) = -25.98 + 20.0 = -5.98\text{ MPa}"
    )

    res_ej = calcular_mohr_2d(50.0, -10.0, 40.0, theta_deg=30.0, sy=250.0, unidades="MPa")
    col_g1, col_g2 = st.columns([3, 2])
    with col_g1:
        st.plotly_chart(crear_grafico_circulo_mohr(res_ej), width="stretch", theme=None)
        st.markdown(
            "**👀 Qué debes mirar en el Círculo de Mohr:**\n"
            "- La línea que une **X** y **Y** pasa exactamente por el centro **C = (20, 0)**.\n"
            "- El punto azul **σ₁** (+70 MPa) y el punto rojo **σ₂** (-30 MPa) tocan el eje horizontal ($\\tau = 0$): ahí no hay cortante.\n"
            "- Como el eje $\\tau$ crece hacia abajo, el punto **X = (50, +40)** aparece en la mitad inferior y al girar $60^\\circ$ antihorario queda casi pegado a $\\sigma_1$ ($\\sigma_{x'}=69.64$ MPa)."
        )
    with col_g2:
        st.plotly_chart(crear_grafico_elemento_diferencial(res_ej), width="stretch", theme=None)
        st.markdown(
            "**👀 Qué debes mirar en el elemento rotado:**\n"
            "- Las flechas **azules salientes** en $x'$ ($+69.64$ MPa) muestran tracción y las **rojas entrantes** en $y'$ ($-29.64$ MPa) compresión.\n"
            "- Las flechas **ámbar** de cortante ($\\tau_{x'y'} = -5.98$ MPa) son muy pequeñas porque $30^\\circ$ está muy cerca del ángulo principal $\\theta_{p1} = 26.57^\\circ$."
        )

    st.warning(
        "**⚠️ Errores típicos de principiante:**\n"
        "- **Confundir $\\theta$ con $2\\theta$:** si en el círculo mides $53.13^\\circ$, en la pieza física solo debes girar la mitad ($26.57^\\circ$).\n"
        "- **Poner mal el signo de $\\tau_{xy}$:** recuerda mirar únicamente la cara derecha ($+x$): arriba es $+$, abajo es $-$.\n"
        "- **Olvidar la tercera dimensión $\\sigma_3 = 0$:** si $\\sigma_1 = +40$ MPa y $\\sigma_2 = +10$ MPa (ambos positivos), en 2D el radio parece $(40-10)/2 = 15$ MPa, "
        "pero en realidad el plano libre tiene $\\sigma_3 = 0$, así que el cortante máximo absoluto vale $(40-0)/2 = 20$ MPa."
    )
    _boton_ir_a_modulo("🎯 Practicar en Mohr 2D", "tut_go_mohr", modulo_mohr, on_navegar)


def _tutorial_vigas_ejes(on_navegar: Callable[[str], None], modulo_vigas: str) -> None:
    """Guía profunda desde cero para Vigas, Ejes y Funciones de Singularidad de Macaulay."""
    st.subheader("📏 Vigas, Ejes y Funciones de Singularidad desde cero")

    st.markdown("#### 💡 1. Intuición física (sin fórmulas)")
    st.markdown(
        "- **Momento flector ($M$):** toma una **regla escolar** por los extremos y dóblala hacia abajo como una sonrisa. "
        "La cara de **arriba se arruga** (se comprime), la cara de **abajo se estira** (se tracciona) y justo a la mitad hay una línea que ni se estira ni se encoge: el **eje neutro**.\n"
        "- **Fuerza cortante ($V$):** imagina cortar la viga en dos con unas **tijeras** gigantes; $V(x)$ mide qué tan fuerte intenta resbalar hacia arriba o abajo la mitad izquierda respecto a la derecha.\n"
        "- **Fuerza axial ($N$) y par torsor ($T$):** $N$ es como jalar o empujar una barra de acero a lo largo de su eje; $T$ es como **exprimir una toalla** retorciéndola con ambas manos.\n"
        "- **¿Por qué usamos Macaulay?** En el método tradicional, si una viga tiene 3 cargas distintas, tendrías que hacer 3 o 4 cortes y escribir 4 pares de ecuaciones distintas. "
        "**Macaulay** inventa un «interruptor matemático» para escribir **una sola ecuación continua** de $x=0$ a $x=L$."
    )

    st.markdown("#### 🔤 2. Diccionario de símbolos y unidades")
    st.markdown(
        "| Símbolo | Significado en palabras simples | Unidades comunes |\n"
        "|---|---|---|\n"
        "| $x$ | Distancia medida desde el extremo izquierdo de la viga ($x=0$) hasta el corte. | $\\text{m}$, $\\text{ft}$ |\n"
        "| $a,\\;b$ | Posición donde empieza ($a$) o termina ($b$) una carga o apoyo. | $\\text{m}$, $\\text{ft}$ |\n"
        "| $\\langle x - a \\rangle^n$ | **Paréntesis de Macaulay:** vale $0$ si $x < a$ (apagado) y $(x-a)^n$ si $x \\ge a$ (encendido). | $\\text{m}^n$ |\n"
        "| $P,\\;w$ | Carga puntual concentrada ($P$) y carga repartida por metro ($w$). Negativa ($-$) si apunta hacia abajo. | $\\text{kN}$, $\\text{kN/m}$ (o $\\text{kip},\\text{kip/ft}$) |\n"
        "| $V(x),\\;M(x)$ | Fuerza cortante interna y momento flector interno en la posición $x$. | $\\text{kN}$, $\\text{kN}\\cdot\\text{m}$ |\n"
        "| $I,\\;c$ | Momento de inercia (rigidez geométrica al doblado) y distancia del eje neutro a la fibra externa. | $\\text{mm}^4$, $\\text{mm}$ |"
    )

    with st.container(border=True):
        st.markdown("#### 🔌 El secreto de Macaulay: el paréntesis $\\langle x - a \\rangle^n$ es un INTERRUPTOR")
        st.latex(
            r"\langle x - a \rangle^n = \begin{cases} "
            r"0 & \text{si } x < a \quad\text{(interruptor APAGADO: todavía no pasas por la carga)} \\ "
            r"(x - a)^n & \text{si } x \ge a \quad\text{(interruptor ENCENDIDO: ya pasaste por } a\text{)}"
            r"\end{cases}"
        )
        st.markdown(
            "**Mini-demostración práctica:** supón que tienes el término $-20\\langle x - 2 \\rangle^1\\text{ [kN}\\cdot\\text{m]}$ "
            "(interruptor ubicado en $a = 2\\text{ m}$):\n"
            "- Si evalúas **antes** del interruptor, por ejemplo en $x = 1\\text{ m}$: como $1 < 2$, el paréntesis queda **APAGADO** $\\implies -20(0) = 0\\text{ kN}\\cdot\\text{m}$ "
            "*(¡nunca evalúes $(1 - 2) = -1$ dentro de $\\langle\\cdot\\rangle$!)*. \n"
            "- Si evalúas **después** del interruptor, por ejemplo en $x = 3\\text{ m}$: como $3 \\ge 2$, el paréntesis se **ENCIENDE** como un paréntesis normal $\\implies -20(3 - 2)^1 = -20\\text{ kN}\\cdot\\text{m}$.\n"
            "- **Regla cuando el exponente es $0$:** cualquier cosa encendida elevada a la cero vale **$1$** ($\\langle x - a \\rangle^0 = 1$ si $x \\ge a$, generando un **salto vertical**)."
        )

    st.markdown("#### 🧭 3. Paso a paso desde cero (la receta infalible)")
    st.markdown(
        "1. **Dibuja el DCL completo y halla las reacciones en los apoyos** usando $\\sum F_y = 0$, $\\sum M_A = 0$, $\\sum F_x = 0$ y $\\sum T_x = 0$.\n"
        "2. **Recorre la viga de izquierda ($x=0$) a derecha ($x=L$):** cada fuerza, reacción o momento que encuentres agrega un término en Macaulay.\n"
        "3. **Verifica la dirección:** hacia arriba $+y$, hacia abajo $-y$, momento concentrado antihorario $+M_0$ (salta $-M_0$ en $M$).\n"
        "4. **Evalúa $V(x)$ y $M(x)$ en puntos clave** (apoyos, donde empiezan/terminan cargas y donde $V(x)=0$) y calcula $\\sigma, \\tau$ en la sección."
    )

    st.markdown("#### 📦 4. Cómo funciona CADA tipo de carga (intuición + ecuaciones + mini-ejemplo)")
    st.markdown(
        "Convención usada por el simulador: fuerzas hacia arriba $+y$, momento aplicado antihorario (CCW) $+M_0$, "
        "$V(x) = \\int q(x)\\,dx$ y $M(x) = \\int V(x)\\,dx$:"
    )

    with st.expander("1️⃣ Carga puntual: P hacia abajo en x = a (ej. P = 20 kN en a = 2 m)", expanded=True):
        st.markdown(
            "**Intuición:** hasta llegar a $x = 2\\text{ m}$ la viga ni se entera de esa carga. Justo al cruzar $x = 2\\text{ m}$, "
            "el cortante **cae de golpe** $-20\\text{ kN}$ (escalón $\\langle x-2 \\rangle^0$) y a partir de ahí el momento empieza a doblarse en línea recta (rampa $\\langle x-2 \\rangle^1$)."
        )
        st.latex(
            r"q(x) = -P\langle x - a \rangle^{-1} \;\implies\; "
            r"V_P(x) = -P\langle x - a \rangle^{0} \;\implies\; "
            r"M_P(x) = -P\langle x - a \rangle^{1}"
        )
        st.markdown(
            "**Mini-ejemplo ($P = 20\\text{ kN}$ hacia abajo en $a = 2\\text{ m}$):** "
            "en $x = 1\\text{ m}$ ($1 < 2$, apagado) $\\to V_P = 0,\\; M_P = 0$. "
            "En $x = 3\\text{ m}$ ($3 \\ge 2$, encendido) $\\to V_P = -20(1) = -20\\text{ kN}$ y $M_P = -20(3-2)^1 = -20\\text{ kN}\\cdot\\text{m}$."
        )

    with st.expander("2️⃣ Momento concentrado: M₀ aplicado en x = a (ej. M₀ = +12 kN·m CCW en a = 1.5 m)", expanded=True):
        st.markdown(
            "**Intuición:** imagina soldar una palanca a la viga en $x = 1.5\\text{ m}$ y darle un tirón de giro puro sin empujar arriba ni abajo. "
            "Como no hay fuerza vertical neta, **$V(x)$ NO cambia nada**, pero $M(x)$ sufre un **salto vertical instantáneo** en $x = 1.5\\text{ m}$."
        )
        st.latex(
            r"q(x) = -M_0\langle x - a \rangle^{-2} \;\implies\; "
            r"V_{M_0}(x) = 0 \;\implies\; "
            r"M_{M_0}(x) = -M_0\langle x - a \rangle^{0}"
        )
        st.markdown(
            "**Mini-ejemplo ($M_0 = +12\\text{ kN}\\cdot\\text{m}$ antihorario en $a = 1.5\\text{ m}$):** "
            "en $x = 1.0\\text{ m}$ (apagado) $\\to M_{M_0} = 0$. "
            "En $x = 2.5\\text{ m}$ (encendido) $\\to V_{M_0} = 0$ y $M_{M_0} = -12\\langle 2.5 - 1.5 \\rangle^0 = -12\\text{ kN}\\cdot\\text{m}$."
        )

    with st.expander("3️⃣ Carga distribuida uniforme: w de x = a hasta x = b (ej. w = 5 kN/m de 2 m a 4 m)", expanded=True):
        st.markdown(
            "**Intuición:** como el paréntesis $\\langle x - a \\rangle$ nunca se apaga solo una vez que pasa de $a$, si pones solo $-w\\langle x-2 \\rangle^0$ "
            "la lluvia de fuerza seguiría hasta el infinito. Para detener la carga en $x = 4\\text{ m}$, **enciendes en $b=4\\text{ m}$ una carga igual pero hacia arriba ($+w\\langle x-4 \\rangle^0$)** que cancela exactamente a la primera de $4\\text{ m}$ en adelante."
        )
        st.latex(
            r"q(x) = -w\bigl(\langle x - a \rangle^{0} - \langle x - b \rangle^{0}\bigr) \;\implies\; "
            r"V_w(x) = -w\bigl(\langle x - a \rangle^{1} - \langle x - b \rangle^{1}\bigr) \;\implies\; "
            r"M_w(x) = -\frac{w}{2}\bigl(\langle x - a \rangle^{2} - \langle x - b \rangle^{2}\bigr)"
        )
        st.markdown(
            "**Mini-ejemplo ($w = 5\\text{ kN/m}$ de $a=2\\text{ m}$ a $b=4\\text{ m}$, resultante total $= 5\\times 2 = 10\\text{ kN}$):**\n"
            "- En $x = 1\\text{ m}$ (ambos apagados): $V_w = 0,\\; M_w = 0$.\n"
            "- En $x = 3\\text{ m}$ (solo $a=2$ encendido): $V_w = -5(3-2) = -5\\text{ kN}$, $M_w = -2.5(3-2)^2 = -2.5\\text{ kN}\\cdot\\text{m}$.\n"
            "- En $x = 5\\text{ m}$ (ambos encendidos): $V_w = -5[(5-2) - (5-4)] = -5(3-1) = -10\\text{ kN}$ *(constante = carga total!)* y "
            "$M_w = -2.5[(5-2)^2 - (5-4)^2] = -2.5(9-1) = -20\\text{ kN}\\cdot\\text{m}$ *(igual a $-10\\text{ kN} \\times 2\\text{ m}$ desde su centroide en $x=3$)*."
        )

    with st.expander("4️⃣ Carga triangular / rampa creciente: 0 en a hasta w₀ hacia abajo en b (ej. 0 a 12 kN/m de 1 m a 4 m)", expanded=True):
        st.markdown(
            "**Intuición:** la fuerza crece linealmente con pendiente $m = \\frac{-w_0}{b-a} = \\frac{-12}{3} = -4\\text{ kN/m}^2$. "
            "Al llegar a $b = 4\\text{ m}$, para apagar la rampa tienes que hacer **dos cosas**: "
            "restar otra rampa igual desde $b$ (para que deje de inclinarse) y sumar el escalón $+w_0\\langle x-b \\rangle^0$ (para bajar la altura de $12\\text{ kN/m}$ de golpe a cero). "
            "Al integrar dos veces, $V(x)$ resulta una **parábola (grado 2)** y $M(x)$ una **cúbica (grado 3)**."
        )
        st.latex(
            r"q(x) = m\langle x - a \rangle^{1} - m\langle x - b \rangle^{1} + w_0\langle x - b \rangle^{0}"
        )
        st.latex(
            r"V_{\text{tri}}(x) = \frac{m}{2}\langle x - a \rangle^{2} - \frac{m}{2}\langle x - b \rangle^{2} + w_0\langle x - b \rangle^{1}, \qquad "
            r"M_{\text{tri}}(x) = \frac{m}{6}\langle x - a \rangle^{3} - \frac{m}{6}\langle x - b \rangle^{3} + \frac{w_0}{2}\langle x - b \rangle^{2}"
        )
        st.markdown(
            "**Mini-ejemplo ($a=1\\text{ m}, b=4\\text{ m}, w_0=12\\text{ kN/m}, m=-4$):** "
            "en $x = 0.5\\text{ m}$ (apagado) $\\to V_{\\text{tri}} = 0$. "
            "En $x = 3\\text{ m}$ (solo $a=1$ encendido) $\\to V_{\\text{tri}} = \\frac{-4}{2}(3-1)^2 = -8.0\\text{ kN}$ y "
            "$M_{\\text{tri}} = \\frac{-4}{6}(3-1)^3 = -5.33\\text{ kN}\\cdot\\text{m}$."
        )

    with st.expander("5️⃣ Carga axial N(x) (estirar o empujar a lo largo del eje)", expanded=False):
        st.markdown(
            "**Intuición:** en lugar de doblar la barra, una fuerza horizontal $F_x$ la estira o aplasta uniformemente en toda su área transversal $A$."
        )
        st.latex(r"\sigma_{\text{axial}}(x) = \frac{N(x)}{A}")
        st.markdown(
            "**Mini-ejemplo:** barra de área $A = 1000\\text{ mm}^2$ empotrada en $x=0$ con fuerza axial $+30\\text{ kN}$ en el extremo $x=2\\text{ m}$: "
            "en cualquier punto $0 < x < 2$, $N(x) = +30\\text{ kN} = 30\\,000\\text{ N} \\implies \\sigma = \\frac{30\\,000}{1000} = +30.0\\text{ MPa}$ (tracción uniforme)."
        )

    with st.expander("6️⃣ Par torsor T(x) (torcer un eje o flecha de transmisión)", expanded=False):
        st.markdown(
            "**Intuición:** es el esfuerzo de una llave apretando un perno o una polea girando un eje. "
            "En el centro del eje ($r=0$) el cortante es $0$, y en la superficie exterior ($r = d/2$) alcanza su máximo."
        )
        st.latex(r"\tau_{\text{torsión}}(x) = \frac{T(x)\,r}{J}, \qquad J = \frac{\pi d^4}{32}\text{ (eje circular macizo)}")
        st.markdown(
            "**Mini-ejemplo:** eje macizo de diámetro $d = 50\\text{ mm}$ ($r = 25\\text{ mm}$, $J = \\frac{\\pi(50)^4}{32} = 613\\,592\\text{ mm}^4$) "
            "con un torque $T = 1.5\\text{ kN}\\cdot\\text{m} = 1.5\\times 10^6\\text{ N}\\cdot\\text{mm}$ aplicado en $a = 1.5\\text{ m}$: "
            "antes del torque donde $T(x)=1.5\\text{ kN}\\cdot\\text{m}$ se tiene $\\tau = \\frac{1.5\\times 10^6 \\times 25}{613\\,592} = 61.12\\text{ MPa}$; "
            "después de cerrarse el torque, $T(x)=0 \\implies \\tau = 0$."
        )

    st.divider()
    st.markdown("### 📝 5. Ejemplo completo resuelto punto por punto (Viga mixta)")
    st.info(
        "**Enunciado:** Viga simplemente apoyada de $L = 4\\text{ m}$ (pasador en $A: x=0$, rodillo en $B: x=4\\text{ m}$), "
        "sección rectangular $b = 100\\text{ mm}, h = 200\\text{ mm}$. Soporta una carga puntual $P = 20\\text{ kN}$ hacia abajo en $x = 2\\text{ m}$ "
        "y una carga distribuida uniforme $w = 6\\text{ kN/m}$ hacia abajo de $x = 2\\text{ m}$ a $x = 4\\text{ m}$."
    )

    st.markdown("**1. Reacciones en los apoyos (paso a paso):**")
    st.markdown(
        "La carga distribuida de $6\\text{ kN/m}$ sobre un tramo de $2\\text{ m}$ equivale a una fuerza total de $6 \\times 2 = 12\\text{ kN}$ "
        "concentrada en su punto medio ($x = 3\\text{ m}$). Tomando momentos respecto a $A$ ($x = 0$):"
    )
    st.latex(
        r"\sum M_A = 0:\; R_B(4) - 20(2) - 12(3) = 0 \implies 4R_B = 40 + 36 = 76 \implies R_B = 19.0\text{ kN}"
    )
    st.latex(
        r"\sum F_y = 0:\; R_A + 19.0 - 20 - 12 = 0 \implies R_A = 32 - 19 = 13.0\text{ kN}"
    )

    st.markdown("**2. Ecuaciones completas de singularidad ($0 \\le x \\le 4\\text{ m}$):**")
    st.latex(
        r"V(x) = 13\langle x \rangle^{0} - 20\langle x - 2 \rangle^{0} - 6\langle x - 2 \rangle^{1} + 19\langle x - 4 \rangle^{0}\;\text{ [kN]}"
    )
    st.latex(
        r"M(x) = 13\langle x \rangle^{1} - 20\langle x - 2 \rangle^{1} - 3\langle x - 2 \rangle^{2}\;\text{ [kN}\cdot\text{m]}"
    )
    st.caption("Nota: la carga distribuida termina justo en x = 4 m (el extremo), por eso el término de cierre en x = 4 queda fuera del dominio interno x < 4.")

    st.markdown("**3. Construcción punto por punto (tabla de interruptores):**")
    st.markdown(
        "| Posición $x$ | Términos encendidos | Cálculo de $V(x)$ [kN] | Cálculo de $M(x)$ [kN·m] |\n"
        "|---|---|---|---|\n"
        "| $x = 0^+$ m | Solo $\\langle x \\rangle$ | $13(1) = +13.0$ | $13(0) = 0.0$ |\n"
        "| $x = 1$ m | Solo $\\langle x \\rangle$ | $13(1) = +13.0$ | $13(1) = +13.0$ |\n"
        "| $x = 2^-$ m (justo antes de $P$) | Solo $\\langle x \\rangle$ | $13(1) = +13.0$ | $13(2) = +26.0$ |\n"
        "| $x = 2^+$ m (justo después de $P$) | $\\langle x \\rangle$ y $\\langle x-2 \\rangle$ | $13 - 20(1) - 6(0) = -7.0$ | $13(2) - 20(0) - 3(0)^2 = +26.0$ |\n"
        "| $x = 3$ m (en la mitad de $w$) | $\\langle x \\rangle$ y $\\langle x-2 \\rangle$ | $13 - 20 - 6(3-2) = -13.0$ | $13(3) - 20(1) - 3(1)^2 = 39 - 20 - 3 = +16.0$ |\n"
        "| $x = 4^-$ m (justo antes de $B$) | $\\langle x \\rangle$ y $\\langle x-2 \\rangle$ | $13 - 20 - 6(4-2) = -19.0$ | $13(4) - 20(2) - 3(2)^2 = 52 - 40 - 12 = 0.0$ |"
    )

    st.markdown("**4. Esfuerzo normal máximo en la sección crítica ($x = 2\\text{ m}$, $M_{\\max} = +26.0\\text{ kN}\\cdot\\text{m}$):**")
    st.latex(
        r"I = \frac{b h^3}{12} = \frac{100 \times (200)^3}{12} = \frac{800\times 10^6}{12} = 66.67\times 10^6\text{ mm}^4, \qquad c = \frac{h}{2} = 100\text{ mm}"
    )
    st.latex(
        r"M_{\max} = 26.0\text{ kN}\cdot\text{m} = 26.0\times 10^6\text{ N}\cdot\text{mm} \implies "
        r"\sigma_{\text{sup}} = -\frac{M_{\max}\,c}{I} = -\frac{26.0\times 10^6 \times 100}{66.67\times 10^6} = -39.0\text{ MPa}"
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
    st.markdown(
        "**👀 Qué debes mirar en el Diagrama de Cuerpo Libre (DCL):**\n"
        "- Las flechas **rojas** muestran lo que tú aplicas sobre la viga ($P = -20$ kN y la zona sombreada $w = -6$ kN/m).\n"
        "- Las flechas **verdes** inferiores son las reacciones calculadas en los apoyos ($+13$ kN y $+19$ kN) que la sostienen en equilibrio.\n"
        "- La línea punteada vertical roja marca $x_{\\text{crit}} = 2.000$ m, el sitio más peligroso de toda la viga."
    )

    st.plotly_chart(crear_grafico_diagramas_v_m(res_viga), width="stretch", theme=None)
    st.markdown(
        "**👀 Qué debes mirar en los diagramas $V(x)$ y $M(x)$:**\n"
        "- En el gráfico superior $V(x)$, observa cómo de $0$ a $2$ m es **plano horizontal** ($+13$ kN), **salta verticalmente** $-20$ kN en $x=2$ m hasta $-7$ kN, y luego **baja en línea recta** con pendiente $-6$ kN/m hasta $-19$ kN.\n"
        "- En el gráfico inferior $M(x)$, observa el **pico máximo** de $+26.0\\text{ kN}\\cdot\\text{m}$ justo donde $V(x)$ cruza por cero en $x=2$ m.\n"
        "- De $2$ a $4$ m, como $V(x)$ es una recta inclinada, $M(x)$ es una **parábola curva** que regresa exactamente a $0$ en el rodillo $B$."
    )

    st.warning(
        "**⚠️ Errores típicos de principiante:**\n"
        "- **Evaluar paréntesis cuando están apagados ($x < a$):** si $x = 1$ y el término es $\\langle x - 2 \\rangle^1$, nunca escribas $(-1)^1$; vale exactamente $0$.\n"
        "- **Olvidar apagar una carga distribuida en $b$:** si termina antes de $L$, recuerda siempre restar el término de cierre con signo contrario en $\\langle x - b \\rangle$.\n"
        "- **Mezclar unidades al calcular $\\sigma$:** $M$ viene en $\\text{kN}\\cdot\\text{m}$, mientras $c$ e $I$ están en $\\text{mm}$. Multiplica $M$ por $10^6$ para pasarlo a $\\text{N}\\cdot\\text{mm}$ y obtener $\\text{N/mm}^2 = \\text{MPa}$."
    )
    _boton_ir_a_modulo("🎯 Practicar en Vigas y Ejes", "tut_go_vigas", modulo_vigas, on_navegar)


def _tutorial_cilindros_esferas(on_navegar: Callable[[str], None], modulo_cil: str) -> None:
    """Guía desde cero para recipientes a presión (cilindros y esferas)."""
    st.subheader("🛢️ Cilindros y Esferas a Presión desde cero")

    st.markdown("#### 💡 1. Intuición física (sin fórmulas)")
    st.markdown(
        "- **Esfuerzo circunferencial o «de aro» ($\\sigma_\\theta$):** piensa en un **barril de madera** amarrado con aros metálicos o en una **salchicha** cocinándose: "
        "cuando la presión interna aumenta, la pared intenta abrirse **a lo largo** como una costura lateral. Ese estirón circular que aguantan los aros es $\\sigma_\\theta$ y es **el doble de grande** que el longitudinal en un cilindro.\n"
        "- **Esfuerzo longitudinal ($\\sigma_z$):** si el tanque tiene tapas cerradas, la presión empuja las tapas hacia afuera tratando de partir el cilindro por la mitad transversalmente.\n"
        "- **Esfuerzo radial ($\\sigma_r$):** imagina una pared de goma presionada desde adentro con agua a alta presión. La cara interna siente todo el aplastamiento ($\\sigma_r = -p_i$), "
        "mientras que la cara exterior al aire libre siente $0$.\n"
        "- **¿Por qué $r_i/t < 10$ exige Ecuaciones de Lamé?** En una lata de refresco (pared muy delgada, $r_i/t \\gg 10$), el esfuerzo es prácticamente igual por dentro que por fuera y $\\sigma_r$ es despreciable frente a $\\sigma_\\theta$. "
        "En un cañón o cilindro hidráulico grueso ($r_i/t < 10$), el material cercano al agujero interior se estira mucho más que el exterior, y ahí la fórmula simple falla."
    )

    st.markdown("#### 🔤 2. Diccionario de símbolos y unidades")
    st.markdown(
        "| Símbolo | Significado en palabras simples | Unidades comunes |\n"
        "|---|---|---|\n"
        "| $r_i,\\;r_o$ | Radio interno (hueco) y radio externo de la pared del recipiente. | $\\text{mm}$, $\\text{in}$, $\\text{m}$ |\n"
        "| $t$ | Espesor de la pared ($t = r_o - r_i$). | $\\text{mm}$, $\\text{in}$ |\n"
        "| $p_i,\\;p_o$ | Presión del fluido adentro ($p_i$) y presión exterior ($p_o$, usualmente $0$ manométrica). | $\\text{MPa}$, $\\text{ksi}$, $\\text{bar}$ |\n"
        "| $\\sigma_\\theta,\\;\\sigma_z,\\;\\sigma_r$ | Esfuerzos principales en el cilindro: circunferencial (aro), axial (largo) y radial (aplastamiento). | $\\text{MPa}$, $\\text{ksi}$ |"
    )

    st.markdown("#### 🧭 3. Paso a paso desde cero")
    st.markdown(
        "1. **Calcula el espesor $t = r_o - r_i$ y la relación de esbeltez $r_i / t$** (siempre usa **radios**, no diámetros).\n"
        "2. **Elige la teoría correcta:** si $r_i / t \\ge 10$ usa **Pared Delgada**; si $r_i / t < 10$ usa **Lamé (Pared Gruesa)**.\n"
        "3. **Evalúa las fórmulas** y recuerda que en pared interna el esfuerzo radial vale $\\sigma_r = -p_i$ (compresión)."
    )
    st.latex(
        r"\text{Pared Delgada }\left(\frac{r_i}{t} \ge 10\right):\quad "
        r"\sigma_\theta = \frac{(p_i - p_o)r_i}{t},\quad "
        r"\sigma_z = \frac{(p_i - p_o)r_i}{2t}\text{ (cilindro)},\quad "
        r"\sigma_{\text{esfera}} = \frac{(p_i - p_o)r_i}{2t}"
    )
    st.latex(
        r"\text{Lamé }\left(\frac{r_i}{t} < 10\right):\quad "
        r"C_1 = \frac{p_i r_i^2 - p_o r_o^2}{r_o^2 - r_i^2}, \quad "
        r"C_2 = \frac{(p_i - p_o)r_i^2 r_o^2}{r_o^2 - r_i^2}, \quad "
        r"\sigma_\theta(r) = C_1 + \frac{C_2}{r^2}, \quad \sigma_r(r) = C_1 - \frac{C_2}{r^2}"
    )

    st.divider()
    st.markdown("### 📝 4. Ejemplo guiado paso a paso (Cilindro hidráulico — Lamé)")
    st.info(
        "**Enunciado:** Un cilindro hidráulico con tapas cerradas tiene radio interno $r_i = 4\\text{ in}$, radio externo $r_o = 6\\text{ in}$ "
        "y soporta presión interna $p_i = 10\\text{ ksi}$ ($p_o = 0$). Calcula los esfuerzos en la pared interna ($r=4\\text{ in}$) y en la externa ($r=6\\text{ in}$)."
    )
    st.markdown("**Paso A · Clasificar el recipiente:**")
    st.latex(
        r"t = r_o - r_i = 6 - 4 = 2.0\text{ in} \implies \frac{r_i}{t} = \frac{4}{2} = 2.0 < 10 \implies \textbf{Pared Gruesa (Lamé)}"
    )
    st.markdown("**Paso B · Calcular $r_i^2$, $r_o^2$ y las constantes $C_1, C_2$:**")
    st.latex(
        r"r_i^2 = 4^2 = 16\text{ in}^2, \qquad r_o^2 = 6^2 = 36\text{ in}^2, \qquad r_o^2 - r_i^2 = 36 - 16 = 20\text{ in}^2"
    )
    st.latex(
        r"C_1 = \frac{10(16) - 0(36)}{20} = \frac{160}{20} = +8.0\text{ ksi}, \qquad "
        r"C_2 = \frac{(10 - 0)(16)(36)}{20} = \frac{5760}{20} = 288.0\text{ ksi}\cdot\text{in}^2"
    )
    st.markdown("**Paso C · Evaluar en la pared interna ($r = 4\\text{ in}$, $r^2 = 16$):**")
    st.latex(
        r"\sigma_\theta(4) = 8.0 + \frac{288}{16} = 8.0 + 18.0 = +26.0\text{ ksi (tracción)}, \qquad "
        r"\sigma_r(4) = 8.0 - \frac{288}{16} = 8.0 - 18.0 = -10.0\text{ ksi (igual a }-p_i\text{!)}"
    )
    st.latex(
        r"\sigma_z = C_1 = +8.0\text{ ksi (por las tapas cerradas)} \implies "
        r"\sigma_{\text{Tresca}} = \sigma_\theta - \sigma_r = 26.0 - (-10.0) = 36.0\text{ ksi}"
    )
    st.markdown("**Paso D · Comparar en la pared externa ($r = 6\\text{ in}$, $r^2 = 36$):**")
    st.latex(
        r"\sigma_\theta(6) = 8.0 + \frac{288}{36} = 8.0 + 8.0 = +16.0\text{ ksi}, \qquad "
        r"\sigma_r(6) = 8.0 - \frac{288}{36} = 0.0\text{ ksi}"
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
    st.markdown(
        "**👀 Qué debes mirar en el gráfico radial:**\n"
        "- El eje horizontal va desde $r_i = 4\\text{ in}$ (izquierda, pared interior) hasta $r_o = 6\\text{ in}$ (derecha, pared exterior).\n"
        "- La curva superior **$\\sigma_\\theta$** cae desde **+26 ksi** hasta **+16 ksi**: eso demuestra por qué el punto más crítico por presión interna está en la cara interior.\n"
        "- La curva **$\\sigma_r$** siempre es negativa (compresión) y va desde **$-p_i = -10$ ksi** adentro hasta **$-p_o = 0$ ksi** afuera."
    )

    st.warning(
        "**⚠️ Errores típicos de principiante:**\n"
        "- **Usar el diámetro $d$ en vez del radio $r$:** la fórmula es $\\sigma_\\theta = \\frac{p r}{t} = \\frac{p d}{2t}$. Usar $d$ sin dividir entre $2$ duplica la respuesta erróneamente.\n"
        "- **Ignorar $\\sigma_r = -p_i$ al calcular la falla:** en la pared interna $\\sigma_1 = +26$ y $\\sigma_3 = -10$ tienen signos opuestos, así que el cortante máximo crece a $(26 - (-10))/2 = 18$ ksi."
    )
    _boton_ir_a_modulo("🎯 Practicar en Cilindros y Esferas", "tut_go_cil", modulo_cil, on_navegar)


def _tutorial_combinados_3d(on_navegar: Callable[[str], None], modulo_3d: str) -> None:
    """Guía desde cero usando traslación directa carga por carga (M = F·d), sin matrices."""
    st.subheader("🧊 Esfuerzos Combinados en 3D desde cero (Método de Traslación Directa)")

    st.markdown("#### 💡 1. Intuición física (sin matrices ni productos cruz)")
    st.markdown(
        "- Imagina empujar el extremo de un **letrero en forma de L** o girar una **llave de tubo**. "
        "No hace falta usar determinantes $3\\times 3$ para saber qué siente la base: basta con **trasladar cada fuerza individual** "
        "al punto de estudio (el corte) junto con el **momento de palanca $M = F \\cdot d_{\\perp}$** que produce esa fuerza.\n"
        "- Cada componente de fuerza se convierte así en efectos muy fáciles de imaginar:\n"
        "  - Si empuja o jala **a lo largo del poste** $\\to$ lo **aplasta o estira** ($\\sigma = F/A$).\n"
        "  - Si tiene un brazo lateral paralelo al corte (como girar una manivela) $\\to$ lo **retuerce** ($T = F \\cdot d$).\n"
        "  - Si tiene una distancia perpendicular que lo hace doblarse como palanca $\\to$ produce **flexión** ($M = F \\cdot d$) que estira un lado y comprime el opuesto."
    )

    st.markdown("#### 🔤 2. Diccionario de símbolos y unidades")
    st.markdown(
        "| Símbolo | Significado en palabras simples | Unidades comunes |\n"
        "|---|---|---|\n"
        "| $F_x,\\;F_y,\\;F_z$ | Componentes simples de la fuerza (izquierda/derecha, arriba/abajo, adelante/atrás). | $\\text{kip}$, $\\text{kN}$ |\n"
        "| $d_\\perp$ | Distancia perpendicular (brazo de palanca) desde la línea de la fuerza hasta el corte. | $\\text{in}$, $\\text{m}$ |\n"
        "| $P\\;(\\text{o }F_a)$ | Carga axial que aplasta o estira directamente el corte ($\\sigma = P/A$). | $\\text{kip}$, $\\text{kN}$ |\n"
        "| $M = F \\cdot d_\\perp$ | Momento flector que dobla la pieza en un plano ($\\sigma = \\pm M c / I$). | $\\text{kip}\\cdot\\text{in}$, $\\text{kN}\\cdot\\text{m}$ |\n"
        "| $T = F \\cdot d_\\perp$ | Par torsor que retuerce la pieza alrededor de su eje ($\\tau = T r / J$). | $\\text{kip}\\cdot\\text{in}$, $\\text{kN}\\cdot\\text{m}$ |\n"
        "| $H$ | Punto específico sobre el corte donde sumas los efectos individuales de todas las cargas. | — |"
    )

    st.markdown("#### 🧭 3. Paso a paso desde cero (método carga por carga)")
    st.markdown(
        "1. **Haz el corte imaginario** en la sección donde está tu punto de estudio $H$.\n"
        "2. **Descompón cualquier fuerza inclinada** en sus fuerzas simples $F_x, F_y, F_z$ (usando un triángulo rectángulo o $\\sin/\\cos$).\n"
        "3. **Traslada cada carga individual hasta el corte** con su brazo perpendicular $d_\\perp$:\n"
        "   - Pregunta física 1: *¿Esta componente aplasta/estira el corte?* ($\\sigma = \\pm P/A$)\n"
        "   - Pregunta física 2: *¿A qué distancia perpendicular pasa del eje del corte?* $\\implies$ produce **$M = F \\cdot d_\\perp$** (dobla) o **$T = F \\cdot d_\\perp$** (retuerce).\n"
        "   - Pregunta física 3: *En el punto $H$, ¿ese doblado estira ($+$), comprime ($-$) o pasa por el eje neutro ($0$)?*\n"
        "4. **Suma todos los $\\sigma$ y todos los $\\tau$** que llegan a $H$ (principio de superposición) y pásalos a Mohr 2D."
    )
    st.latex(
        r"\sigma_H = \sum \frac{\pm P}{A} + \sum \frac{\pm M \, c}{I}, \qquad "
        r"\tau_H = \sum \frac{\pm T \, r}{J} + \sum \frac{\pm V Q}{I t} \qquad "
        r"\text{con }\; M = F \cdot d_\perp,\;\; T = F \cdot d_\perp"
    )

    st.divider()
    st.markdown("### 📝 4. Ejemplo guiado carga por carga (Beer & Johnston P8.73 — sin matrices)")
    st.info(
        "**Enunciado:** Al poste circular $ABD$ ($D = 2.4\\text{ in}$, radio $r = 1.2\\text{ in}$) se le aplica en $D(6, 12, 0)\\text{ in}$ "
        "un cable tirando con $F = 2.8\\text{ kips}$ hacia $E(6, 0, -5)\\text{ in}$. "
        "Calcula los esfuerzos en el punto **$H$** (cara frontal $+z$ del corte horizontal a $y = 4\\text{ in}$)."
    )

    st.markdown("**Paso A · Descomponer la fuerza inclinada en solo 2 cargas simples ($F_y$ y $F_z$):**")
    st.markdown(
        "De $D(6, 12, 0)$ a $E(6, 0, -5)$, el cable NO se mueve en $x$, baja $12\\text{ in}$ en $y$ y retrocede $5\\text{ in}$ en $z$. "
        "La diagonal del triángulo $5\\text{-}12\\text{-}13$ mide $\\sqrt{12^2 + 5^2} = 13\\text{ in}$, así que:"
    )
    st.latex(
        r"F_y = 2.8 \left(\frac{12}{13}\right) = 2.585\text{ kips (hacia abajo }\downarrow\text{)}, \qquad "
        r"F_z = 2.8 \left(\frac{5}{13}\right) = 1.077\text{ kips (hacia atrás }-z\text{)}"
    )

    st.markdown("**Paso B · Propiedades del círculo ($r = 1.2\\text{ in}$):**")
    st.latex(
        r"A = \pi r^2 = \pi(1.2)^2 = 4.524\text{ in}^2, \qquad "
        r"I = \frac{\pi r^4}{4} = 1.629\text{ in}^4, \qquad "
        r"J = \frac{\pi r^4}{2} = 3.257\text{ in}^4"
    )

    st.markdown("**Paso C · Trasladar CADA carga individual al corte en $y = 4\\text{ in}$:**")
    st.markdown(
        "1. **Carga 1: Fuerza vertical $F_y = 2.585\\text{ kips}$ ($\\downarrow$) aplicada a $d_x = 6\\text{ in}$ del eje del poste:**\n"
        "   - *Efecto directo (axial):* al bajar por el poste, **aplasta** todo el corte por igual:\n"
        "     $$\\sigma_1 = -\\frac{2.585}{4.524} = -0.571\\text{ ksi (compresión)}$$\n"
        "   - *Momento de palanca:* con su brazo lateral $d_x = 6\\text{ in}$, intenta doblar el poste hacia la derecha ($M_z = 2.585 \\times 6 = 15.51\\text{ kip}\\cdot\\text{in}$). "
        "Pero como $H$ está justo en el centro frontal ($x = 0$), **el eje neutro de este doblado pasa por $H \\implies \\sigma_{\\text{flex},1} = 0$**.\n"
        "2. **Carga 2: Fuerza hacia atrás $F_z = 1.077\\text{ kips}$ ($-z$) aplicada a $d_x = 6\\text{ in}$ lateral y $d_y = 12 - 4 = 8\\text{ in}$ arriba del corte:**\n"
        "   - *Efecto torsor (como llave de tubo):* empuja el brazo de $d_x = 6\\text{ in}$ haciendo girar el poste sobre su propio eje:\n"
        "     $$T = F_z \\cdot d_x = 1.077 \\times 6 = 6.462\\text{ kip}\\cdot\\text{in} \\implies \\tau_T = \\frac{T\\,r}{J} = \\frac{6.462(1.2)}{3.257} = +2.381\\text{ ksi}$$\n"
        "   - *Efecto de flexión (dobla hacia atrás):* como está $d_y = 8\\text{ in}$ por encima del corte, empuja la cabeza hacia $-z$, **estirando la cara frontal $+z$ donde está $H$**:\n"
        "     $$M_x = F_z \\cdot d_y = 1.077 \\times 8 = 8.615\\text{ kip}\\cdot\\text{in} \\implies \\sigma_{\\text{flex},2} = +\\frac{M_x\\,r}{I} = +\\frac{8.615(1.2)}{1.629} = +6.348\\text{ ksi}$$\n"
        "   - *Cortante transversal:* $V_z = 1.077\\text{ kips}$ produce cortante máximo en los costados ($x=\\pm r$), pero **vale $0$ en la cara frontal $H$**."
    )

    st.markdown("**Paso D · Suma final en el punto $H$:**")
    st.latex(
        r"\sigma_H = -0.571 + 0 + 6.348 = +5.777\text{ ksi (tracción)}, \qquad "
        r"\tau_H = 2.381 + 0 = 2.381\text{ ksi}"
    )

    with st.expander("📐 Alternativa vectorial: comprobación con M = r × F (opcional)", expanded=False):
        st.markdown("Si prefieres verificar los signos con determinante $3\\times 3$, con $\\vec{r} = (6, 8, 0)\\text{ in}$ y $\\vec{F} = (0, -2.585, -1.077)\\text{ kips}$:")
        st.latex(
            r"\vec{M} = \vec{r} \times \vec{F} = \begin{vmatrix}\hat{i} & \hat{j} & \hat{k} \\ 6 & 8 & 0 \\ 0 & -2.585 & -1.077\end{vmatrix} "
            r"= (-8.615,\; +6.462,\; -15.508)\text{ kip}\cdot\text{in}"
        )
        st.caption("Observa que las magnitudes (-8.615, +6.462, -15.508) son exactamente las mismas que obtuvimos arriba con F·d.")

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
            {"etiqueta": "Poste AB", "dx": 0.0, "dy": 12.0, "dz": 0.0},
            {"etiqueta": "Brazo BD", "dx": 6.0, "dy": 0.0, "dz": 0.0},
        ],
        unidades="ksi",
    )
    st.plotly_chart(crear_grafico_esquema_3d(res_3d), width="stretch", theme=None)
    st.markdown(
        "**👀 Qué debes mirar en el gráfico 3D:**\n"
        "- La línea **azul** dibuja el poste vertical hasta $y=12\\text{ in}$ y el brazo horizontal de $6\\text{ in}$ hasta $D$.\n"
        "- La flecha **verde** muestra el cable tirando hacia abajo ($F_y$) y hacia atrás ($F_z$).\n"
        "- El plano gris a $y = 4\\text{ in}$ indica el corte de estudio (por eso el brazo vertical hasta el corte mide $12 - 4 = 8\\text{ in}$) y el **punto rojo H** está en la cara frontal $+z$."
    )

    st.warning(
        "**⚠️ Errores típicos de principiante:**\n"
        "- **Medir el brazo hasta la base ($12\\text{ in}$) en vez de hasta el corte ($8\\text{ in}$):** si te piden esfuerzos a $y = 4\\text{ in}$, la altura que dobla esa sección es $12 - 4 = 8\\text{ in}$.\n"
        "- **Sumar un flector cuyo eje neutro pasa por $H$:** si una fuerza dobla hacia la derecha ($M_z$), un punto en la línea media ($H$) ni se estira ni se comprime por esa carga.\n"
        "- **Sumar cortante transversal $VQ/It$ en el borde incorrecto:** el cortante transversal es $0$ justo donde la flexión es máxima (en $H$), pero sí alcanza $4V/(3A)$ en los laterales ($K$)."
    )
    _boton_ir_a_modulo("🎯 Practicar en Combinados 3D", "tut_go_3d", modulo_3d, on_navegar)


def _tutorial_falla_y_kt(on_navegar: Callable[[str], None], modulo_mohr: str) -> None:
    """Guía desde cero para selección de teoría de falla y visualización de concentradores Kt."""
    st.subheader("🛡️ Criterios de Falla Estática y Concentradores $K_t, K_{ts}$")

    st.markdown("#### 💡 1. Intuición física (sin fórmulas)")
    st.markdown(
        "- **Falla dúctil (ceder / doblarse):** piensa en un **clip metálico** o una varilla de acero dulce. Antes de romperse en dos, se **deforma permanentemente** y queda chueco. "
        "Ese límite donde empieza a doblarse para siempre es la resistencia de fluencia $S_y$.\n"
        "- **Falla frágil (romperse de golpe):** piensa en una **tiza** o un plato de vidrio. Si lo doblas o estiras un poco más de la cuenta, no avisa ni se deforma visiblemente: **se fractura al instante**. "
        "Por eso los materiales frágiles como el hierro fundido usan resistencias últimas ($S_{ut}$ en tracción y $S_{uc}$ en compresión, donde aguantan mucho más aplastamiento).\n"
        "- **Factor de seguridad ($n$):** imagina que un puente aguanta $100$ toneladas y solo dejas pasar camiones de $50$ toneladas; tienes $n = 100/50 = 2.0$. "
        "**Si $n > 1$ es SEGURO**; si $n = 1$ está en el límite exacto; **si $n < 1$ FALLA**.\n"
        "- **¿Qué es físicamente un concentrador $K_t$?** Imagina un río tranquilo pasando por un canal que de pronto se estrecha con un **chaflán** o encuentra un **agujero**. "
        "Para pasar por la zona más angosta, las líneas de esfuerzo se **aprietan** justo en el radio del chaflán o borde del agujero, disparando el esfuerzo local hasta $K_t$ veces el valor promedio."
    )

    with st.container(border=True):
        st.markdown("#### 🧭 Criterio para selección de teoría de falla (Árbol de decisión paso a paso)")
        st.markdown(
            "Cuando tienes un problema de diseño estático, sigue estas **3 preguntas en orden** (criterio de Shigley):\n"
            "1. **¿El material es dúctil o frágil?** *(Mira su elongación a la fractura $\\varepsilon_f$)*:\n"
            "   - **$\\varepsilon_f \\ge 5\\%$ $\\implies$ Material Dúctil** (aceros estructurales, aleaciones de aluminio, cobre, latón): la pieza avisa doblándose/fluyendo ($S_y$).\n"
            "   - **$\\varepsilon_f < 5\\%$ $\\implies$ Material Frágil** (hierro fundido gris, vidrio, cerámicas, aceros muy templados): se rompe sin avisar ($S_{ut}, S_{uc}$).\n"
            "2. **Si es DÚCTIL, pregunta: ¿$S_{yt} = S_{yc}$?**\n"
            "   - **Sí y buscas rapidez / margen conservador** $\\implies$ elige **Tresca (MSS)** *(es el más seguro/conservador, hasta ~15.5% más estricto en torsión pura)*.\n"
            "   - **Sí y buscas máxima precisión con ensayos reales** $\\implies$ elige **Von Mises (Energía de Distorsión, DE)** *(estándar industrial)*.\n"
            "   - **No ($S_{yt} \\neq S_{yc}$)** $\\implies$ elige **Mohr-Coulomb Dúctil**.\n"
            "3. **Si es FRÁGIL:**\n"
            "   - **Diseño conservador (más estricto)** $\\implies$ elige **Mohr-Coulomb Frágil (BCM)**.\n"
            "   - **Mejor ajuste experimental (recomendado para hierro fundido)** $\\implies$ elige **Mohr Modificado (MM)**."
        )
        st.markdown(
            "| Pregunta / Caso | Teoría recomendada | ¿Por qué elegirla? |\n"
            "|---|---|---|\n"
            "| Acero/aluminio ($\\varepsilon_f \\ge 5\\%$), diseño exacto | **Von Mises** | Mejor ajuste experimental para metales dúctiles. |\n"
            "| Acero/aluminio ($\\varepsilon_f \\ge 5\\%$), cálculo rápido conservador | **Tresca** | Más simple y siempre del lado seguro. |\n"
            "| Metal dúctil con distinta fluencia ($S_{yt} \\neq S_{yc}$) | **Mohr-Coulomb Dúctil** | Considera asimetría entre tracción y compresión. |\n"
            "| Hierro fundido / frágil ($\\varepsilon_f < 5\\%$), conservador | **Mohr-Coulomb Frágil** | Limita conservadoramente el Cuadrante IV. |\n"
            "| Hierro fundido / frágil ($\\varepsilon_f < 5\\%$), preciso | **Mohr Modificado** | Coincide mucho mejor con fracturas reales en Q-IV. |"
        )

    st.markdown("#### 🔎 Visualización del concentrador de esfuerzos en un chaflán / filete ($K_t$)")
    st.plotly_chart(crear_grafico_concentrador_chaflan(kt=1.8), width="stretch", theme=None)
    st.markdown(
        "**👀 Qué debes mirar en la figura del chaflán:**\n"
        "- Las líneas azules entran uniformes por la zona ancha ($D$), pero al cruzar el **chaflán/filete de radio $r$** se curvan bruscamente y se **amontonan en los bordes**.\n"
        "- En el gráfico de perfil derecho, la línea gris punteada sería el esfuerzo promedio ($\\sigma_{\\text{nom}} = F/A_{\\text{angosta}}$), mientras la **curva roja** muestra el pico real $\\sigma_{\\max} = K_t\\,\\sigma_{\\text{nom}}$ en el borde del chaflán.\n"
        "- **Regla de diseño:** un chaflán redondeado con **radio $r$ más grande** suaviza las curvas y reduce $K_t$; una esquina viva ($r \\to 0$) dispara $K_t$ y puede iniciar grietas."
    )

    st.markdown("#### 🧭 3. Paso a paso desde cero")
    st.markdown(
        "1. **Multiplica los esfuerzos nominales por $K_t$ y $K_{ts}$** si hay chaflanes, agujeros o ranuras "
        "(en materiales **dúctiles** bajo carga estática la fluencia local redistribuye el pico y suele usarse $K_t = 1$; en materiales **frágiles** es **obligatorio** multiplicar siempre por $K_t$).\n"
        "2. **Calcula los esfuerzos principales** $\\sigma_1 \\ge \\sigma_2$ (y recuerda $\\sigma_3 = 0$ en esfuerzo plano).\n"
        "3. **Aplica el criterio elegido con tu árbol de decisión:**"
    )
    st.latex(
        r"\text{Von Mises: }\;\sigma' = \sqrt{\sigma_1^2 - \sigma_1\sigma_2 + \sigma_2^2}, \qquad "
        r"n_{\text{VM}} = \frac{S_y}{\sigma'}, \qquad "
        r"\text{Tresca: }\;n_{\text{T}} = \frac{S_y}{\max(|\sigma_1 - \sigma_2|, |\sigma_1|, |\sigma_2|)}"
    )
    st.latex(
        r"\text{MC Frágil (Q-IV: }\sigma_1 \ge 0 > \sigma_2\text{): }\;\frac{\sigma_1}{S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}, \qquad "
        r"\text{Mohr Mod. (}|\sigma_2| > \sigma_1\text{): }\;\frac{(S_{uc}-S_{ut})\sigma_1}{S_{uc}S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}"
    )

    st.divider()
    st.markdown("### 📝 4. Ejemplo guiado paso a paso (Hierro Fundido ASTM No. 30 con agujero $K_t$)")
    st.info(
        "**Enunciado:** Una placa de **Hierro Fundido ASTM No. 30** ($S_{ut} = 31\\text{ ksi}$, $S_{uc} = 109\\text{ ksi}$) "
        "tiene esfuerzos nominales $\\sigma_1 = +10\\text{ ksi}$ y $\\sigma_2 = -30\\text{ ksi}$ cerca de un agujero con $K_t = 1.5$. "
        "Calcula el factor de seguridad por Mohr-Coulomb Frágil y Mohr Modificado."
    )

    st.markdown("**Paso A · Aplicar el concentrador $K_t = 1.5$ (obligatorio en material frágil):**")
    st.latex(
        r"\sigma_{1,\text{eff}} = 1.5 \times 10 = +15.0\text{ ksi}, \qquad "
        r"\sigma_{2,\text{eff}} = 1.5 \times (-30) = -45.0\text{ ksi}"
    )

    st.markdown("**Paso B · Ubicar el cuadrante:** $\\sigma_1 = +15 > 0$ y $\\sigma_2 = -45 < 0 \\implies$ **Cuadrante IV** (tracción + compresión). Además, $|\\sigma_2| = 45 > \\sigma_1 = 15$.")

    st.markdown("**Paso C · Mohr-Coulomb Frágil (con todas las fracciones):**")
    st.latex(
        r"\frac{1}{n_{\text{MC-F}}} = \frac{15}{31} - \frac{-45}{109} = 0.4839 + 0.4128 = 0.8967 \implies "
        r"n_{\text{MC-F}} = \frac{1}{0.8967} = 1.115\text{ (SEGURO)}"
    )

    st.markdown("**Paso D · Mohr Modificado (como $|\\sigma_2| > \\sigma_1$, aplica la recta inclinada):**")
    st.latex(
        r"\frac{1}{n_{\text{MM}}} = \frac{(109 - 31)(15)}{109 \times 31} - \frac{-45}{109} "
        r"= \frac{1170}{3379} + \frac{45}{109} = 0.3463 + 0.4128 = 0.7591 \implies "
        r"n_{\text{MM}} = \frac{1}{0.7591} = 1.317\text{ (SEGURO)}"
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
        st.markdown(
            "**👀 Qué debes mirar en la Envolvente de Falla ($\\sigma_1$ vs. $\\sigma_2$):**\n"
            "- Cada polígono o elipse representa la **frontera segura** del material: si tu punto **$(+15, -45)$** cae **adentro** de la figura, la pieza resiste ($n > 1$).\n"
            "- La línea azul discontinua parte desde el origen hacia $(+15, -45)$: el factor de seguridad $n$ es cuántas veces puedes alargar esa línea hasta chocar con el borde.\n"
            "- Nota en el Cuadrante IV cómo la región de **Mohr Modificado** es más amplia hacia abajo que la recta conservadora de Mohr-Coulomb Frágil, dando $n = 1.317$ frente a $1.115$."
        )

    st.warning(
        "**⚠️ Errores típicos de principiante:**\n"
        "- **Olvidar el signo negativo de $\\sigma_2$ en Mohr-Coulomb Frágil:** en $\\frac{\\sigma_1}{S_{ut}} - \\frac{\\sigma_2}{S_{uc}}$, como $\\sigma_2$ ya es negativo, $-(-45)$ se convierte en **suma** $+45/109$.\n"
        "- **Usar Von Mises o Tresca para hierro fundido:** esos criterios asumen igual resistencia a tracción y compresión, pero los materiales frágiles resisten ~3–4 veces más en compresión."
    )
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
        "Guías didácticas desde cero (100% locales · 0 tokens) · Intuición física, diccionario de símbolos, "
        "ejemplos resueltos con toda el álgebra intermedia y explicación visual de cada gráfico."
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
