"""Módulo educativo de tutoriales paso a paso para MecánikLab."""

from __future__ import annotations

from typing import Callable

import streamlit as st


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
    """Guía paso a paso para construir e interpretar el Círculo de Mohr 2D."""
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
    st.markdown("Une $X$ con $Y$: esa recta es el diámetro del círculo y cruza el eje $\\sigma$ justo en $C(\\sigma_{\\text{prom}}, 0)$.")

    st.markdown("#### Paso 3: Calcula el radio $R$ y traza la circunferencia")
    st.latex(
        r"R = \sqrt{\left(\frac{\sigma_x - \sigma_y}{2}\right)^2 + \tau_{xy}^2}"
    )

    st.markdown("#### Paso 4: Lee los esfuerzos principales y el cortante máximo")
    st.latex(
        r"\sigma_1 = \sigma_{\text{prom}} + R, \qquad \sigma_2 = \sigma_{\text{prom}} - R, \qquad "
        r"\tau_{\max,\text{plano}} = R"
    )
    st.latex(
        r"2\theta_{p1} = \operatorname{atan2}\!\left(2\tau_{xy},\; \sigma_x - \sigma_y\right) "
        r"\implies \theta_s = \theta_{p1} - 45^\circ"
    )

    st.markdown("#### Paso 5: Para rotar un ángulo $\\theta$, gira $2\\theta$ en el círculo")
    st.markdown(
        "Desde el radio $CX$, gira un ángulo $2\\theta$ en el **mismo sentido** que $\\theta$ en la pieza "
        "para ubicar el nuevo diámetro $X'Y'$ y leer $(\\sigma_{x'}, \\tau_{x'y'})$."
    )

    st.warning(
        "**Errores típicos de examen:** (1) Olvidar que un ángulo $\\theta$ en la pieza equivale a **$2\\theta$** en el círculo; "
        "(2) usar $\\tau_{\\max,\\text{plano}} = R$ para Tresca cuando $\\sigma_1$ y $\\sigma_2$ tienen el mismo signo "
        "(en ese caso $\\sigma_3 = 0$ domina y $\\tau_{\\max,\\text{abs}} = \\max(|\\sigma_1|, |\\sigma_2|)/2$)."
    )
    _boton_ir_a_modulo("🎯 Practicar en Mohr 2D", "tut_go_mohr", modulo_mohr, on_navegar)


def _tutorial_vigas_ejes(on_navegar: Callable[[str], None], modulo_vigas: str) -> None:
    """Guía paso a paso para resolver vigas y ejes con ecuaciones de singularidad."""
    st.subheader("📏 Cómo resolver Vigas y Ejes (Ecuaciones de Singularidad)")
    st.markdown(
        "Las funciones de singularidad de **Macaulay** $\\langle x - a \\rangle^n$ permiten escribir "
        "$V(x)$ y $M(x)$ en una **sola ecuación válida para toda la viga**, sin dividir por tramos manualmente."
    )

    st.markdown("#### Paso 1: Dibuja el DCL y calcula las reacciones en los apoyos")
    st.latex(r"\sum F_y = 0, \qquad \sum M_A = 0, \qquad \sum F_x = 0")
    st.markdown(
        "Incluye las reacciones $R_A, R_B$ (o $R_A, M_A$ en voladizo) como si fueran cargas puntuales / momentos externos."
    )

    st.markdown("#### Paso 2: Escribe la función de carga $q(x)$ con paréntesis de Macaulay")
    st.markdown(
        "Regla clave: $\\langle x - a \\rangle^n = 0$ si $x < a$, y $(x - a)^n$ si $x \\ge a$."
    )
    st.latex(
        r"q(x) = R_A\langle x - x_A \rangle^{-1} - P\langle x - a \rangle^{-1} "
        r"- w\bigl(\langle x - x_1 \rangle^{0} - \langle x - x_2 \rangle^{0}\bigr) + M_0\langle x - x_M \rangle^{-2}"
    )

    st.markdown("#### Paso 3: Integra para obtener Cortante $V(x)$ y Momento Flector $M(x)$")
    st.latex(
        r"V(x) = \int_0^x q(\xi)\,d\xi, \qquad M(x) = \int_0^x V(\xi)\,d\xi"
    )
    st.markdown(
        "- Cada carga puntual genera un **salto vertical** en $V(x)$.\n"
        "- Cada momento concentrado genera un **salto vertical** en $M(x)$.\n"
        "- Los extremos (máximos/mínimos) de $M(x)$ ocurren donde **$V(x) = 0$** o en discontinuidades."
    )

    st.markdown("#### Paso 4: Encuentra el punto crítico $(x_{\\text{crit}}, y_{\\text{crit}})$ de la sección")
    st.latex(
        r"\sigma_x(x, y) = -\frac{M(x)\,y}{I} + \frac{F_a(x)}{A}, \qquad "
        r"\tau_{xy}(x, y) = \frac{V(x)\,Q(y)}{I\,t(y)} + \frac{T(x)\,r}{J}"
    )
    st.markdown(
        "Evalúa en cada sección candidata: **fibras extremas** ($y = \\pm c$, máximo $|\\sigma_x|$), "
        "**eje neutro** ($y = 0$, máximo cortante transversal $\\tau$) y, en perfiles I/T, la **unión alma-patín**."
    )

    st.warning(
        "**Errores típicos de examen:** (1) No cerrar una carga distribuida que termina en $x_2$ restando el término "
        "$-w\\langle x - x_2 \\rangle^0$; (2) asumir que el punto crítico siempre está en $M_{\\max}$ e ignorar vigas cortas o perfiles I donde domina el cortante en el alma."
    )
    _boton_ir_a_modulo("🎯 Practicar en Vigas y Ejes", "tut_go_vigas", modulo_vigas, on_navegar)


def _tutorial_cilindros_esferas(on_navegar: Callable[[str], None], modulo_cil: str) -> None:
    """Guía paso a paso para recipientes a presión (pared delgada y Lamé)."""
    st.subheader("🛢️ Cómo resolver Cilindros y Esferas a Presión")
    st.markdown(
        "Antes de aplicar fórmulas, siempre debes comprobar la relación de esbeltez entre el radio interno $r_i$ y el espesor $t = r_o - r_i$."
    )

    st.markdown("#### Paso 1: Clasifica el recipiente ($r_i / t$)")
    st.latex(
        r"\frac{r_i}{t} \ge 10 \implies \text{Pared Delgada}, \qquad "
        r"\frac{r_i}{t} < 10 \implies \text{Pared Gruesa (Ecuaciones de Lamé)}"
    )

    st.markdown("#### Paso 2A: Si es Pared Delgada ($r_i / t \\ge 10$)")
    st.latex(
        r"\text{Cilindro: }\;\sigma_\theta = \frac{(p_i - p_o)\,r_i}{t},\quad "
        r"\sigma_z = \frac{(p_i - p_o)\,r_i}{2t},\quad \sigma_r \approx 0"
    )
    st.latex(
        r"\text{Esfera: }\;\sigma_\theta = \sigma_\phi = \frac{(p_i - p_o)\,r_i}{2t},\quad \sigma_r \approx 0"
    )

    st.markdown("#### Paso 2B: Si es Pared Gruesa — Ecuaciones de Lamé ($r_i / t < 10$)")
    st.latex(
        r"C_1 = \frac{p_i r_i^2 - p_o r_o^2}{r_o^2 - r_i^2}, \qquad "
        r"C_2 = \frac{(p_i - p_o)\,r_i^2 r_o^2}{r_o^2 - r_i^2}"
    )
    st.latex(
        r"\sigma_\theta(r) = C_1 + \frac{C_2}{r^2}, \qquad "
        r"\sigma_r(r) = C_1 - \frac{C_2}{r^2}"
    )
    st.markdown(
        "En presión interna pura, $\\sigma_\\theta$ es máximo y $\\sigma_r = -p_i$ en la **pared interna** ($r = r_i$). "
        "Si además aplicas **torsión $T$**, $\\tau_{\\theta z} = Tr/J$ crece con $r$, por lo que el punto crítico puede moverse a la **pared externa** ($r = r_o$)."
    )

    st.warning(
        "**Errores típicos de examen:** (1) Usar diámetro en vez de radio en $\\sigma_\\theta = p r / t$; "
        "(2) olvidar $\\sigma_r = -p_i$ en la pared interna cuando se evalúa Tresca o Von Mises en 3D."
    )
    _boton_ir_a_modulo("🎯 Practicar en Cilindros y Esferas", "tut_go_cil", modulo_cil, on_navegar)


def _tutorial_combinados_3d(on_navegar: Callable[[str], None], modulo_3d: str) -> None:
    """Guía paso a paso para postes acodados y ménsulas en 3D."""
    st.subheader("🧊 Cómo resolver Esfuerzos Combinados en 3D (Postes y Ménsulas)")
    st.markdown(
        "Ideal para ejercicios espaciales tipo **Beer & Johnston Cap. 8** (postes en L o ejes con cargas inclinadas en $(x,y,z)$)."
    )

    st.markdown("#### Paso 1: Expresa la fuerza externa como vector 3D $\\vec{F}$")
    st.latex(
        r"\vec{F} = F\,\hat{u}_{DE} = F\,\frac{\vec{r}_{DE}}{\|\vec{r}_{DE}\|}"
    )

    st.markdown("#### Paso 2: Haz un corte imaginario en la sección del punto $H$ y traslada las cargas")
    st.markdown(
        "Define el vector posición $\\vec{r}$ desde el **centroide $O$ del corte** hasta el punto de aplicación de $\\vec{F}$:"
    )
    st.latex(
        r"\vec{F}_{\text{int}} = \sum \vec{F}_i, \qquad "
        r"\vec{M}_O = \sum \bigl(\vec{r}_i \times \vec{F}_i\bigr)"
    )

    st.markdown("#### Paso 3: Separa componentes respecto al eje de la barra en el corte")
    st.markdown(
        "- La componente de $\\vec{F}_{\\text{int}}$ paralela al eje es la **carga axial $F_a$**; las otras dos son **cortantes $V_1, V_2$**.\n"
        "- La componente de $\\vec{M}_O$ paralela al eje es el **par torsor $T$**; las otras dos son **momentos flectores $M_1, M_2$**."
    )

    st.markdown("#### Paso 4: Superposición en el punto $H$ y paso a Mohr 2D")
    st.latex(
        r"\sigma_H = \frac{F_a}{A} \pm \frac{M_1\,d_1}{I_1} \pm \frac{M_2\,d_2}{I_2}, \qquad "
        r"\tau_H = \tau_{\text{torsión}}(T) + \tau_{\text{cortante}}(V_1, V_2)"
    )
    st.markdown(
        "Con $(\\sigma_H, 0, \\tau_H)$ obtienes $\\sigma_1, \\sigma_2$ y $\\tau_{\\max}$ directamente en el Círculo de Mohr."
    )

    st.warning(
        "**Errores típicos de examen:** (1) Invertir $\\vec{r} \\times \\vec{F}$ como $\\vec{F} \\times \\vec{r}$ (cambia todos los signos del momento); "
        "(2) olvidar que el cortante transversal $VQ/It$ es cero en los extremos donde la flexión es máxima, pero máximo en el eje neutro."
    )
    _boton_ir_a_modulo("🎯 Practicar en Combinados 3D", "tut_go_3d", modulo_3d, on_navegar)


def _tutorial_falla_y_kt(on_navegar: Callable[[str], None], modulo_mohr: str) -> None:
    """Guía rápida para elegir criterio de falla estática y aplicar concentradores Kt/Kts."""
    st.subheader("🛡️ Cómo elegir Criterio de Falla Estática y Concentradores $K_t, K_{ts}$")
    st.markdown(
        "Elegir la teoría correcta depende de si el material es **dúctil** (aceros, aluminio) o **frágil** (hierro fundido gris)."
    )

    st.markdown("#### 1. Materiales Dúctiles (fluencia $S_y$)")
    st.latex(
        r"\text{Von Mises: }\;\sigma' = \sqrt{\sigma_1^2 - \sigma_1\sigma_2 + \sigma_2^2} \implies n = \frac{S_y}{\sigma'}"
    )
    st.latex(
        r"\text{Tresca: }\;\sigma_T = \max(|\sigma_1 - \sigma_2|, |\sigma_1|, |\sigma_2|) \implies n = \frac{S_y}{\sigma_T}"
    )
    st.markdown(
        "- **Von Mises** es el estándar más exacto para diseño dúctil; **Tresca** es más conservador.\n"
        "- **Mohr-Coulomb Dúctil** permite usar $S_{yc} \\ne S_{yt}$ (cuando $S_{yc} = S_{yt} = S_y$, coincide con Tresca)."
    )

    st.markdown("#### 2. Materiales Frágiles (resistencias últimas $S_{ut}, S_{uc}$)")
    st.markdown(
        "En hierros fundidos, $S_{uc}$ es típicamente 3 a 4 veces mayor que $S_{ut}$:"
    )
    st.latex(
        r"\text{Mohr-Coulomb Frágil (Q-IV): }\;\frac{\sigma_1}{S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}"
    )
    st.latex(
        r"\text{Mohr Modificado (Q-IV, }|\sigma_2|>\sigma_1\text{): }\;\frac{(S_{uc}-S_{ut})\sigma_1}{S_{uc}S_{ut}} - \frac{\sigma_2}{S_{uc}} = \frac{1}{n}"
    )

    st.markdown("#### 3. Concentradores de esfuerzo ($K_t, K_{ts}$)")
    st.latex(
        r"\sigma_{\text{eff}} = K_t\,\sigma_{\text{nom}}, \qquad \tau_{\text{eff}} = K_{ts}\,\tau_{\text{nom}}"
    )
    st.markdown(
        "En carga estática, los materiales **dúctiles** suelen redistribuir picos locales por fluencia localizada; "
        "en materiales **frágiles** (o carga de fatiga), aplicar $K_t$ y $K_{ts}$ es obligatorio."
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
        "Guías prácticas de estudio (100% locales · 0 tokens) · Recetas paso a paso, ecuaciones clave, "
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
