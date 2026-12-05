"""Módulo determinista de Círculo de Mohr 2D y criterios de falla estática.

Convención de signos (Hibbeler / Shigley):
- Esfuerzos normales (`sigma_x`, `sigma_y`): positivos en tracción, negativos en compresión.
- Esfuerzo cortante (`tau_xy`): positivo hacia arriba en la cara `+x` (par antihorario sobre caras x).
- Ángulo de rotación (`theta_deg`): positivo en sentido antihorario (CCW) desde `x` hacia `x'`.
- Círculo de Mohr: eje horizontal `sigma` positivo a la derecha y eje vertical `tau` positivo
  hacia abajo, ubicando el punto de referencia X = (sigma_x, tau_xy) y Y = (sigma_y, -tau_xy),
  de modo que una rotación antihoraria `theta` en el elemento equivale a `2*theta` antihorario
  en el círculo.
"""

from __future__ import annotations

from typing import Any

import numpy as np

UNIDADES_VALIDAS: tuple[str, ...] = ("MPa", "ksi")
_TOLERANCIA_CERO: float = 1e-12
_TOLERANCIA_LIMITE: float = 1e-9


def _validar_numero_finito(valor: float, nombre: str) -> float:
    """Valida que un valor numérico sea convertible a float y finito."""
    if isinstance(valor, bool):
        raise ValueError(f"'{nombre}' debe ser un número real finito, no booleano.")
    try:
        numero = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{nombre}' debe ser un número real válido.") from exc
    if not np.isfinite(numero):
        raise ValueError(f"'{nombre}' debe ser un número finito (no NaN ni infinito).")
    return 0.0 if abs(numero) == 0.0 else numero


def _normalizar_angulo_90(angulo_deg: float) -> float:
    """Normaliza un ángulo en grados al intervalo (-90.0, 90.0]."""
    normalizado = ((float(angulo_deg) + 90.0) % 180.0) - 90.0
    if np.isclose(normalizado, -90.0, atol=1e-12):
        normalizado = 90.0
    if abs(normalizado) <= 1e-12:
        return 0.0
    return float(normalizado)


def calcular_esfuerzos_rotados(
    sigma_x: float,
    sigma_y: float,
    tau_xy: float,
    theta_deg: float,
) -> dict[str, float]:
    """Calcula los esfuerzos en un elemento rotado un ángulo `theta_deg` (CCW)."""
    sx = _validar_numero_finito(sigma_x, "sigma_x")
    sy = _validar_numero_finito(sigma_y, "sigma_y")
    txy = _validar_numero_finito(tau_xy, "tau_xy")
    theta = _validar_numero_finito(theta_deg, "theta_deg")

    sigma_prom = 0.5 * (sx + sy)
    semidiferencia = 0.5 * (sx - sy)
    dos_theta_rad = 2.0 * float(np.radians(theta))
    cos_2t = float(np.cos(dos_theta_rad))
    sin_2t = float(np.sin(dos_theta_rad))

    sigma_x_prima = sigma_prom + semidiferencia * cos_2t + txy * sin_2t
    sigma_y_prima = sigma_prom - semidiferencia * cos_2t - txy * sin_2t
    tau_xy_prima = -semidiferencia * sin_2t + txy * cos_2t

    return {
        "theta_deg": float(theta),
        "sigma_x_prima": float(sigma_x_prima),
        "sigma_y_prima": float(sigma_y_prima),
        "tau_xy_prima": float(tau_xy_prima),
    }


def _evaluar_estado_criterio(sigma_eq: float, sy: float) -> dict[str, Any]:
    """Evalúa factor de seguridad y estado para un esfuerzo equivalente dado."""
    if sigma_eq <= _TOLERANCIA_CERO:
        return {
            "esfuerzo_equivalente": 0.0,
            "factor_seguridad": None,
            "es_seguro": True,
            "estado": "SIN CARGA",
        }

    factor_seguridad = float(sy / sigma_eq)
    if abs(factor_seguridad - 1.0) <= _TOLERANCIA_LIMITE:
        estado = "LIMITE"
        es_seguro = True
    elif factor_seguridad > 1.0:
        estado = "SEGURO"
        es_seguro = True
    else:
        estado = "FALLA"
        es_seguro = False

    return {
        "esfuerzo_equivalente": float(sigma_eq),
        "factor_seguridad": factor_seguridad,
        "es_seguro": es_seguro,
        "estado": estado,
    }


def _evaluar_razon_falla(razon: float, esfuerzo_equivalente: float) -> dict[str, Any]:
    """Convierte una razón inversa de seguridad (1/n) en el diccionario estándar de falla."""
    if razon <= _TOLERANCIA_CERO:
        return {
            "esfuerzo_equivalente": 0.0,
            "factor_seguridad": None,
            "es_seguro": True,
            "estado": "SIN CARGA",
        }

    factor_seguridad = float(1.0 / razon)
    if abs(factor_seguridad - 1.0) <= _TOLERANCIA_LIMITE:
        estado = "LIMITE"
        es_seguro = True
    elif factor_seguridad > 1.0:
        estado = "SEGURO"
        es_seguro = True
    else:
        estado = "FALLA"
        es_seguro = False

    return {
        "esfuerzo_equivalente": float(esfuerzo_equivalente),
        "factor_seguridad": factor_seguridad,
        "es_seguro": es_seguro,
        "estado": estado,
    }


def _calcular_coulomb_mohr_par(s1: float, s2: float, st: float, sc: float) -> dict[str, Any]:
    """Evalúa Mohr-Coulomb (Dúctil o Frágil) para resistencias (st, sc) con s1 >= s2."""
    if s1 >= 0.0 and s2 >= 0.0:
        razon = s1 / st
        zona = "Cuadrante I (σ1 ≥ σ2 ≥ 0)"
    elif s1 >= 0.0 and s2 < 0.0:
        razon = (s1 / st) - (s2 / sc)
        zona = "Cuadrante IV (σ1 ≥ 0 > σ2)"
    else:
        razon = abs(s2) / sc
        zona = "Cuadrante III (0 > σ1 ≥ σ2)"

    res = _evaluar_razon_falla(razon, razon * st)
    res["zona"] = zona
    return res


def _calcular_mohr_modificado(s1: float, s2: float, sut: float, suc: float) -> dict[str, Any]:
    """Evalúa el criterio de Mohr Modificado (Shigley) para materiales frágiles con s1 >= s2."""
    if s1 >= 0.0 and s2 >= 0.0:
        razon = s1 / sut
        zona = "Cuadrante I (σ1 ≥ σ2 ≥ 0)"
    elif s1 >= 0.0 and s2 < 0.0:
        if abs(s2) <= s1 + _TOLERANCIA_CERO:
            razon = s1 / sut
            zona = "Cuadrante IV (|σ2| ≤ σ1)"
        else:
            razon = ((suc - sut) * s1) / (suc * sut) - (s2 / suc)
            zona = "Cuadrante IV (|σ2| > σ1)"
    else:
        razon = abs(s2) / suc
        zona = "Cuadrante III (0 > σ1 ≥ σ2)"

    res = _evaluar_razon_falla(razon, razon * sut)
    res["zona"] = zona
    return res


def calcular_criterios_falla(
    sigma_1: float,
    sigma_2: float,
    sy: float | None = None,
    *,
    syc: float | None = None,
    sut: float | None = None,
    suc: float | None = None,
    tipo_material: str = "ductil",
) -> dict[str, Any]:
    """Calcula criterios de falla estática dúctiles (VM, Tresca, MC-Dúctil) y frágiles (MC-Frágil, Mohr Modificado)."""
    s1_raw = _validar_numero_finito(sigma_1, "sigma_1")
    s2_raw = _validar_numero_finito(sigma_2, "sigma_2")
    s1 = max(s1_raw, s2_raw)
    s2 = min(s1_raw, s2_raw)

    if tipo_material not in ("ductil", "fragil"):
        raise ValueError("'tipo_material' debe ser 'ductil' o 'fragil'.")

    limite_fluencia: float | None = None
    if sy is not None:
        limite_fluencia = _validar_numero_finito(sy, "sy")
        if limite_fluencia <= 0.0:
            raise ValueError("El límite de fluencia 'sy' debe ser estrictamente positivo (> 0).")

    limite_syc: float | None = None
    if syc is not None:
        limite_syc = _validar_numero_finito(syc, "syc")
        if limite_syc <= 0.0:
            raise ValueError("El límite de fluencia en compresión 'syc' debe ser estrictamente positivo (> 0).")

    limite_sut: float | None = None
    limite_suc: float | None = None
    if sut is not None or suc is not None:
        if sut is None or suc is None:
            raise ValueError("Para criterios frágiles debes indicar tanto 'sut' como 'suc'.")
        limite_sut = _validar_numero_finito(sut, "sut")
        limite_suc = _validar_numero_finito(suc, "suc")
        if limite_sut <= 0.0 or limite_suc <= 0.0:
            raise ValueError("Las resistencias últimas 'sut' y 'suc' deben ser estrictamente positivas (> 0).")

    if limite_fluencia is None and (limite_sut is None or limite_suc is None):
        raise ValueError("Debes proporcionar 'sy' (dúctil) o 'sut' y 'suc' (frágil).")

    principales_3d = sorted([s1, s2, 0.0], reverse=True)
    sigma_a, sigma_b, sigma_c = principales_3d

    eval_vm: dict[str, Any] | None = None
    eval_tresca: dict[str, Any] | None = None
    eval_mc_ductil: dict[str, Any] | None = None
    criterio_mas_conservador = "Equivalentes"

    if limite_fluencia is not None:
        termino_vm = max(0.0, s1 * s1 - s1 * s2 + s2 * s2)
        sigma_von_mises = float(np.sqrt(termino_vm))
        sigma_tresca = float(sigma_a - sigma_c)
        eval_vm = _evaluar_estado_criterio(sigma_von_mises, limite_fluencia)
        eval_tresca = _evaluar_estado_criterio(sigma_tresca, limite_fluencia)
        syc_efectivo = limite_syc if limite_syc is not None else limite_fluencia
        eval_mc_ductil = _calcular_coulomb_mohr_par(s1, s2, limite_fluencia, syc_efectivo)

        if sigma_tresca > sigma_von_mises + _TOLERANCIA_LIMITE:
            criterio_mas_conservador = "Tresca"

    eval_mc_fragil: dict[str, Any] | None = None
    eval_mohr_mod: dict[str, Any] | None = None
    if limite_sut is not None and limite_suc is not None:
        eval_mc_fragil = _calcular_coulomb_mohr_par(s1, s2, limite_sut, limite_suc)
        eval_mohr_mod = _calcular_mohr_modificado(s1, s2, limite_sut, limite_suc)
        if limite_fluencia is None:
            n_mcf = eval_mc_fragil["factor_seguridad"]
            n_mm = eval_mohr_mod["factor_seguridad"]
            if n_mcf is not None and n_mm is not None and n_mcf + _TOLERANCIA_LIMITE < n_mm:
                criterio_mas_conservador = "Mohr-Coulomb Frágil"
            else:
                criterio_mas_conservador = "Equivalentes"

    mismo_signo_principales = bool(
        (s1 > _TOLERANCIA_CERO and s2 > _TOLERANCIA_CERO) or (s1 < -_TOLERANCIA_CERO and s2 < -_TOLERANCIA_CERO)
    )

    return {
        "tipo_material": tipo_material,
        "sy": limite_fluencia,
        "syc": limite_syc if limite_syc is not None else limite_fluencia,
        "sut": limite_sut,
        "suc": limite_suc,
        "principales_3d": [float(sigma_a), float(sigma_b), float(sigma_c)],
        "von_mises": eval_vm,
        "tresca": eval_tresca,
        "mohr_coulomb_ductil": eval_mc_ductil,
        "mohr_coulomb_fragil": eval_mc_fragil,
        "mohr_modificado": eval_mohr_mod,
        "criterio_mas_conservador": criterio_mas_conservador,
        "mismo_signo_principales": mismo_signo_principales,
    }


def generar_puntos_circulo(
    sigma_prom: float,
    radio: float,
    num_puntos: int = 361,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera coordenadas (sigma, tau) para trazar el Círculo de Mohr."""
    centro = _validar_numero_finito(sigma_prom, "sigma_prom")
    r = _validar_numero_finito(radio, "radio")
    if r < 0.0:
        raise ValueError("'radio' no puede ser negativo.")
    if int(num_puntos) < 8:
        raise ValueError("'num_puntos' debe ser al menos 8.")

    angulos = np.linspace(0.0, 2.0 * np.pi, int(num_puntos))
    sigma_vals = centro + r * np.cos(angulos)
    tau_vals = r * np.sin(angulos)
    return sigma_vals, tau_vals


def calcular_mohr_2d(
    sigma_x: float,
    sigma_y: float,
    tau_xy: float,
    theta_deg: float = 0.0,
    sy: float | None = None,
    unidades: str = "MPa",
    *,
    kt: float = 1.0,
    kts: float = 1.0,
    syc: float | None = None,
    sut: float | None = None,
    suc: float | None = None,
    tipo_material: str = "ductil",
) -> dict[str, Any]:
    """Calcula el estado completo del Círculo de Mohr 2D y criterios de falla estática.

    Args:
        sigma_x: Esfuerzo normal nominal en el eje x.
        sigma_y: Esfuerzo normal nominal en el eje y.
        tau_xy: Esfuerzo cortante nominal en el plano xy.
        theta_deg: Ángulo de rotación del elemento en grados (positivo antihorario).
        sy: Límite de fluencia en tracción (opcional).
        unidades: Unidad de esfuerzo (`"MPa"` o `"ksi"`).
        kt: Factor de concentración de esfuerzos normal (>= 1.0).
        kts: Factor de concentración de esfuerzos cortante (>= 1.0).
        syc: Límite de fluencia en compresión (opcional, por defecto igual a `sy`).
        sut: Resistencia última en tracción (opcional, para criterios frágiles).
        suc: Resistencia última en compresión (opcional, para criterios frágiles).
        tipo_material: `"ductil"` o `"fragil"`.

    Returns:
        Diccionario estructurado con claves `entradas`, `circulo`, `principales`,
        `plano_rotado` y `falla`, listo para graficar, renderizar en LaTeX o enviar
        al tutor de IA.
    """
    if unidades not in UNIDADES_VALIDAS:
        raise ValueError(f"Unidades inválidas '{unidades}'. Valores permitidos: {UNIDADES_VALIDAS}.")

    sx_nom = _validar_numero_finito(sigma_x, "sigma_x")
    sy_nom = _validar_numero_finito(sigma_y, "sigma_y")
    txy_nom = _validar_numero_finito(tau_xy, "tau_xy")
    theta = _validar_numero_finito(theta_deg, "theta_deg")
    kt_val = _validar_numero_finito(kt, "kt")
    kts_val = _validar_numero_finito(kts, "kts")
    if kt_val < 1.0:
        raise ValueError("El concentrador normal 'kt' debe ser mayor o igual a 1.0.")
    if kts_val < 1.0:
        raise ValueError("El concentrador cortante 'kts' debe ser mayor o igual a 1.0.")

    sx = float(kt_val * sx_nom)
    sy_esf = float(kt_val * sy_nom)
    txy = float(kts_val * txy_nom)

    limite_fluencia: float | None = None
    if sy is not None:
        limite_fluencia = _validar_numero_finito(sy, "sy")
        if limite_fluencia <= 0.0:
            raise ValueError("El límite de fluencia 'sy' debe ser estrictamente positivo (> 0).")

    sigma_prom = 0.5 * (sx + sy_esf)
    semidiferencia = 0.5 * (sx - sy_esf)
    radio = float(np.hypot(semidiferencia, txy))

    sigma_1 = float(sigma_prom + radio)
    sigma_2 = float(sigma_prom - radio)
    principales_3d = sorted([sigma_1, sigma_2, 0.0], reverse=True)
    tau_max_plano = float(radio)
    tau_max_abs = float(0.5 * (principales_3d[0] - principales_3d[2]))

    es_hidrostatico = bool(radio <= _TOLERANCIA_CERO)
    if es_hidrostatico:
        theta_p1_deg = 0.0
        theta_p2_deg = 90.0
        theta_s_deg = 45.0
    else:
        angulo_2theta_p1 = float(np.degrees(np.arctan2(2.0 * txy, sx - sy_esf)))
        theta_p1_deg = _normalizar_angulo_90(0.5 * angulo_2theta_p1)
        theta_p2_deg = _normalizar_angulo_90(theta_p1_deg + 90.0)
        theta_s_deg = _normalizar_angulo_90(theta_p1_deg - 45.0)

    plano_rotado = calcular_esfuerzos_rotados(sx, sy_esf, txy, theta)
    hay_criterio = limite_fluencia is not None or (sut is not None and suc is not None)
    falla = (
        calcular_criterios_falla(
            sigma_1,
            sigma_2,
            limite_fluencia,
            syc=syc,
            sut=sut,
            suc=suc,
            tipo_material=tipo_material,
        )
        if hay_criterio
        else None
    )

    return {
        "entradas": {
            "sigma_x": float(sx),
            "sigma_y": float(sy_esf),
            "tau_xy": float(txy),
            "sigma_x_nominal": float(sx_nom),
            "sigma_y_nominal": float(sy_nom),
            "tau_xy_nominal": float(txy_nom),
            "kt": float(kt_val),
            "kts": float(kts_val),
            "concentrador_activo": bool(kt_val > 1.0 + _TOLERANCIA_CERO or kts_val > 1.0 + _TOLERANCIA_CERO),
            "theta_deg": float(theta),
            "sy": limite_fluencia,
            "unidades": unidades,
        },
        "circulo": {
            "sigma_prom": float(sigma_prom),
            "radio": float(radio),
            "punto_x": [float(sx), float(txy)],
            "punto_y": [float(sy_esf), float(-txy)],
            "es_hidrostatico": es_hidrostatico,
        },
        "principales": {
            "sigma_1": float(sigma_1),
            "sigma_2": float(sigma_2),
            "principales_3d": [float(val) for val in principales_3d],
            "tau_max_plano": float(tau_max_plano),
            "tau_max_abs": float(tau_max_abs),
            "theta_p1_deg": float(theta_p1_deg),
            "theta_p2_deg": float(theta_p2_deg),
            "theta_s_deg": float(theta_s_deg),
        },
        "plano_rotado": plano_rotado,
        "falla": falla,
    }
