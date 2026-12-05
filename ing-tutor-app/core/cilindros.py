"""Módulo determinista de cilindros a presión (pared delgada y pared gruesa — Lamé).

Unidades consistentes soportadas:
- `unidades == "MPa"`: radios y espesor en `mm`, presiones/esfuerzos en `MPa`,
  carga axial en `kN`, torque en `N·m`.
- `unidades == "ksi"`: radios y espesor en `in`, presiones/esfuerzos en `ksi`,
  carga axial en `kip`, torque en `kip·in`.

Todos los cálculos son 100% deterministas en NumPy y convergen a `calcular_mohr_2d`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.mohr import (
    UNIDADES_VALIDAS,
    _evaluar_estado_criterio,
    _validar_numero_finito,
    calcular_mohr_2d,
)

GEOMETRIAS_VALIDAS: tuple[str, ...] = ("cilindro", "esfera")
MODOS_TEORIA_VALIDOS: tuple[str, ...] = ("auto", "pared_delgada", "pared_gruesa")
_TOLERANCIA: float = 1e-9
_TOLERANCIA_CERO: float = 1e-12


def _resolver_geometria(
    r_i: float,
    r_o: float | None,
    espesor: float | None,
) -> tuple[float, float, float]:
    """Valida y resuelve (r_i, r_o, espesor) asegurando consistencia geométrica."""
    ri = _validar_numero_finito(r_i, "r_i")
    if ri <= 0.0:
        raise ValueError("El radio interno 'r_i' debe ser estrictamente positivo (> 0).")

    if r_o is None and espesor is None:
        raise ValueError("Debes proporcionar 'r_o' o 'espesor'.")

    if r_o is not None and espesor is not None:
        ro = _validar_numero_finito(r_o, "r_o")
        t = _validar_numero_finito(espesor, "espesor")
        if abs((ro - ri) - t) > 1e-6:
            raise ValueError(
                f"Geometría inconsistente: r_o - r_i ({ro - ri:g}) no coincide con espesor ({t:g})."
            )
    elif r_o is not None:
        ro = _validar_numero_finito(r_o, "r_o")
        t = ro - ri
    else:
        t = _validar_numero_finito(espesor, "espesor")  # type: ignore[arg-type]
        ro = ri + t

    if t <= 0.0 or ro <= ri:
        raise ValueError("El espesor debe ser > 0 y el radio externo 'r_o' mayor que 'r_i'.")
    return float(ri), float(ro), float(t)


def _evaluar_punto_radial(
    r: float,
    ri: float,
    ro: float,
    t: float,
    pi: float,
    po: float,
    extremos_cerrados: bool,
    sigma_z_ext: float,
    torque_efectivo: float,
    j_polar: float,
    teoria_aplicada: str,
    geometria: str = "cilindro",
) -> dict[str, Any]:
    """Evalúa esfuerzos normales, cortante, principales 3D y equivalentes en un radio r."""
    if geometria == "esfera":
        if teoria_aplicada == "pared_gruesa":
            denom = ro**3 - ri**3
            c1 = (pi * (ri**3) - po * (ro**3)) / denom
            c2 = ((pi - po) * (ri**3) * (ro**3)) / denom
            r3 = r**3
            sigma_theta = c1 + 0.5 * c2 / r3
            sigma_phi = sigma_theta
            sigma_r = c1 - c2 / r3
        else:
            delta_p = pi - po
            sigma_theta = (delta_p * ri) / (2.0 * t)
            sigma_phi = sigma_theta
            sigma_r = 0.0

        sigma_z_presion = sigma_phi
        sigma_z = sigma_phi
        tau_theta_z = 0.0
        principales_3d = sorted([sigma_theta, sigma_phi, sigma_r], reverse=True)
    else:
        if teoria_aplicada == "pared_gruesa":
            denom = ro * ro - ri * ri
            c1 = (pi * ri * ri - po * ro * ro) / denom
            c2 = ((pi - po) * ri * ri * ro * ro) / denom
            r2 = r * r
            sigma_theta = c1 + c2 / r2
            sigma_r = c1 - c2 / r2
            sigma_z_presion = c1 if extremos_cerrados else 0.0
        else:
            delta_p = pi - po
            sigma_theta = delta_p * ri / t
            sigma_r = 0.0
            sigma_z_presion = (delta_p * ri / (2.0 * t)) if extremos_cerrados else 0.0

        sigma_phi = sigma_theta
        sigma_z = sigma_z_presion + sigma_z_ext
        tau_theta_z = (torque_efectivo * r) / j_polar

        # Principales exactos en el plano tangente (θ, z) y tercer principal exacto σ_r
        sigma_prom_tz = 0.5 * (sigma_theta + sigma_z)
        radio_tz = float(np.hypot(0.5 * (sigma_theta - sigma_z), tau_theta_z))
        sigma_pa = sigma_prom_tz + radio_tz
        sigma_pb = sigma_prom_tz - radio_tz
        principales_3d = sorted([sigma_pa, sigma_pb, sigma_r], reverse=True)

    # Von Mises 3D exacto en coordenadas principales (s1, s2, s3)
    s1, s2, s3 = principales_3d
    vm_3d = float(np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2)))
    tresca_3d = float(s1 - s3)

    return {
        "r": float(r),
        "sigma_theta": float(sigma_theta),
        "sigma_phi": float(sigma_phi),
        "sigma_r": float(sigma_r),
        "sigma_z": float(sigma_z),
        "sigma_z_presion": float(sigma_z_presion),
        "tau_theta_z": float(tau_theta_z),
        "principales_3d": [float(val) for val in principales_3d],
        "sigma_vm_3d": float(vm_3d),
        "sigma_tresca_3d": float(tresca_3d),
    }


def _evaluar_falla_3d(sigma_vm_3d: float, sigma_tresca_3d: float, sy: float) -> dict[str, Any]:
    """Evalúa los criterios 3D exactos de Von Mises y Tresca frente a Sy."""
    eval_vm = _evaluar_estado_criterio(sigma_vm_3d, sy)
    eval_tresca = _evaluar_estado_criterio(sigma_tresca_3d, sy)
    criterio_mas_conservador = "Tresca" if sigma_tresca_3d > sigma_vm_3d + _TOLERANCIA else "Equivalentes"
    return {
        "sy": float(sy),
        "von_mises": eval_vm,
        "tresca": eval_tresca,
        "criterio_mas_conservador": criterio_mas_conservador,
    }


def _calcular_falla_3d_desde_punto(
    pt: dict[str, Any],
    geom_norm: str,
    limite_fluencia: float | None,
    kt_val: float,
    kts_val: float,
) -> dict[str, Any] | None:
    """Calcula la evaluación triaxial 3D de fluencia en un punto radial considerando Kt y Kts."""
    if limite_fluencia is None:
        return None
    if kt_val == 1.0 and kts_val == 1.0:
        return _evaluar_falla_3d(pt["sigma_vm_3d"], pt["sigma_tresca_3d"], limite_fluencia)

    if geom_norm == "esfera":
        principales_3d_eff = sorted(
            [
                kt_val * pt["sigma_theta"],
                kt_val * pt["sigma_phi"],
                kt_val * pt["sigma_r"],
            ],
            reverse=True,
        )
    else:
        st_c = kt_val * pt["sigma_theta"]
        sz_c = kt_val * pt["sigma_z"]
        sr_c = kt_val * pt["sigma_r"]
        tau_c = kts_val * pt["tau_theta_z"]
        s_prom = 0.5 * (st_c + sz_c)
        rad = float(np.hypot(0.5 * (st_c - sz_c), tau_c))
        principales_3d_eff = sorted([s_prom + rad, s_prom - rad, sr_c], reverse=True)

    s1_e, s2_e, s3_e = principales_3d_eff
    vm_3d_eff = float(
        np.sqrt(0.5 * ((s1_e - s2_e) ** 2 + (s2_e - s3_e) ** 2 + (s3_e - s1_e) ** 2))
    )
    tresca_3d_eff = float(s1_e - s3_e)
    return _evaluar_falla_3d(vm_3d_eff, tresca_3d_eff, limite_fluencia)


def calcular_cilindro_presion(
    r_i: float,
    r_o: float | None = None,
    espesor: float | None = None,
    p_i: float = 0.0,
    p_o: float = 0.0,
    extremos_cerrados: bool = True,
    carga_axial: float = 0.0,
    torque: float = 0.0,
    modo_teoria: str = "auto",
    sy: float | None = None,
    unidades: str = "MPa",
    num_puntos: int = 61,
    geometria: str = "cilindro",
    *,
    syc: float | None = None,
    sut: float | None = None,
    suc: float | None = None,
    tipo_material: str = "ductil",
    kt: float = 1.0,
    kts: float = 1.0,
) -> dict[str, Any]:
    """Calcula esfuerzos en recipientes (cilindro o esfera) de pared delgada o gruesa (Lamé)."""
    if unidades not in UNIDADES_VALIDAS:
        raise ValueError(f"Unidades inválidas '{unidades}'. Valores permitidos: {UNIDADES_VALIDAS}.")
    geom_norm = str(geometria or "cilindro").strip().lower()
    if geom_norm not in GEOMETRIAS_VALIDAS:
        raise ValueError(
            f"Geometría inválida '{geometria}'. Valores permitidos: {GEOMETRIAS_VALIDAS}."
        )
    if modo_teoria not in MODOS_TEORIA_VALIDOS:
        raise ValueError(
            f"Modo de teoría inválido '{modo_teoria}'. Valores permitidos: {MODOS_TEORIA_VALIDOS}."
        )
    if int(num_puntos) < 5:
        raise ValueError("'num_puntos' debe ser al menos 5.")

    ri, ro, t = _resolver_geometria(r_i, r_o, espesor)
    pi = _validar_numero_finito(p_i, "p_i")
    po = _validar_numero_finito(p_o, "p_o")
    if pi < 0.0 or po < 0.0:
        raise ValueError("Las presiones 'p_i' y 'p_o' deben ser >= 0.")

    f_axial = _validar_numero_finito(carga_axial, "carga_axial")
    t_momento = _validar_numero_finito(torque, "torque")
    cerrados = bool(extremos_cerrados)

    limite_fluencia: float | None = None
    if sy is not None:
        limite_fluencia = _validar_numero_finito(sy, "sy")
        if limite_fluencia <= 0.0:
            raise ValueError("El límite de fluencia 'sy' debe ser estrictamente positivo (> 0).")

    relacion_r_t = ri / t
    teoria_recomendada = "pared_delgada" if relacion_r_t >= 10.0 else "pared_gruesa"
    teoria_aplicada = teoria_recomendada if modo_teoria == "auto" else modo_teoria

    advertencias: list[str] = []
    if teoria_aplicada == "pared_delgada" and relacion_r_t < 10.0:
        advertencias.append(
            f"Relación r_i/t = {relacion_r_t:.2f} < 10: la teoría de pared delgada subestima "
            "el gradiente de esfuerzos; se recomienda usar ecuaciones de Lamé (pared gruesa)."
        )

    area = float(np.pi * (ro**2 - ri**2))
    j_polar = float(0.5 * np.pi * (ro**4 - ri**4))

    if unidades == "MPa":
        unidad_long = "mm"
        unidad_axial = "kN"
        unidad_torque = "N·m"
        factor_f = 1e3
        factor_t = 1e3
    else:
        unidad_long = "in"
        unidad_axial = "kip"
        unidad_torque = "kip·in"
        factor_f = 1.0
        factor_t = 1.0

    sigma_z_ext = (f_axial * factor_f) / area
    torque_efectivo = t_momento * factor_t

    if geom_norm == "esfera":
        if abs(f_axial) > _TOLERANCIA_CERO or abs(t_momento) > _TOLERANCIA_CERO:
            advertencias.append(
                "En recipientes esféricos no aplican carga axial ni torque combinado sobre un eje longitudinal; "
                "se evalúa únicamente el estado biaxial/esférico por presión."
            )
        f_axial = 0.0
        t_momento = 0.0
        sigma_z_ext = 0.0
        torque_efectivo = 0.0

    if teoria_aplicada == "pared_gruesa":
        if geom_norm == "esfera":
            denom = ro**3 - ri**3
            c1 = (pi * (ri**3) - po * (ro**3)) / denom
            c2 = ((pi - po) * (ri**3) * (ro**3)) / denom
        else:
            denom = ro * ro - ri * ri
            c1 = (pi * ri * ri - po * ro * ro) / denom
            c2 = ((pi - po) * ri * ri * ro * ro) / denom
    else:
        c1 = 0.0
        c2 = 0.0

    radios = np.linspace(ri, ro, int(num_puntos))
    perfil_r: list[float] = []
    perfil_st: list[float] = []
    perfil_sr: list[float] = []
    perfil_sz: list[float] = []
    perfil_tau: list[float] = []
    perfil_vm: list[float] = []
    perfil_tr: list[float] = []

    puntos_evaluados: list[dict[str, Any]] = []
    for rad in radios:
        pt = _evaluar_punto_radial(
            r=float(rad),
            ri=ri,
            ro=ro,
            t=t,
            pi=pi,
            po=po,
            extremos_cerrados=cerrados,
            sigma_z_ext=sigma_z_ext,
            torque_efectivo=torque_efectivo,
            j_polar=j_polar,
            teoria_aplicada=teoria_aplicada,
            geometria=geom_norm,
        )
        puntos_evaluados.append(pt)
        perfil_r.append(pt["r"])
        perfil_st.append(pt["sigma_theta"])
        perfil_sr.append(pt["sigma_r"])
        perfil_sz.append(pt["sigma_z"])
        perfil_tau.append(pt["tau_theta_z"])
        perfil_vm.append(pt["sigma_vm_3d"])
        perfil_tr.append(pt["sigma_tresca_3d"])

    punto_interno = puntos_evaluados[0]
    punto_externo = puntos_evaluados[-1]

    # Seleccionar punto crítico por máximo σ'_VM,3D (en empate priorizar pared interna)
    indice_critico = 0
    max_vm = puntos_evaluados[0]["sigma_vm_3d"]
    for idx in range(1, len(puntos_evaluados)):
        if puntos_evaluados[idx]["sigma_vm_3d"] > max_vm + _TOLERANCIA:
            max_vm = puntos_evaluados[idx]["sigma_vm_3d"]
            indice_critico = idx
    punto_critico = dict(puntos_evaluados[indice_critico])

    if indice_critico == 0:
        ubicacion_critica = "pared_interna"
    elif indice_critico == len(puntos_evaluados) - 1:
        ubicacion_critica = "pared_externa"
    else:
        ubicacion_critica = "interior_espesor"

    # Convergencia hacia calcular_mohr_2d en el plano más representativo del punto crítico
    if geom_norm == "esfera":
        if teoria_aplicada == "pared_gruesa":
            plano_mohr = "plano_theta_r"
            etiqueta_plano_mohr = "Plano meridiano-radial (θ, r) — Esfera"
            sx_mohr = punto_critico["sigma_theta"]
            sy_mohr = punto_critico["sigma_r"]
            txy_mohr = 0.0
        else:
            plano_mohr = "plano_theta_phi"
            etiqueta_plano_mohr = "Plano tangente biaxial (θ, φ) — Esfera"
            sx_mohr = punto_critico["sigma_theta"]
            sy_mohr = punto_critico["sigma_phi"]
            txy_mohr = 0.0
    elif teoria_aplicada == "pared_gruesa" and abs(t_momento) <= _TOLERANCIA_CERO:
        plano_mohr = "plano_theta_r"
        etiqueta_plano_mohr = "Plano circunferencial-radial (θ, r)"
        sx_mohr = punto_critico["sigma_theta"]
        sy_mohr = punto_critico["sigma_r"]
        txy_mohr = 0.0
    else:
        plano_mohr = "plano_theta_z"
        etiqueta_plano_mohr = "Plano tangente circunferencial-axial (θ, z)"
        sx_mohr = punto_critico["sigma_theta"]
        sy_mohr = punto_critico["sigma_z"]
        txy_mohr = punto_critico["tau_theta_z"]

    mohr_2d = calcular_mohr_2d(
        sigma_x=sx_mohr,
        sigma_y=sy_mohr,
        tau_xy=txy_mohr,
        theta_deg=0.0,
        sy=limite_fluencia,
        unidades=unidades,
        kt=kt,
        kts=kts,
        syc=syc,
        sut=sut,
        suc=suc,
        tipo_material=tipo_material,
    )

    kt_val = float(mohr_2d["entradas"]["kt"])
    kts_val = float(mohr_2d["entradas"]["kts"])
    falla_3d = _calcular_falla_3d_desde_punto(
        punto_critico,
        geom_norm,
        limite_fluencia,
        kt_val,
        kts_val,
    )

    return {
        "entradas": {
            "geometria": geom_norm,
            "r_i": float(ri),
            "r_o": float(ro),
            "espesor": float(t),
            "p_i": float(pi),
            "p_o": float(po),
            "extremos_cerrados": cerrados,
            "carga_axial": float(f_axial),
            "torque": float(t_momento),
            "modo_teoria": modo_teoria,
            "sy": limite_fluencia,
            "syc": syc,
            "sut": sut,
            "suc": suc,
            "tipo_material": tipo_material,
            "kt": kt_val,
            "kts": kts_val,
            "unidades": unidades,
            "unidad_longitud": unidad_long,
            "unidad_axial": unidad_axial,
            "unidad_torque": unidad_torque,
        },
        "clasificacion": {
            "relacion_r_t": float(relacion_r_t),
            "teoria_recomendada": teoria_recomendada,
            "teoria_aplicada": teoria_aplicada,
            "advertencias": advertencias,
        },
        "geometria": {
            "area_transversal": area,
            "momento_polar_j": j_polar,
            "sigma_z_externo": float(sigma_z_ext),
            "lame_c1": float(c1),
            "lame_c2": float(c2),
            "sigma_r_superficie_interna_ref": float(-pi),
        },
        "punto_interno": punto_interno,
        "punto_externo": punto_externo,
        "punto_critico": {
            **punto_critico,
            "ubicacion": ubicacion_critica,
            "plano_mohr": plano_mohr,
            "etiqueta_plano_mohr": etiqueta_plano_mohr,
        },
        "distribucion": {
            "r": perfil_r,
            "sigma_theta": perfil_st,
            "sigma_r": perfil_sr,
            "sigma_z": perfil_sz,
            "tau_theta_z": perfil_tau,
            "sigma_vm_3d": perfil_vm,
            "sigma_tresca_3d": perfil_tr,
        },
        "mohr_2d": mohr_2d,
        "falla_3d": falla_3d,
    }


def evaluar_radio_recipiente(
    resultado_cilindro: dict[str, Any],
    r_eval: float,
) -> dict[str, Any]:
    """Evalúa esfuerzos, Mohr 2D y criterios de falla en un radio arbitrario r in [r_i, r_o]."""
    ent = resultado_cilindro["entradas"]
    cla = resultado_cilindro["clasificacion"]
    geo = resultado_cilindro["geometria"]
    crit = resultado_cilindro["punto_critico"]

    ri = float(ent["r_i"])
    ro = float(ent["r_o"])
    t = float(ent["espesor"])
    r_num = _validar_numero_finito(r_eval, "r_eval")
    if r_num < ri - 1e-6 or r_num > ro + 1e-6:
        raise ValueError(
            f"El radio de evaluación r={r_num:g} está fuera del espesor [{ri:g}, {ro:g}]."
        )
    r_clamped = float(min(max(r_num, ri), ro))

    unidades = ent["unidades"]
    geom_norm = str(ent.get("geometria", "cilindro"))
    teoria_aplicada = str(cla["teoria_aplicada"])
    torque_efectivo = float(ent["torque"]) * (1e3 if unidades == "MPa" else 1.0)
    if geom_norm == "esfera":
        torque_efectivo = 0.0

    pt = _evaluar_punto_radial(
        r=r_clamped,
        ri=ri,
        ro=ro,
        t=t,
        pi=float(ent["p_i"]),
        po=float(ent["p_o"]),
        extremos_cerrados=bool(ent["extremos_cerrados"]),
        sigma_z_ext=float(geo["sigma_z_externo"]),
        torque_efectivo=torque_efectivo,
        j_polar=float(geo["momento_polar_j"]),
        teoria_aplicada=teoria_aplicada,
        geometria=geom_norm,
    )

    plano_mohr = str(crit["plano_mohr"])
    if plano_mohr == "plano_theta_r":
        sx_m, sy_m, txy_m = pt["sigma_theta"], pt["sigma_r"], 0.0
    elif plano_mohr == "plano_theta_phi":
        sx_m, sy_m, txy_m = pt["sigma_theta"], pt["sigma_phi"], 0.0
    else:
        sx_m, sy_m, txy_m = pt["sigma_theta"], pt["sigma_z"], pt["tau_theta_z"]

    sy_lim = ent.get("sy")
    kt_val = float(ent.get("kt", 1.0))
    kts_val = float(ent.get("kts", 1.0))
    mohr_2d = calcular_mohr_2d(
        sigma_x=sx_m,
        sigma_y=sy_m,
        tau_xy=txy_m,
        theta_deg=0.0,
        sy=sy_lim,
        unidades=unidades,
        kt=kt_val,
        kts=kts_val,
        syc=ent.get("syc"),
        sut=ent.get("sut"),
        suc=ent.get("suc"),
        tipo_material=ent.get("tipo_material", "ductil"),
    )
    falla_3d = _calcular_falla_3d_desde_punto(pt, geom_norm, sy_lim, kt_val, kts_val)
    es_critico = bool(abs(r_clamped - float(crit["r"])) <= max(1e-4, 0.015 * t))

    return {
        "r": r_clamped,
        "punto": {
            **pt,
            "plano_mohr": plano_mohr,
            "etiqueta_plano_mohr": crit["etiqueta_plano_mohr"],
        },
        "mohr_2d": mohr_2d,
        "falla_3d": falla_3d,
        "es_critico": es_critico,
    }
