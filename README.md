# MecánikLab ⚙️

Laboratorio web interactivo de **Mecánica de Materiales y Diseño Mecánico** desarrollado en Python y Streamlit.

Su núcleo sigue una arquitectura **100% determinista (0 tokens)**: todos los cálculos de esfuerzos, diagramas, criterios de falla y búsqueda de puntos críticos se resuelven en Python/NumPy. Las herramientas de **Lectura de Fotos** y **Tutor IA** con Gemini son completamente opcionales.

---

## Módulos disponibles

1. **Esfuerzos y Falla Estática (Mohr 2D):** transformación de esfuerzos en cualquier ángulo $\theta$, esfuerzos principales, Círculo de Mohr 2D/3D, concentradores ($K_t, K_{ts}$), catálogo de materiales de Shigley y criterios dúctiles/frágiles (Von Mises, Tresca, Mohr-Coulomb y Mohr Modificado).
2. **Recipientes a Presión (Cilindro y Esfera):** selector visual acotado, criterio automático pared delgada vs. gruesa (ecuaciones de Lamé), distribución radial $\sigma_r(r), \sigma_\theta(r)$ y cargas combinadas ($F, T$).
3. **Vigas, Ejes y Esfuerzos Combinados (Singularidad):** diagramas $V(x)$ y $M(x)$ por Macaulay, secciones rectangular/circular/hueca/Perfil I/Perfil T, búsqueda del punto crítico e inspector de esfuerzos.
4. **Esfuerzos Combinados 3D (Postes y Ménsulas):** modelado espacial por tramos con plantillas visuales, cargas 3D por dirección $D \to E$, traslación $\vec{M} = \vec{r} \times \vec{F}$, sugerencia automática de puntos críticos e inspección libre sobre el corte.

---

## 1. Ejecución en local

Desde la raíz del repositorio:

```bash
pip install -r ing-tutor-app/requirements.txt
streamlit run ing-tutor-app/app.py
```

### Clave de Gemini en local (opcional)

Sin ninguna API Key, todos los cálculos, gráficos Plotly, ecuaciones LaTeX y exportación/importación `.json` funcionan al 100%.

Si quieres habilitar también **Importar desde Foto** y **Tutor IA**:

1. Copia `ing-tutor-app/.env.example` a `ing-tutor-app/.env`:
   ```bash
   cp ing-tutor-app/.env.example ing-tutor-app/.env
   ```
2. Coloca tu clave de Google AI Studio dentro de `ing-tutor-app/.env`:
   ```env
   GEMINI_API_KEY=tu_clave_real_aqui
   ```
   *(El archivo `.env` está protegido por `.gitignore` para no subirse a GitHub.)*

---

## 2. Despliegue gratuito en Streamlit Community Cloud

Puedes publicar MecánikLab en internet gratis para que tus compañeros accedan desde cualquier navegador sin instalar nada:

1. **Sube este repositorio a GitHub** (público o privado; verifica antes con `git status` que `.env` y `.venv/` **no** aparecen).
2. Entra a [share.streamlit.io](https://share.streamlit.io/) e inicia sesión con tu cuenta de GitHub.
3. Haz clic en **Create app** (o **New app**) y completa:
   - **Repository:** tu usuario/repositorio (por ejemplo `tu-usuario/mechvisualizer`).
   - **Branch:** `main` (o la rama que estés usando).
   - **Main file path:** `ing-tutor-app/app.py`
4. Streamlit detectará automáticamente `ing-tutor-app/requirements.txt` y `.streamlit/config.toml`.
5. Haz clic en **Deploy** y comparte el enlace generado (`https://...streamlit.app`).

---

## 3. Uso de IA y API Key en la versión desplegada (opcional)

La aplicación resuelve la `GEMINI_API_KEY` siguiendo este orden de prioridad:

1. **Barra lateral de la sesión (`🔑 API Key Gemini (opcional)`):** cada compañero puede pegar temporalmente su propia clave gratuita de Google AI Studio solo para su sesión en el navegador.
2. **Streamlit Cloud Secrets (`Settings → Secrets`):** si deseas compartir una clave institucional o de grupo en la app desplegada, abre **Settings → Secrets** en el panel de Streamlit Community Cloud y pega:
   ```toml
   GEMINI_API_KEY = "tu_clave_de_gemini_aqui"
   ```
3. **Archivo `.env` / variables de entorno locales:** utilizado en ejecuciones locales.

Si no se configura ninguna clave en ninguno de los 3 niveles, **toda la plataforma determinista (0 tokens) seguirá operando normalmente** sin errores ni bloqueos.

---

## 4. Pruebas unitarias

```bash
pytest ing-tutor-app/tests -v
```
