# TrailSim · simulador de tiempo de trail running

App web (Streamlit) que estima tu tiempo en una carrera de trail a partir de tus propias actividades. Recibe al menos 5 actividades anteriores (FIT o GPX con tiempos) y el GPX de la carrera. Entrega un PDF técnico con:

- tiempo probable y rango,
- probabilidad de cumplir los cortes,
- plan por abastos con techos de FC,
- nutrición por tramo,
- tu perfil de corredor,
- validación del modelo.

## Publicarla en Streamlit Community Cloud (gratis)

1. Crea un repositorio en GitHub (puede ser privado) y sube **todo el contenido de esta carpeta**. `app.py` debe quedar en la raíz.
2. Entra a <https://share.streamlit.io> con tu cuenta de GitHub y elige **Create app → Deploy a public app from GitHub**.
3. Selecciona el repositorio, la rama `main` y el archivo `app.py`.
4. En **Advanced settings**:
   - Python: **3.12**.
   - Opcional: en *Secrets*, pon `APP_PASSWORD = "la-clave-del-grupo"`. Así solo entra quien tenga la clave.
5. Pulsa **Deploy**. La primera instalación tarda unos minutos. `packages.txt` instala Pango, que WeasyPrint necesita para generar el PDF.
6. Comparte la URL `https://<tu-app>.streamlit.app` con el grupo.

Si WeasyPrint no pudiera instalarse, la app genera un PDF simplificado con matplotlib, así que la descarga nunca falla.

## Correrla en tu computadora

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

En Windows, WeasyPrint necesita GTK. Si no lo tienes, la app usa el PDF simplificado.

## Cómo usarla

1. **Actividades anteriores:** sube 5 o más (mejor 8–10). Marca como **Carrera** tus competencias, porque definen el nivel esperado; el resto queda como **Entrenamiento**. Si una actividad tuvo el altímetro descompuesto, activa *Corregir altitud* (usa el modelo de terreno Copernicus vía Open-Meteo y requiere internet), o desactiva *Usar*.
2. **La carrera:** sube el GPX oficial y llena fecha, hora de salida, zona horaria, tiempo límite y los abastos, uno por línea: `km; nombre; corte HH:MM`.
3. **Escenario:** cambio de forma esperado, terreno, lluvia y tiempo detenido (como en tus carreras o un objetivo).
4. **Simular** y descargar el PDF, el plan en CSV y el GPX con los abastos marcados para el reloj.

## El modelo, en breve

- **Segmentación:** el recorrido se divide en tramos de 200 m. El perfil se limpia con un filtro de mediana, se remuestrea cada 50 m y el desnivel se calcula con un umbral de 5 m. Con ese método, el GPX de Ultra Coahuila dio +3,781 m, frente a 3,780 m oficiales.
- **Calibración:** regresión robusta (Huber) del logaritmo de la velocidad en movimiento. Usa una curva suave según la pendiente, un término de fatiga `b·ln(1 + horas en movimiento)` y un efecto por actividad. Donde hay pocos datos de pendiente, la curva se apoya en el costo energético de Minetti et al. (2002). La incertidumbre se estima remuestreando actividades (bootstrap).
- **Nivel:** el de tus carreras. La variabilidad entre días sale de la dispersión entre ellas.
- **Ajustes del día de la carrera:**
  - Altitud: pérdida de 3–6% por cada 1,000 m sobre tu altitud de residencia más 500 m (mínimo 1,000 m).
  - Noche: 3–10% más lento, entre el anochecer y el amanecer civiles calculados con la fecha y las coordenadas.
  - Terreno, lluvia y cambio de forma.
- **Paradas:** se detectan cuando el desplazamiento neto en una ventana de ±30 s es menor a 0.3 m/s. Se usa la misma regla para calibrar y simular, aunque puede diferir del tiempo detenido que reporta Garmin.
- **Monte Carlo:** 2,000–10,000 carreras simuladas, tramo por tramo, con el reloj real (noche y día).
- **Validación:** dejando una carrera fuera, se predice cada carrera sin usarla. El error aparece en el PDF.

## Limitaciones

- Con pocas carreras, el rango es amplio. Agregar carreras lo estrecha.
- Si la carrera dura más que tu actividad más larga, la fatiga final es una extrapolación; el PDF lo avisa.
- No modela lesiones, abandono, errores de ruta ni calor extremo.

## Estructura

```
app.py                    interfaz Streamlit
trailsim_engine/io.py            lectura de FIT y GPX
trailsim_engine/course.py        limpieza de altitud, tramos y detección de paradas
trailsim_engine/model.py         calibración (curva por pendiente, fatiga, nivel)
trailsim_engine/simulate.py      Monte Carlo, plan por abastos y techos de FC
trailsim_engine/validate.py      validación dejando una carrera fuera
trailsim_engine/dem.py           corrección de altitud con modelo de terreno
trailsim_engine/charts.py        gráficas
trailsim_engine/report.py        contexto y PDF (WeasyPrint)
trailsim_engine/templates/       plantilla HTML del reporte
requirements.txt          dependencias de Python
packages.txt              dependencias del sistema (Streamlit Cloud)
.streamlit/config.toml    tema y límite de carga
```
