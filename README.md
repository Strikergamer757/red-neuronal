# Chat Resumidor Avanzado (Asistente Local)

Este es un asistente de IA local mejorado.

## Descripción

Este proyecto convierte un resumidor de texto en un asistente de IA completo que se ejecuta localmente en tu computadora. Utiliza un modelo de lenguaje grande (LLM) para proporcionar respuestas inteligentes y conversacionales.

## Características
- **Asistente de IA local:** Todo se procesa en tu máquina.
- **Capacidades Generales:** Puede ayudarte con programación, tareas escolares y más.
- **Procesamiento de Documentos:** Puede leer el contenido de enlaces web y archivos PDF para responder a tus preguntas.
- **Interfaz Limpia:** Utiliza Gradio para una interfaz de usuario web fácil de usar.

## Configuración y Ejecución

*Instrucciones más detalladas se añadirán aquí una vez que la integración del LLM esté completa.*

1. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Nota: El script principal `app.py` también intenta instalar dependencias automáticamente).*

2. **Descargar el modelo LLM:**
   - Necesitarás descargar un modelo de lenguaje en formato GGUF.
   - *Se proporcionará un enlace y el nombre del modelo recomendado.*

3. **Ejecutar la aplicación:**
   ```bash
   python run.py
   ```
   La aplicación se iniciará y te dará una URL para abrir en tu navegador.
