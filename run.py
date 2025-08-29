from app import iniciar_solo_gradio

if __name__ == "__main__":
    print("🚀 ¡Iniciando el Asistente Local de IA, bro!")
    print("🎨 Lanzando la interfaz de Gradio...")
    print("💡 Asegúrate de que la variable de entorno LOCAL_LLM_PATH apunte a tu modelo GGUF.")
    print("Puedes acceder a la interfaz en la URL que aparecerá a continuación (normalmente http://127.0.0.1:7860).")

    # Iniciar la interfaz de Gradio.
    # El parámetro share=True permite acceder desde otros dispositivos en la misma red.
    iniciar_solo_gradio(share=True)
