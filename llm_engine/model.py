import os
from ctransformers import AutoModelForCausalLM

class LocalLLM:
    def __init__(self, model_path=None):
        """
        Initializes the LocalLLM engine.

        Args:
            model_path (str, optional): The path to the GGUF model file.
                                      If None, it will try to get it from an environment variable.
        """
        self.model = None
        # This is a placeholder path. The user will need to download a model and provide the path.
        # We will recommend a model in the README.md.
        self.model_path = model_path or os.environ.get("LOCAL_LLM_PATH", "path/to/your/model.gguf")

        if not os.path.exists(self.model_path):
            print(f"⚠️ Bro, el modelo no se encuentra en '{self.model_path}'.")
            print("➡️ Por favor, descarga un modelo GGUF y establece la ruta correcta como una variable de entorno (LOCAL_LLM_PATH) o directamente en el código.")
        else:
            self.load_model()

    def load_model(self):
        """Loads the GGUF model from the specified path."""
        print(f"🚀 Cargando el modelo desde '{self.model_path}'. Esto puede tardar un momento, bro...")
        try:
            # ToDo: Add more specific configurations like gpu_layers if needed.
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                model_type='llama', # This can be adapted depending on the model
                context_length=4096,
                max_new_tokens=1024,
                temperature=0.7,
                repetition_penalty=1.15
            )
            print("✅ ¡Listo, bro! Modelo cargado y listo para la acción.")
        except Exception as e:
            print(f"❌ Error catastrófico al cargar el modelo: {e}")
            self.model = None

    def generate_response(self, prompt: str) -> str:
        """
        Generates a response from the LLM based on a given prompt.

        Args:
            prompt (str): The input prompt for the model.

        Returns:
            str: The generated text from the model.
        """
        if not self.model:
            return "Lo siento, bro, el modelo no está cargado. No puedo procesar tu petición."

        print("🤔 Pensando, bro... Generando una respuesta.")
        try:
            response = self.model(prompt)
            print("✅ Respuesta generada.")
            return response
        except Exception as e:
            print(f"❌ Error durante la generación de texto: {e}")
            return f"Uups, algo salió mal, bro. Error: {e}"

    def get_summary(self, text: str) -> str:
        """
        Generates a summary of a given text.

        Args:
            text (str): The text to summarize.

        Returns:
            str: A summary of the text.
        """
        prompt = f"""
System: Eres un asistente de IA muy útil y amigable que se especializa en resumir textos. Tu usuario te llama "bro".

User: Bro, por favor resume el siguiente texto de forma clara y concisa:

--- TEXTO ---
{text[:4000]}
--- FIN DEL TEXTO ---

Summary:
"""
        response = self.generate_response(prompt)
        return f"¡Claro, bro! Aquí tienes el resumen:\n\n{response}"

    def get_general_answer(self, question: str, context: str = None) -> str:
        """
        Answers a general question, using context if provided.

        Args:
            question (str): The user's question.
            context (str, optional): The context retrieved from web search or documents.

        Returns:
            str: An answer to the question.
        """
        if context:
            prompt = f"""
System: Eres un asistente de IA superinteligente y amigable que ayuda con programación, tareas escolares y preguntas generales. Tu usuario te llama "bro". Utiliza el contexto proporcionado para dar la mejor respuesta posible.

User: Bro, tengo una pregunta: {question}

--- CONTEXTO PARA TU RESPUESA ---
{context[:4000]}
--- FIN DEL CONTEXTO ---

Answer:
"""
        else:
            prompt = f"""
System: Eres un asistente de IA superinteligente y amigable que ayuda con programación, tareas escolares y preguntas generales. Tu usuario te llama "bro".

User: Bro, ayúdame con esto: {question}

Answer:
"""

        response = self.generate_response(prompt)
        return f"¡Por supuesto, bro! Sobre tu pregunta '{question}', esto es lo que encontré:\n\n{response}"

    def get_conversation(self, topic: str, context: str) -> str:
        """
        Generates a conversation about a topic.

        Args:
            topic (str): The topic of the conversation.
            context (str): The context to base the conversation on.

        Returns:
            str: A generated conversation script.
        """
        prompt = f"""
System: Eres un guionista de IA creativo y amigable. Tu usuario te llama "bro". Tu tarea es crear un diálogo corto y entretenido entre dos personas sobre un tema, utilizando la información de contexto proporcionada.

User: Bro, crea una conversación sobre "{topic}". Usa esta información:

--- INFORMACIÓN DE CONTEXTO ---
{context[:4000]}
--- FIN DEL CONTEXTO ---

Conversation Script (e.g., **Persona A:** ...):
"""
        response = self.generate_response(prompt)
        return f"¡Sale una conversación sobre '{topic}', bro! Aquí la tienes:\n\n{response}"
