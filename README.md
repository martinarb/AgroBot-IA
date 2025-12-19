
PROYECTO: AGROBOT - ASISTENTE VIRTUAL CON RAG E IA GENERATIVA

DESCRIPCIÓN:
Este proyecto implementa un asistente virtual inteligente para un vivero. 
Utiliza una arquitectura RAG (Retrieval-Augmented Generation) para responder 
preguntas basándose estrictamente en el "Manual de Plantas" provisto.

TECNOLOGÍAS:
- Lenguaje: Python 3.9+
- API Framework: FastAPI
- LLM: Cohere (Modelo: command-r-plus-08-2024 / command-r-08-2024)
- Embeddings: Cohere (embed-multilingual-v3.0)
- Base de Datos Vectorial: ChromaDB (Local)


INSTRUCCIONES DE INSTALACIÓN Y EJECUCIÓN

PASO 1: INSTALAR DEPENDENCIAS
Abrir una terminal en la carpeta del proyecto y ejecutar:
> pip install -r requirements.txt

PASO 2: CONFIGURACIÓN DE VARIABLES DE ENTORNO
Crear un archivo llamado ".env" en la raíz del proyecto y agregar su API Key:
COHERE_API_KEY=tu_api_key_aqui

PASO 3: GENERACIÓN DE LA BASE DE DATOS (INGESTA)
Antes de iniciar el bot, es necesario procesar el PDF y crear los vectores.
Ejecutar el script de ingesta:
> python ingest.py
(Esto creará una carpeta "./chroma_db" con la base de datos vectorial)

PASO 4: INICIAR EL SERVIDOR (BACKEND)
Una vez creada la base de datos, iniciar la API:
> python main.py

El servidor se iniciará en: http://localhost:8000


CÓMO PROBAR LA API (ENDPOINTS)

Endpoint Principal: POST /ask
URL: http://localhost:8000/ask

Ejemplo de Body (JSON) para probar en Postman o ThunderClient:
{
  "question": "¿Qué plantas recomiendas para interior?",
  "chat_history": []
}


ESTRUCTURA DE ARCHIVOS

/chroma_db          -> Base de datos vectorial persistente (se genera automática).
ingest.py           -> Script ETL (Carga PDF, Chunks, Embeddings, Metadatos).
main.py             -> Servidor FastAPI, Router Semántico y Lógica RAG.
manual_plantas.pdf  -> Fuente de conocimiento.
requirements.txt    -> Lista de librerías necesarias.
README.txt          -> Este archivo.