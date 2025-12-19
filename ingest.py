import os
import re
from dotenv import load_dotenv

# Librerías de LangChain (La forma compatible con tu Main.py)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_chroma import Chroma

# 1. Configuración 
# Carga de variable de entorno
load_dotenv()
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

if not COHERE_API_KEY:
    raise ValueError("Error: No se encontró la COHERE_API_KEY en el archivo .env")

# 2. Ingesta de datos
# Cargamos datos no estructurados. PyPDFLoader extrae texto y metadatos básicos (página, fuente).
print("Cargando manual_plantas.pdf...")
loader = PyPDFLoader("manual_plantas.pdf")
raw_documents = loader.load()

# 3. CHUNKING (Preprocesamiento)
# Usamos RecursiveCharacterTextSplitter para un chunking más inteligente
# chunk_size=800: Elegimos un tamaño medio. Muy pequeño pierde contexto semántico;
# muy grande introduce "ruido" (información irrelevante) en el vector.
# chunk_overlap=100: Fundamental para mantener la continuidad entre fragmentos 
# y evitar cortar frases o ideas importantes a la mitad.
# Prioridad de separación para mantener párrafos juntos con separators=["\n\n", "\n", " ", ""] .
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,      
    chunk_overlap=100,   
    separators=["\n\n", "\n", " ", ""] 
)
chunks = text_splitter.split_documents(raw_documents)

# --- 4. ENRIQUECIMIENTO DE METADATOS (LA INNOVACIÓN CLAVE) ---
# Este paso es fundamental para que funcione el filtro en main.py
# Etiquetando las ubicaciones
# La búsqueda vectorial a veces se confunde (ej: trae plantas que dicen "NO apta para interior").
# Al crear una etiqueta fija ("Interior" o "Exterior"), forzamos al sistema a filtrar primero.
# BENEFICIO: Lo que nos da mas precison y ahorro de cómputo (buscamos en menos documentos).

for chunk in chunks:
    content = chunk.page_content.lower() # Convertimos a minúsculas para buscar fácil
    
    # Lógica simple de etiquetado 
    if "ubicación: interior" in content:
        chunk.metadata["Ubicación"] = "Interior"
    elif "ubicación: exterior" in content:
        chunk.metadata["Ubicación"] = "Exterior"
    elif "interior" in content and "exterior" not in content:
         chunk.metadata["Ubicación"] = "Interior"
    elif "exterior" in content and "interior" not in content:
         chunk.metadata["Ubicación"] = "Exterior"
    else:
        chunk.metadata["Ubicación"] = "Ambos" # Por si acaso

print(f"Se procesaron {len(chunks)} fragmentos y se etiquetaron.")

# 5. EMBEDDINGS E INDEXACIÓN
# JUSTIFICACIÓN TÉCNICA: multilingual-v3.0
# 1. Dominio del Idioma: Nuestra fuente de conocimiento (PDF) y las consultas 
#    de los usuarios son nativos en español.
# 2. Rendimiento Semántico: Aunque existen modelos más nuevos (v4), estos suelen
#    estar optimizados para inglés. El modelo 'multilingual-v3.0' proyecta mejor
#    las relaciones semánticas (sinónimos, contexto) en idiomas latinos.
# 3. Alineación Vectorial: Garantiza que la pregunta "quiero una flor" (query)
#    tenga una alta similitud coseno con el texto "produce inflorescencias" (documento),
#    algo que un modelo anglocéntrico podría pasar por alto.
# Usamos el wrapper de LangChain que maneja input_type="search_document" por detrás
print(" Generando embeddings con Cohere y guardando en ChromaDB...")

embeddings = CohereEmbeddings(
    model="embed-multilingual-v3.0", 
    cohere_api_key=COHERE_API_KEY
)

# Aseguramos que cada ejecución genere una base limpia
# para evitar duplicados si corremos el script varias veces.
import shutil
if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")
    print(" Base de datos anterior eliminada para una carga limpia.")

# Creación del Vector Store
# Chroma se encarga de:
# 1. Enviar texto a Cohere -> Recibir Vectores (floats).
# 2. Guardar Texto + Metadatos + Vectores en disco local.
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Base de datos creada con METADATOS listos para filtrar.")