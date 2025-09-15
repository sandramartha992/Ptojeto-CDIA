
import os
import glob
import hashlib
import re
from dotenv import load_dotenv
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# --- 1. CONFIGURAÇÕES GERAIS ---
# Modifique estes valores de acordo com seu projeto.

# Lista de diretórios onde seus arquivos de texto estão localizados.
DOCS_PATHS = [
    r"C:/Users/Sandra Martha/Desktop/ESPECIALIZAÇÃO CD-IA/VS Code Projeto/Ptojeto CDIA/POPs CFMPS E GVS/TEXTOS EXTRAÍDOS",
    r"C:/Users/Sandra Martha/Desktop/ESPECIALIZAÇÃO CD-IA/VS Code Projeto/Ptojeto CDIA/Normativas CFMPS/TEXTOS EXTRAÍDOS",
    r"C:\Users\Sandra Martha\Desktop\ESPECIALIZAÇÃO CD-IA\VS Code Projeto\Ptojeto CDIA\POPs para atualizar\TEXTOS EXTRAÍDOS",
    r"C:\Users\Sandra Martha\Desktop\ESPECIALIZAÇÃO CD-IA\VS Code Projeto\Ptojeto CDIA\Leis para atualizar\TEXTOS EXTRAÍDOS"
]
# Diretório onde o banco de dados vetorial será salvo.
PERSIST_DIRECTORY = "./chroma_db_final"

# Parâmetros para a divisão do texto.
TEXT_SPLITTER_CHUNK_SIZE = 1500
TEXT_SPLITTER_CHUNK_OVERLAP = 300


# --- 2. FUNÇÕES DE APOIO (HELPERS) ---

def calculate_file_hash(filepath):
    """Calcula o hash MD5 do conteúdo de um arquivo para detectar modificações."""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read()
        hasher.update(buf)
    return hasher.hexdigest()

def pre_process_text(text: str) -> str:
    """
    Limpa e otimiza o texto de um documento para o RAG.
    Remove boilerplate, artefatos de extração e espaços desnecessários.
    """
    text = text.strip()
    text = re.sub(r'P[áa]gina\(?s?\)?\s+\d+\s*d?e?\s*\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'USO INTERNO E CONFIDENCIAL', '', text, flags=re.IGNORECASE)
    text = re.sub(r'DOCUMENTO CONTROLADO', '', text, flags=re.IGNORECASE)
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


# --- 3. FUNÇÃO PRINCIPAL DE SINCRONIZAÇÃO ---

def synchronize_database():
    """
    Função principal que escaneia os arquivos, compara com o estado do banco de dados
    e executa as operações de adição e exclusão necessárias.
    """
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("A chave da API da OpenAI não foi encontrada no arquivo .env")

    print("Iniciando a sincronização do banco de dados vetorial...")

    # =======================================================================================
    # <<< CORREÇÃO APLICADA AQUI >>>
    # Criamos o cliente de embeddings especificando um tamanho de lote (chunk_size)
    # para evitar o erro de limite de tokens da API da OpenAI.
    # O valor 200 é um número seguro para lotes de documentos.
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key, chunk_size=200)
    # =======================================================================================
    
    # Carregar ou inicializar o banco de dados Chroma
    if os.path.exists(PERSIST_DIRECTORY):
        print(f"Carregando banco de dados existente de '{PERSIST_DIRECTORY}'...")
        vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    else:
        print(f"Diretório '{PERSIST_DIRECTORY}' não encontrado. Criando um novo banco de dados.")
        vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
        vectorstore.persist()

    # Obter o estado atual do banco de dados
    db_files = {}
    existing_docs = vectorstore.get(include=["metadatas"])
    for i, metadata in enumerate(existing_docs['metadatas']):
        source = metadata.get('source')
        file_hash = metadata.get('file_hash')
        if source and file_hash:
            if source not in db_files:
                db_files[source] = {'hash': file_hash, 'ids': []}
            db_files[source]['ids'].append(existing_docs['ids'][i])

    # Obter o estado atual dos arquivos no disco
    disk_files = {}
    for path in DOCS_PATHS:
        print(f"Escaneando diretório: {path}")
        for filepath in glob.glob(os.path.join(path, "**", "*.txt"), recursive=True):
            source_name = os.path.basename(filepath)
            disk_files[source_name] = {'path': filepath, 'hash': calculate_file_hash(filepath)}
    
    print(f"Encontrados {len(disk_files)} arquivos nos diretórios de origem.")

    # Comparar os dois estados para identificar mudanças
    db_sources = set(db_files.keys())
    disk_sources = set(disk_files.keys())

    files_to_delete = db_sources - disk_sources
    files_to_add_or_update = {s for s in disk_sources if s not in db_sources or db_files[s]['hash'] != disk_files[s]['hash']}
    
    modified_files_to_delete = {s for s in (db_sources & disk_sources) if db_files[s]['hash'] != disk_files[s]['hash']}
    files_to_delete.update(modified_files_to_delete)

    # Executar operações de exclusão
    if files_to_delete:
        print(f"\nDeletando {len(files_to_delete)} arquivos obsoletos/modificados do banco...")
        ids_to_delete = []
        for source in files_to_delete:
            ids_to_delete.extend(db_files[source]['ids'])
            print(f" - Marcado para deleção: {source}")
        
        if ids_to_delete:
            vectorstore.delete(ids=ids_to_delete)
            print("Deleção concluída.")

    # Executar operações de adição/atualização
    if files_to_add_or_update:
        print(f"\nAdicionando/Atualizando {len(files_to_add_or_update)} arquivos no banco...")
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=TEXT_SPLITTER_CHUNK_SIZE,
            chunk_overlap=TEXT_SPLITTER_CHUNK_OVERLAP
        )
        
        docs_to_add = []
        for source in files_to_add_or_update:
            filepath = disk_files[source]['path']
            filehash = disk_files[source]['hash']
            print(f" - Processando: {source}")

            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()
                
                clean_text = pre_process_text(text)
                
                if clean_text:
                    doc = Document(page_content=clean_text, metadata={"source": source, "file_hash": filehash})
                    docs_to_add.extend(splitter.split_documents([doc]))
                else:
                    print(f"   - Aviso: O arquivo {source} ficou vazio após a limpeza e será ignorado.")

            except Exception as e:
                print(f"   - Erro ao processar o arquivo {source}: {e}")

        if docs_to_add:
            print(f"\nGerando embeddings e adicionando {len(docs_to_add)} novos chunks ao ChromaDB (isso pode levar um tempo)...")
            vectorstore.add_documents(documents=docs_to_add)
            print("Adição concluída.")

    # Salvar as alterações e finalizar
    if not files_to_add_or_update and not files_to_delete:
        print("\nNenhuma alteração detectada. O banco de dados já está sincronizado.")
    else:
        vectorstore.persist()
        print("\nSincronização concluída! O banco de dados foi salvo no disco.")


# --- 4. PONTO DE ENTRADA DO SCRIPT ---

if __name__ == "__main__":
    synchronize_database()