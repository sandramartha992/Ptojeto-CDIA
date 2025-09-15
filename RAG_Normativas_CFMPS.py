import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# --- 1. CONFIGURAÇÕES ---
# O diretório do banco de dados deve ser o mesmo usado no script de atualização.
PERSIST_DIRECTORY = "./chroma_db_Normativas"

def main():
    """
    Função principal que carrega o RAG e inicia a interface de consulta interativa.
    """
    # Carrega as variáveis de ambiente (como a chave da API da OpenAI)
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("A chave da API da OpenAI não foi encontrada. Verifique seu arquivo .env")

    # --- 2. VERIFICAR E CARREGAR O BANCO DE DADOS VETORIAL ---
    if not os.path.exists(PERSIST_DIRECTORY):
        print(f"Erro: O diretório do banco de dados '{PERSIST_DIRECTORY}' não foi encontrado.")
        print("Por favor, execute o script 'update_database.py' primeiro para criar o banco de dados.")
        return

    print("Carregando banco de dados Chroma existente...")
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    print("Banco de dados carregado com sucesso.")

    # --- 3. CONFIGURAÇÃO DA CADEIA DE RECUPERAÇÃO E RESPOSTA (RAG) ---
    
    # O retriever é o componente que busca os chunks relevantes no banco de dados.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5}) # Aumentei para k=5 para mais contexto

    # O LLM que vai gerar as respostas com base nos chunks recuperados.
    llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0.1, model_name="gpt-3.5-turbo")

    # Monta a cadeia RAG. O tipo "refine" é bom para perguntas complexas.
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="refine",
        retriever=retriever,
        return_source_documents=True  # Queremos saber quais documentos foram usados
    )

    # --- 4. INTERFACE DE CONSULTA INTERATIVA ---
    print("\n✅ Sistema de Perguntas e Respostas RAG iniciado.")
    print("Digite sua pergunta ou 'sair' para encerrar.")
    
    while True:
        query = input("\nPergunta: ")
        if query.lower() in ["sair", "exit"]:
            print("Encerrando o sistema.")
            break
        if not query.strip():
            continue
        
        print("Buscando resposta...")
        # Invoca a cadeia RAG com a pergunta do usuário
        result = qa_chain.invoke({"query": query})
        
        print("\n--- Resposta Gerada ---")
        print(result['result'])
        
        print("\n--- Fontes Consultadas ---")
        # Coleta e exibe os nomes dos arquivos de origem, sem duplicatas
        sources = set(source.metadata['source'] for source in result['source_documents'])
        for source_file in sources:
            print(f"- {source_file}")
        print("-" * 26 + "\n" + "="*50)

if __name__ == "__main__":
    main()