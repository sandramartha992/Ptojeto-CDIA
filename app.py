import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# --- 1. CONFIGURAÇÕES INICIAIS ---
# O diretório do banco de dados deve ser o mesmo usado no script de atualização.
PERSIST_DIRECTORY = "./chroma_db_final"

# Função para carregar a cadeia RAG. O decorator @st.cache_resource garante 
# que esta função pesada (carregar modelo, banco de dados, etc.) só seja 
# executada uma vez, tornando a aplicação muito mais rápida.
@st.cache_resource
def load_rag_chain():
    """
    Carrega e configura a cadeia de Recuperação e Resposta (RAG).
    Retorna a cadeia pronta para ser usada.
    """
    # Carrega as variáveis de ambiente (como a chave da API da OpenAI)
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        # st.error é a forma do Streamlit de mostrar uma caixa de erro
        st.error("A chave da API da OpenAI não foi encontrada. Verifique seu arquivo .env")
        st.stop() # Interrompe a execução se a chave não for encontrada

    # --- VERIFICAR E CARREGAR O BANCO DE DADOS VETORIAL ---
    if not os.path.exists(PERSIST_DIRECTORY):
        st.error(f"Erro: O diretório do banco de dados '{PERSIST_DIRECTORY}' não foi encontrado.")
        st.warning("Por favor, execute o script de atualização para criar o banco de dados primeiro.")
        st.stop()

    # Inicializa os componentes da LangChain
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    
    # O retriever é o componente que busca os chunks relevantes no banco de dados.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # O LLM que vai gerar as respostas com base nos chunks recuperados.
    llm = ChatOpenAI(openai_api_key=openai_api_key, temperature=0.1, model_name="gpt-3.5-turbo")

    # Monta a cadeia RAG. O tipo "refine" é bom para perguntas complexas.
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="refine",
        retriever=retriever,
        return_source_documents=True  # Queremos saber quais documentos foram usados
    )
    return qa_chain

def main():
    """
    Função principal que renderiza a interface do Streamlit.
    """
    # --- CONFIGURAÇÃO DA PÁGINA ---
    st.set_page_config(page_title="Sistema Inteligente de Apoio à Fiscalização Sanitária - Suvisast - GO 💬", page_icon="📄")
    st.title("Sistema Inteligente de Apoio à Fiscalização Sanitária - Suvisast - GO💬")
    st.markdown("Faça uma pergunta sobre as normativas e a inteligência artificial buscará a resposta nos documentos.")

    # Carrega a cadeia RAG usando a função cacheada
    try:
        qa_chain = load_rag_chain()
    except Exception as e:
        # Se load_rag_chain chamar st.stop(), a execução para aqui.
        # Este 'except' é para outros erros inesperados.
        st.error(f"Ocorreu um erro ao carregar o modelo: {e}")
        return

    # --- GERENCIAMENTO DO HISTÓRICO DA CONVERSA ---
    # O st.session_state funciona como uma memória para a aplicação entre as interações do usuário.
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Exibe as mensagens do histórico na tela
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # --- CAMPO DE INPUT DO USUÁRIO ---
    # st.chat_input cria um campo de texto fixo na parte inferior da tela.
    if prompt := st.chat_input("Qual é a sua pergunta?"):
        # Adiciona a pergunta do usuário ao histórico e exibe na tela
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Exibe a resposta do assistente (LLM)
        with st.chat_message("assistant"):
            # Adiciona um "spinner" de carregamento enquanto a resposta é gerada
            with st.spinner("Analisando documentos e gerando a resposta..."):
                # Invoca a cadeia RAG com a pergunta do usuário
                result = qa_chain.invoke({"query": prompt})
                
                # Extrai a resposta e as fontes
                answer = result['result']
                sources = set(source.metadata['source'] for source in result['source_documents'])
                
                # Formata a resposta final com as fontes
                response_with_sources = f"{answer}\n\n---\n**Fontes Consultadas:**\n"
                for source_file in sources:
                    # Apenas o nome do arquivo, sem o caminho completo
                    response_with_sources += f"- `{os.path.basename(source_file)}`\n" 
                
                st.markdown(response_with_sources)

        # Adiciona a resposta completa (com fontes) ao histórico
        st.session_state.messages.append({"role": "assistant", "content": response_with_sources})

if __name__ == "__main__":
    main()