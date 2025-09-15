import os
import PyPDF2

# Caminho da pasta com os arquivos PDF
pasta_pdf = r"C:\Users\Sandra Martha\Desktop\ESPECIALIZAÇÃO CD-IA\VS Code Projeto\Ptojeto CDIA\Leis para atualizar"

# Caminho da pasta onde os arquivos .txt serão salvos
pasta_txt = r"C:\Users\Sandra Martha\Desktop\ESPECIALIZAÇÃO CD-IA\VS Code Projeto\Ptojeto CDIA\Leis para atualizar\TEXTOS EXTRAÍDOS-2"

# Certifique-se de que a pasta de destino existe
if not os.path.exists(pasta_txt):
    os.makedirs(pasta_txt)

# Percorrer todos os arquivos na pasta de PDF
for nome_arquivo in os.listdir(pasta_pdf):
    if nome_arquivo.endswith(".pdf"):  # Filtra apenas arquivos PDF
        caminho_pdf = os.path.join(pasta_pdf, nome_arquivo)
        caminho_txt = os.path.join(pasta_txt, nome_arquivo.replace(".pdf", ".txt"))

# Para verificar se há algum arquivo corrrompindo de pular este aruquivo
        try:
            # Abrir o arquivo PDF
            with open(caminho_pdf, "rb") as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text()

            # Salvar o texto extraído no arquivo .txt
            with open(caminho_txt, "w", encoding="utf-8") as txt_file:
                txt_file.write(text)

            print(f"Texto extraído e salvo em: {caminho_txt}")

# Caso não tenha dado certo o try o except será para casos de arquivos corrompidos
        except PyPDF2.errors.PdfReadError as e:
            print(f"Erro ao ler o arquivo {nome_arquivo}: {e}")
        except Exception as e:
            print(f"Erro inesperado ao processar {nome_arquivo}: {e}")

print("Processamento concluído.")
