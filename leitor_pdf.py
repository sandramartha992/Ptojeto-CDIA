# Definir o caminho do arquivo texto
caminho_txt = r'C:\\Users\Sandra Martha\Desktop\\ESPECIALIZAÇÃO CD-IA\\VS Code Projeto\\Ptojeto CDIA\\POPs CFMPS E GVS'

# Abrir arquivo texto
with open(caminho_txt, "r", encoding= "UTF-8") as arquivo:
    linhas = arquivo.readlines()
    for linha in linhas:
        #para tirar os espaços entre as linhas
        linha = linha.strip()
        print (linha)

        
