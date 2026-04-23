import nltk
import pandas as pd
import re
import unicodedata
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, KFold
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import stanza
import emoji


# stanza.download('pt')
# nltk.download('punkt_tab')

df = pd.read_excel(r'C:\Users\junio\OneDrive\TCC - DSA\teste.xlsx')

# Obter stopwords em português
# stop_words = set(stopwords.words('portuguese'))

stop_words = set(["que", "e", "o", "de", "por","uma", "um", "da", "do", "os", "as","dos","das","na","no","isso","voce",
                  "voces","a","o","ao",'em','me','foi','para','esta','eu','sua','seu','meu','essa','esse','esses','essas',
                  'tao', 'com'])



def remover_acentos(texto):
    return ''.join(
        c for c in unicodedata.normalize('NFKD', texto)
        if not unicodedata.combining(c)
    )

def preprocessar_texto(texto):
    # Remover acentuação
    texto = remover_acentos(texto)
    
    # Remover pontuação e números
    texto = re.sub(r'[^\w\s]', '', texto)
    texto = re.sub(r'\d+', '', texto)
    
    # Converter para minúsculas
    texto = texto.lower()
    
    # Tokenização
    tokens = word_tokenize(texto)
    
    # Remover stopwords
    tokens_filtrados = [palavra for palavra in tokens if palavra not in stop_words]
    
    return " ".join(tokens_filtrados)



# df['texto_limpo'] = df['comentario'].apply(remover_acentos)
# df['texto_limpo'] = df['texto_limpo'].str.lower()
# df['texto_limpo'] = df['texto_limpo'].apply(lambda x: re.sub(r'[^\w\s]', '', str(x)))
# df['texto_limpo'] = df['texto_limpo'].apply(lambda x: re.sub(r'\d+', '', str(x)))
# df['texto_limpo'] = df['texto_limpo'].apply(lambda x: word_tokenize(str(x)))


# df_emojis = pd.read_excel(r'C:\Users\Eley Junior\OneDrive\Documentos\USP - TCC\Tarifa 3 reais.xlsx')

emoji_traducao = {
    "smiling_face_with_heart-eyes": "feliz",
    'smiling_face_with_hearts':"feliz",
    'grinning_face_with_smiling_eyes':'sorriso',
    'flexed_biceps':'forca',
    'angry_face':'raiva',
    'sparkles': 'brilho',
    "face_with_tears_of_joy": "riso",
    "thumbs_up": "positivo",
    'thumbs_down': 'negativo',
    "crying_face": "triste",
    "red_heart": "amor",
    "fire": "fogo",
    "clapping_hands": "aplausos",
    "thinking_face": "pensativo",
    "face_with_rolling_eyes": "ironia",
    'relieved_face': 'alivio',
    'pink_heart': 'amor',
    'star-struck': 'brilho',
    'clapping_hands_medium_skin_tone': 'aplausos',
    'clapping_hands_medium-dark_skin_tone': 'aplausos',
    'clapping_hands_light_skin_tone': 'aplausos',
    'folded_hands_light_skin_tone': 'agradecimento',
    'crying_face': 'triste',
    'raising_hands': 'agradecimento',
    'blue_heart': 'amor'
 
}



def preprocessar_emoji(texto):
    texto = emoji.demojize(texto)  # converte emojis para texto
    texto = texto.replace(":", " ")  # remove os dois-pontos
    # continue com limpeza: lowercase, stopwords, etc.
    return texto



def traduzir_emojis_para_pt(texto):
    texto_emojis = emoji.demojize(texto)
    
    # Substituir os aliases por traduções
    for alias, traducao in emoji_traducao.items():
        texto_emojis = texto_emojis.replace(f":{alias}:", f" {traducao} ")

    # Remover outros emojis desconhecidos (deixa espaço no lugar)
    texto_emojis = re.sub(r':[^:\s]+:', ' ', texto_emojis)

    return texto_emojis.strip()

# df_emojis['texto_limpo'] = df_emojis['Comentarios'].apply(preprocessar_emoji)

df['texto_limpo'] = df['comentario'].apply(traduzir_emojis_para_pt)

df['texto_limpo'] = df['texto_limpo'].apply(preprocessar_texto)

df['texto_limpo'] = df['texto_limpo'].str.lower()
df['texto_limpo'] = df['texto_limpo'].apply(remover_acentos)
df['texto_limpo'] = df['texto_limpo'].apply(lambda x: re.sub(r'[^\w\s]', '', str(x)))
df['texto_limpo'] = df['texto_limpo'].apply(lambda x: re.sub(r'\d+', '', str(x)))
df['texto_limpo'] = df['texto_limpo'].apply(lambda x: word_tokenize(str(x)))



# texto_positivo = " ".join(df[df['sentimento'] == 'positivo']['texto_limpo'].astype(str))
# texto_negativo = " ".join(df[df['sentimento'] == 'negativo']['texto_limpo'].astype(str))


# wordcloud_pos = WordCloud(width=800, height=400, background_color='white').generate(texto_positivo)

# # Criar wordcloud negativa
# wordcloud_neg = WordCloud(width=800, height=400, background_color='white').generate(texto_negativo)

# # Plotar as duas lado a lado
# plt.figure(figsize=(16, 8))

# plt.subplot(1, 2, 1)
# plt.imshow(wordcloud_pos, interpolation='bilinear')
# plt.axis('off')
# plt.title("Palavras Positivas", fontsize=16)

# plt.subplot(1, 2, 2)
# plt.imshow(wordcloud_neg, interpolation='bilinear')
# plt.axis('off')
# plt.title("Palavras Negativas", fontsize=16)

# plt.tight_layout()
# plt.show()





# palavras = re.findall(r'\b\w+\b', texto_positivo.lower())  # tudo em minúsculo

# # 3. Contar frequência das palavras
# contagem = Counter(palavras)

# # 4. Selecionar as N palavras mais comuns (exemplo: top 20)
# mais_comuns = contagem.most_common(20)

# # 5. Separar palavras e contagens para o gráfico
# palavras, frequencias = zip(*mais_comuns)

# # 6. Plotar gráfico de barras
# plt.figure(figsize=(12,6))
# plt.bar(palavras, frequencias, color='skyblue')
# plt.xticks(rotation=45)
# plt.title('Frequência das 20 palavras mais comuns')
# plt.xlabel('Palavras')
# plt.ylabel('Frequência')
# plt.show()






X = df['texto_limpo']
# X = df['comentario']
y = df['sentimento']



# Dividir os dados em treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = X_train.astype(str)
X_test = X_test.astype(str)

#Vetorização BOW
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train) 
X_test_vec = vectorizer.transform(X_test)


#vetorização TD
# vectorizer = TfidfVectorizer(max_features=5000)
# X_train_vec = vectorizer.fit_transform(X_train)
# X_test_vec = vectorizer.transform(X_test)

#Criação modelo
modelo_svm = SVC(kernel='linear')  # kernel='linear' funciona bem para texto
modelo_svm.fit(X_train_vec, y_train)


y_pred = modelo_svm.predict(X_test_vec)


#validação cruzada
# kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# # Validação cruzada
# scores = cross_val_score(modelo_svm, vectorizer.fit_transform(X) , y, cv=kfold, scoring='accuracy')

# # Resultados
# print("Scores em cada fold:", scores)
# print("Acurácia média:", np.mean(scores))


#matriz confusão
cm = confusion_matrix(y_test, y_pred, labels=["Negativa", "Neutra", "Positiva"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negativa", "Neutra", "Positiva"])
disp.plot(cmap="Blues", values_format='d')
plt.title("Matriz de Confusão")
plt.show()

#Metricas do modelo
acuracia = accuracy_score(y_test, y_pred)
print(f"Acurácia do modelo: {acuracia:.2f}\n")

# Exibir o relatório de classificação
print("Relatório de Classificação:")
print(classification_report(y_test, y_pred))



#Classificador

def classificar_sentimento(texto):
    # Pré-processar o texto de entrada
    # texto_limpo = preprocessar_texto(texto)
    
    texto_limpo = traduzir_emojis_para_pt(texto)
    
    texto_limpo = re.sub(r'[^\w\s]', '', texto_limpo)
    texto_limpo = re.sub(r'\d+', '', texto_limpo)
    
    # Converter para minúsculas
    texto_limpo = texto_limpo.lower()
    
    
    
    # Vetorizar o texto
    texto_vec = vectorizer.transform([texto_limpo])
    
    # Fazer a previsão
    previsao = modelo_svm.predict(texto_vec)
    
    return previsao[0]


# print(classificar_sentimento('Poderia ter sido melhor'))


df_classificado = pd.read_excel(r'C:\Users\junio\OneDrive\TCC - DSA\rotulado manual\TarifaZero.xlsx')
df_gabarito = pd.read_excel(r'C:\Users\junio\OneDrive\TCC - DSA\rotulado manual\TarifaZero.xlsx')
# df_classificado.head

df_classificado['Classificacao'] = df_classificado['comentario'].apply(classificar_sentimento)


# # Contar as classificações
# contagem = df_classificado['Classificacao'].value_counts()
# porcentagem = contagem / contagem.sum() * 100

# cores_padrao = plt.get_cmap('tab10')

# # Mapeamento fixo: positivo = azul, negativo = laranja, neutro = verde
# cores_map = {
#     'positivo': cores_padrao(0),  # azul
#     'negativo': cores_padrao(1),  # laranja
#     'neutro': cores_padrao(2)     # verde
# }

# # Obter as cores na mesma ordem dos labels
# cores = [cores_map[label] for label in contagem.index]

# # Criar gráfico de pizza
# plt.figure(figsize=(6,6))
# plt.pie(porcentagem, labels=contagem.index, colors=cores, autopct='%1.1f%%', startangle=90)
# plt.title('Distribuição de Classificações')
# plt.axis('equal')
# plt.show()


y_verdadeiro = df_gabarito['Classificacao']
y_previsto = df_classificado['Classificacao']

# 4. Calcular Métricas
acuracia = accuracy_score(y_verdadeiro, y_previsto)
print(f"Acurácia Geral: {acuracia * 100:.2f}%\n")

print("--- Relatório Detalhado por Classe ---")
# O classification_report mostra Precisão, Recall e F1-Score para cada categoria
print(classification_report(y_verdadeiro, y_previsto))

print("--- Matriz de Confusão ---")
# Mostra os acertos e os erros (falsos positivos/negativos) cruzados
matriz = confusion_matrix(y_verdadeiro, y_previsto)
labels = sorted(y_verdadeiro.unique())
df_matriz = pd.DataFrame(matriz, index=[f"Real: {l}" for l in labels], columns=[f"Previsto: {l}" for l in labels])
print(df_matriz)



# 3. Configurar e Plotar o Gráfico
plt.figure(figsize=(8, 6)) # Define o tamanho da janela (largura, altura)

# Criar o mapa de calor com o Seaborn
# annot=True (mostra os números dentro dos quadrados)
# fmt='d' (formata como número inteiro)
# cmap='Blues' (escolhe a paleta de cores azul)
sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels)

# Textos e Títulos
plt.title('Matriz de Confusão Classificação SVM', fontsize=14, pad=15)
plt.xlabel('Previsão', fontsize=12)
plt.ylabel('Verdadeiro', fontsize=12)

# Ajustar o layout e mostrar a imagem
plt.tight_layout()
plt.show()
