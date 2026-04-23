import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Carregar os datasets (substitua pelos nomes dos seus arquivos CSV/Excel)
df_gabarito = pd.read_excel(r'C:\Users\junio\OneDrive\TCC - DSA\rotulado manual\TarifaZero.xlsx')
df_ferramenta = pd.read_excel(r'C:\Users\junio\OneDrive\TCC - DSA\rotulado gemini\TarifaZero.xlsx')


# ------------------------------------

# 2. Unir os datasets usando a coluna 'dados' como referência
# df_final = pd.merge(df_gabarito, df_ferramenta, on='dados')

# 3. Separar o gabarito e as previsões
y_verdadeiro = df_gabarito['Classificacao']
y_previsto = df_ferramenta['Classificacao']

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
plt.title('Matriz de Confusão Classificação Gemini', fontsize=14, pad=15)
plt.xlabel('Previsão', fontsize=12)
plt.ylabel('Verdadeiro', fontsize=12)

# Ajustar o layout e mostrar a imagem
plt.tight_layout()
plt.show()