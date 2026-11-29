# Fake-News-Detection

# Análise Comparativa de Arquiteturas Recorrentes (LSTM, GRU e BiLSTM com Atenção) na Detecção de Notícias Falsas

Projeto desenvolvido explorando redes neurais recorrentes para classificação multiclasse de níveis de veracidade em notícias a partir do conjunto de dados público **Fake News Content Detection** (Kaggle).

## Sobre o Projeto

A detecção automatizada de desinformação torna-se ainda mais desafiadora quando o objetivo vai além de classificar uma notícia apenas como verdadeira ou falsa, exigindo a distinção entre gradações sutis de veracidade. Neste trabalho, avaliamos e comparamos três arquiteturas de redes neurais sequenciais sob as mesmas condições experimentais:

* **LSTM (*Long Short-Term Memory*):** utiliza portas de esquecimento, entrada e saída para controlar o fluxo de memória em sequências.
* **GRU (*Gated Recurrent Unit*):** arquitetura recorrente mais enxuta, com portas de atualização e redefinição e menor quantidade de parâmetros.
* **BiLSTM + Mecanismo de Atenção:** processa a sequência nos dois sentidos (direto e reverso) e aplica pesos de atenção para destacar termos relevantes na frase.

---

## Conjunto de Dados e Preparação

Utilizamos o dataset público **`fake-news-content-detection`** (Kaggle), contendo **10.240 registros** após a limpeza, com as colunas `Labels`, `Text` e `Text_Tag`.

### Distribuição das Classes e Pesos no Treinamento

O problema é multiclasse com **6 níveis de veracidade**, com ponderação de classes aplicada durante o treino para lidar com o desbalanceamento (destaque para o peso dobrado na classe minoritária `Not-Known`):

| Código | Classe | Quantidade | Peso no Treino |
| :---: | :--- | :---: | :---: |
| `0` | Barely-True | 1.654 | 1,0317 |
| `1` | False | 1.995 | 0,8552 |
| `2` | Half-True | 2.114 | 0,8072 |
| `3` | Mostly-True | 1.962 | 0,8701 |
| `4` | Not-Known | 839 | 2,0352 |
| `5` | True | 1.676 | 1,0185 |
| **—** | **Total** | **10.240** | |

### Divisão e Vocabulário

* **Treinamento:** 7.168 amostras (70%)
* **Validação:** 1.536 amostras (15%)
* **Teste:** 1.536 amostras (15%)
* **Comprimento máximo de sequência:** 300 tokens
* **Vocabulário utilizado:** 10.573 palavras

---

## Resultados e Comparação

Avaliação realizada no conjunto de teste (**1.536 amostras**):

| Arquitetura | Acurácia (Teste) | Perda (Loss) | Precisão Macro | Recall Macro | F1-score Macro | F1-score Ponderado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM** | **21,16%** | **1,7486** | **0,2008** | 0,2193 | 0,1398 | 0,14 |
| **GRU** | 20,05% | 1,7691 | 0,1978 | 0,2032 | **0,1749** | **0,18** |
| **BiLSTM + Atenção** | 20,70% | 1,7646 | 0,1690 | **0,2197** | 0,1746 | 0,18 |

### Qual foi a melhor arquitetura?

A **GRU** apresentou o **melhor equilíbrio geral** entre as seis categorias (**F1-score Macro de 0,1749** e **F1-score ponderado de 0,18**), distribuindo melhor as predições entre as classes sem concentrar excessivamente em uma única categoria como ocorreu na LSTM (que teve 21,16% de acurácia global, mas forte viés em `Half-True` e baixo F1 Macro de 0,1398) e sem zerar a classe `True` como ocorreu no BiLSTM com atenção. Além disso, a GRU possui estrutura mais leve e rápida de treinar.

---

## Referências Bibliográficas

* CHOLLET, François. *Deep Learning with Python*. 2. ed. Manning Publications, 2021.
* GÉRON, Aurélien. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. 3. ed. O'Reilly Media, 2022.
* GOODFELLOW, Ian; BENGIO, Yoshua; COURVILLE, Aaron. *Deep Learning*. MIT Press, 2016.
* JURAFSKY, Daniel; MARTIN, James H. *Speech and Language Processing*. 3. ed. Prentice Hall / Pearson, 2023.
* RUSSELL, Stuart; NORVIG, Peter. *Artificial Intelligence: A Modern Approach*. 4. ed. Pearson, 2021.
