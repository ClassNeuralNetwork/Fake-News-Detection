# Detecção de Notícias Falsas com Redes Neurais Recorrentes (LSTM, GRU e BiLSTM)

Este projeto compara três arquiteturas de aprendizado profundo (**LSTM**, **GRU** e **BiLSTM**) para classificar declarações políticas em **seis níveis de veracidade**, utilizando apenas o conteúdo textual e suas tags temáticas.

O objetivo deste documento é explicar de forma clara, passo a passo, como os dados foram preparados, como os modelos foram construídos e o que os resultados revelaram.

---

## 1. Visão Geral do Problema e do Dataset

Os experimentos utilizam o conjunto de dados público **Fake News Content Detection** (disponível no Kaggle), que reúne declarações verificadas por checadores de fatos.

- **Total de registros utilizados:** `10.240` declarações (após remover linhas sem texto ou sem rótulo).
- **Colunas originais usadas:**
  - `Text`: o texto da declaração analisada.
  - `Text_Tag`: palavras-chave sobre o assunto (ex.: `economy,jobs`, `health-care`, `foreign-policy`).
  - `Labels`: o grau de veracidade atribuído à declaração.

### As 6 Categorias de Veracidade e Balanceamento
Este dataset divide as declarações em 6 níveis intermediários. Como algumas categorias aparecem muito mais do que outras (por exemplo, *Sem comprovação* tem menos da metade dos exemplos de *Meio verdadeira*), o código aplica **pesos automáticos (`class_weight="balanced"`)** durante o treino para que o modelo não ignore as classes menores:

| Índice | Categoria Original | Tradução | Quantidade Total | Peso no Treino |
| :---: | :--- | :--- | :---: | :---: |
| `0` | **Barely-True** | Quase falsa | 1.654 | `1.03` |
| `1` | **False** | Falsa | 1.995 | `0.86` |
| `2` | **Half-True** | Meio verdadeira | 2.114 | `0.81` |
| `3` | **Mostly-True** | Quase verdadeira | 1.962 | `0.87` |
| `4` | **Not-Known** | Sem comprovação | 839 | `2.04` |
| `5` | **True** | Verdadeira | 1.676 | `1.02` |

---

## 2. Preparação dos Dados (Divisão e Tokenização)

Para avaliar os modelos os `10.240` registros foram divididos mantendo a mesma proporção das 6 classes em cada parte (`stratify=y`, com semente fixa `random_state=42`):

- **Treinamento (70% — `7.168` amostras):** Usado para o modelo aprender os padrões.
- **Validação (15% — `1.536` amostras):** Usado durante o treino para monitorar se o modelo está realmente aprendendo ou apenas decorando.
- **Teste (15% — `1.536` amostras):** Usado apenas no final para medir o desempenho real em textos inéditos.

### Transformando palavras em números (Tokenização)
Redes neurais não leem palavras diretamente, apenas números. O pré-processamento seguiu três regras:
1. **Dicionário de palavras (`Tokenizer`):** Ajustado **apenas nos dados de treino** (para evitar vazamento de informação) com limite máximo de `30.000` palavras. Na prática, o vocabulário efetivo formado foi de **`10.573` palavras**.
2. **Tamanho fixo (`MAX_COMPRIMENTO = 300`):** Todas as frases foram padronizadas para ter exatamente **300 posições (tokens)**. Frases menores receberam zeros no final (`padding="post"`), e frases maiores foram cortadas após a 300ª palavra (`truncating="post"`).
3. **Máscara de zeros (`mask_zero=True`):** Instrui a rede neural a ignorar os zeros adicionados ao final das frases curtas, focando apenas nas palavras reais.

---

## 3. Como os Modelos Foram Construídos

Todos os três modelos seguem o mesmo fluxo em etapas, mudando apenas o tipo de célula recorrente no meio da rede:

```text
[Texto em 300 números]
        │
        ▼
[Camada Embedding (128 dimensões)]  ──► Transforma cada palavra em um vetor de características
        │
        ▼
[1ª Camada Recorrente (64 unidades)] ──► Lê a frase passo a passo mantendo toda a sequência
        │
        ▼
[Dropout (30%)]                     ──► Desliga conexões aleatoriamente para evitar "decoreba"
        │
        ▼
[2ª Camada Recorrente (32 unidades)] ──► Resume a sequência em um único vetor final
        │
        ▼
[Dropout (30%)]                     ──► Nova camada de regularização
        │
        ▼
[Camada Densa (64 neurônios, ReLU)] ──► Combina os padrões extraídos
        │
        ▼
[Dropout (20%)]                     ──► Regularização final antes da decisão
        │
        ▼
[Camada de Saída (6 classes, Softmax)] ──► Calcula a probabilidade de cada uma das 6 categorias
```

### Por que essa estrutura foi escolhida?
- **Estrutura em funil (`64` → `32` unidades):** A primeira camada recorrente tem mais capacidade para capturar relações entre palavras ao longo dos 300 tokens (`return_sequences=True`), enquanto a segunda comprime essa leitura em um resumo mais compacto da frase inteira.
- **Camadas de `Dropout` (`0.3`, `0.3` e `0.2`):** Funcionam como um "freio" para o *overfitting*.
- **Diferença entre as três arquiteturas testadas:**
  - **LSTM (Long Short-Term Memory):** Lê o texto da esquerda para a direita usando 3 "portas" internas (esquecimento, entrada e saída) para controlar o que lembrar ou descartar.
  - **GRU (Gated Recurrent Unit):** Versão mais enxuta e rápida da LSTM, com apenas 2 portas internas (atualização e redefinição), exigindo menos cálculos.
  - **BiLSTM (Bidirectional LSTM):** Lê o texto **nos dois sentidos ao mesmo tempo** (do início para o fim e do fim para o início), dobrando o tamanho dos vetores internos para captar contexto antes e depois de cada palavra.

### Comparação Técnica das Arquiteturas

| Camada / Característica | LSTM | GRU | BiLSTM |
| :--- | :---: | :---: | :---: |
| **Embedding (`10.573 × 128`)** | 1.353.344 params | 1.353.344 params | 1.353.344 params |
| **1ª Camada Recorrente** | `LSTM(64)` (49.408) | `GRU(64)` (37.248) | `BiLSTM(64)` (98.816) |
| **2ª Camada Recorrente** | `LSTM(32)` (12.416) | `GRU(32)` (9.408) | `BiLSTM(32)` (41.216) |
| **Camadas Densas (`64` + `6`)** | 2.502 params | 2.502 params | 4.550 params |
| **Total de Parâmetros** | **1.417.670** (5,41 MB) | **1.402.502** (5,35 MB) | **1.497.926** (5,71 MB) |
| **Tempo de Treinamento** | 25,40 s | 25,40 s | 53,01 s |

---

## 4. Hiperparâmetros e Regras de Treinamento

Os três modelos foram treinados sob exatamente as mesmas condições (TensorFlow `2.21.0`):

- **Otimizador:** `Adam` com taxa de aprendizado (`learning_rate`) de `0.001`.
- **Função de perda (`loss`):** `sparse_categorical_crossentropy`, ideal quando as 6 classes são representadas por números inteiros (`0` a `5`).
- **Tamanho do lote (`batch_size`):** `64` exemplos por atualização de pesos.
- **Limite de épocas (`epochs`):** Até `15` épocas, controlado por **parada antecipada (`EarlyStopping`)**.
- **Parada Antecipada (`EarlyStopping`):** Monitora a perda na validação (`monitor="val_loss"`). Se o modelo passar `4` épocas seguidas sem melhorar (`patience=4`), o treino é interrompido e os pesos da melhor época são restaurados automaticamente (`restore_best_weights=True`).

---

## 5. Resultados Obtidos no Conjunto de Teste

Avaliação realizada nas `1.536` amostras separadas para teste:

| Modelo | Acurácia | Perda (*Loss*) | Precisão Macro | Recall Macro | F1-score Macro |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LSTM** | **21,16%** | **1.7486** | 0,2008 | 0,2193 | 0,1398 |
| **GRU** | 20,05% | 1.7691 | 0,1978 | 0,2032 | **0,1749** |
| **BiLSTM** | 20,70% | 1.7646 | 0,1690 | 0,2197 | 0,1746 |

---

## 6. Explicabilidade (Importância Aproximada das Palavras)

Além das métricas tradicionais, o código inclui uma análise de **oclusão (ablação de palavras)** na função `importancia_palavras`:

1. O modelo faz a previsão para uma frase completa e registra a probabilidade da classe escolhida.
2. Em seguida, o código **remove uma palavra por vez** e recalcula a previsão.
3. Se retirar uma palavra faz a probabilidade da classe cair, aquela palavra ajudou a sustentar a decisão; se faz subir, ela puxava a previsão para outra categoria.

---
