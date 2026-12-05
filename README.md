# Classificação de SMS: detecção de mensagens spam

Projeto aplicado desenvolvido para a disciplina de Inteligência Artificial. O objetivo é comparar diferentes abordagens de aprendizado de máquina para identificar mensagens SMS como legítimas (`ham`) ou indesejadas (`spam`).

## 1. Base de dados

Foi utilizada a **SMS Spam Collection**, disponibilizada pelo UCI Machine Learning Repository. A coleção original contém 5.574 mensagens SMS rotuladas, divididas entre mensagens legítimas e spam.

- Página oficial: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- DOI: https://doi.org/10.24432/C5CC84
- Licença: CC BY 4.0.
- O programa realiza o download automático da base na primeira execução.

Após o carregamento, foram removidas as mensagens duplicadas. Ao final da limpeza, a base utilizada nos experimentos ficou com **5.160 mensagens**, distribuídas da seguinte forma:

- Mensagens legítimas (`ham`): 4.518.
- Mensagens de spam (`spam`): 642.

**Limitação importante:** todas as mensagens da base estão em inglês. Portanto, os resultados obtidos não devem ser interpretados como uma validação do desempenho do sistema para mensagens em português.

**Referência da base:**

Almeida, T.; Hidalgo, J. SMS Spam Collection [Dataset]. UCI Machine Learning Repository, 2011. https://doi.org/10.24432/C5CC84.

## 2. Abordagens comparadas

Foram implementadas e comparadas três abordagens:

1. **Linha de base (classe majoritária):** utiliza `DummyClassifier(strategy="most_frequent")`, classificando todas as mensagens de acordo com a classe mais frequente no conjunto de treinamento.
2. **Naive Bayes:** utiliza `MultinomialNB`, algoritmo adequado para tarefas de classificação de textos.
3. **Árvore de Decisão:** utiliza `DecisionTreeClassifier`, com profundidade limitada e pesos balanceados para as classes.

Antes da classificação, os textos são transformados em representações numéricas utilizando a técnica **TF-IDF**, com unigramas e bigramas.

A vetorização é realizada dentro dos pipelines de cada modelo, garantindo que o vocabulário seja ajustado somente com os dados de treinamento, evitando o vazamento de informações do conjunto de teste.

## 3. Tecnologias utilizadas

- Python.
- Pandas.
- Scikit-learn.
- Matplotlib.
- NumPy.

As dependências necessárias para executar o projeto estão listadas no arquivo `requirements.txt`.

## 4. Como executar o projeto

**Requisitos:**
- Python 3.10 ou superior.
- Conexão com a internet na primeira execução, para baixar a base de dados.

### Windows (PowerShell)

Primeiro, abra o terminal na pasta principal do projeto.

Crie o ambiente virtual:

```powershell
py -m venv .venv
```

Ative o ambiente virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Caso o PowerShell bloqueie a ativação, execute:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Depois, tente ativar novamente:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instale as dependências:

```powershell
python -m pip install -r requirements.txt
```

Execute o treinamento e a avaliação dos modelos:

```powershell
python -m src.train
```

Na primeira execução, o programa fará o download da SMS Spam Collection e salvará a base na pasta `data/`.

Caso o comando `py` não seja reconhecido pelo Windows, utilize `python` para criar o ambiente virtual, desde que o Python esteja disponível no PATH. Se necessário, utilize o caminho completo do executável do Python instalado.

### Utilizando uma base já baixada

Caso a base de dados já esteja disponível localmente, é possível indicar seu caminho:

```powershell
python -m src.train --data data/SMSSpamCollection
```

### Testando uma mensagem individual

O projeto também possui um classificador demonstrativo que permite ao usuário digitar uma mensagem e verificar sua classificação utilizando o modelo Naive Bayes.

Execute:

```powershell
python -m src.predict
```

O programa solicitará uma mensagem e apresentará o resultado como `SPAM` ou `LEGÍTIMA`, além de exibir a probabilidade estimada pelo modelo para a classificação escolhida.

## 5. Protocolo experimental

Os experimentos foram realizados seguindo o mesmo protocolo para os três modelos:

- Divisão dos dados em 80% para treinamento e 20% para teste.
- Separação estratificada, preservando a proporção das classes.
- Semente aleatória (`random_state`): 42.
- Utilização da mesma divisão para todas as abordagens.
- Remoção de mensagens duplicadas antes da divisão dos dados.
- Ajuste dos modelos somente com os dados de treinamento.
- Avaliação final utilizando o conjunto de teste.

Foram utilizadas as seguintes métricas:

- **Acurácia:** percentual total de classificações corretas.
- **Precisão (spam):** proporção das mensagens classificadas como spam que realmente eram spam.
- **Recall (spam):** proporção das mensagens de spam que foram identificadas corretamente.
- **F1-score (spam):** medida que combina precisão e recall.

A utilização de diferentes métricas é importante porque a base apresenta uma distribuição desigual entre mensagens legítimas e spam.

Um modelo que classifica todas as mensagens como legítimas pode apresentar uma acurácia aparentemente elevada, mas não consegue identificar nenhuma mensagem indesejada. Por esse motivo, a precisão, o recall e o F1-score também são considerados na comparação.

## 6. Resultados e arquivos gerados

Após executar o treinamento, o programa gera automaticamente os arquivos de resultados e visualizações.

Na pasta `results/`:

- `metricas.csv`: tabela com a comparação das métricas dos três modelos.
- `relatorios_classificacao.json`: relatórios detalhados de classificação.

Na pasta `figures/`:

- `comparacao_metricas.png`: gráfico comparativo do desempenho dos modelos.
- `matriz_linha_de_base_classe_majoritária.png`: matriz de confusão da linha de base.
- `matriz_naive_bayes.png`: matriz de confusão do Naive Bayes.
- `matriz_árvore_de_decisao.png`: matriz de confusão da Árvore de Decisão.

Os valores apresentados no artigo e na apresentação devem corresponder aos resultados efetivamente obtidos durante a execução do experimento. Não devem ser utilizados valores estimados ou inventados.

## 7. Estrutura do projeto

```text
projeto_spam_ia/
│
├── data/
│   ├── LEIA-ME.txt
│   └── SMSSpamCollection
│
├── figures/
│   ├── comparacao_metricas.png
│   ├── matriz_linha_de_base_classe_majoritária.png
│   ├── matriz_naive_bayes.png
│   └── matriz_árvore_de_decisao.png
│
├── results/
│   ├── metricas.csv
│   └── relatorios_classificacao.json
│
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

**Descrição dos principais arquivos:**

- `train.py`: realiza o carregamento, a preparação dos dados, o treinamento dos modelos, a avaliação e a geração dos resultados.
- `predict.py`: permite testar mensagens individualmente utilizando o modelo Naive Bayes.
- `requirements.txt`: contém as dependências necessárias para executar o projeto.
- `README.md`: apresenta as informações e instruções de utilização do projeto.

## 8. Limitações e cuidados

Apesar dos resultados obtidos, existem algumas limitações que precisam ser consideradas:

- A base contém mensagens em inglês e pode não representar adequadamente o comportamento de mensagens de spam atuais ou do contexto brasileiro.
- A remoção de duplicatas altera a quantidade de mensagens disponíveis para os experimentos.
- A distribuição desigual entre mensagens legítimas e spam pode influenciar as métricas de avaliação.
- Falsos positivos podem fazer com que mensagens legítimas sejam classificadas como spam.
- Falsos negativos permitem que mensagens indesejadas passem pelo filtro.
- O modelo foi desenvolvido para fins acadêmicos e não deve ser utilizado como sistema de segurança sem validações adicionais.

O projeto não utiliza dados pessoais coletados pelos integrantes do grupo.

## 9. Declaração de uso de inteligência artificial

Ferramentas de inteligência artificial podem ter sido utilizadas como apoio durante o desenvolvimento, incluindo auxílio na compreensão de conceitos, organização, revisão e depuração do código.

Os integrantes do grupo são responsáveis por revisar, compreender e validar o código, os experimentos e os resultados apresentados, seguindo as orientações do professor.

## 10. Referência

Almeida, T.; Hidalgo, J. SMS Spam Collection [Dataset]. UCI Machine Learning Repository, 2011. DOI: https://doi.org/10.24432/C5CC84.