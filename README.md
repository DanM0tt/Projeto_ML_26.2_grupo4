# Previsão de inadimplência na Praso

Projeto final de **CIN0144 – Aprendizado de Máquina e Ciência de Dados** (CIn/UFPE, 2026.2), Equipe 4.
Tema 8 da disciplina, Desafio 1 da Praso.

A Praso vende para negócios com pagamento a prazo e, a cada pedido, decide se aprova ou nega o crédito. Este repositório
estima a probabilidade de um cliente ficar inadimplente (`inadimplente = 1`) e transforma essa probabilidade numa decisão
por meio de um ponto de corte.

## Resultado em uma linha

O modelo final é uma **Regressão Logística** com ROC-AUC de **0,788 no teste** (IC 95%: 0,748 a 0,825) e 0,769 no cenário
só com cadastro. Cinco das seis famílias testadas empatam estatisticamente perto de 0,79; entre as empatadas, a regra do
projeto escolhe a mais interpretável. O Gradient Boosting fica como alternativa.

| Modelo | ROC-AUC validação (média de 10 rodadas) | ROC-AUC teste [IC 95%] | p (Holm) contra o melhor |
|---|---|---|---|
| Gradient Boosting | 0,794 | 0,800 [0,761; 0,836] | referência |
| Random Forest | 0,792 | 0,791 [0,751; 0,828] | 0,262 |
| Rede Neural (MLP) | 0,787 | 0,769 [0,727; 0,809] | 0,262 |
| SVM | 0,786 | 0,781 [0,738; 0,821] | 0,193 |
| **Regressão Logística** | 0,781 | **0,788 [0,748; 0,825]** | 0,055 |
| Árvore de Decisão | 0,750 | 0,750 [0,708; 0,791] | 0,010 (perde) |

Principais achados:

- **O histórico de pedidos ajuda:** retirá-lo custa de 0,016 a 0,022 de AUC em cinco dos seis modelos. A inadimplência
  se refere à última compra de cada cliente (confirmado com a monitoria) e todos os pedidos do histórico foram pagos, o
  que indica que são compras anteriores a ela; sem a data da última compra, porém, isso não pode ser conferido pedido a
  pedido. Cada modelo foi avaliado em dois cenários: só cadastro (clientes novos) e cadastro com histórico (clientes
  recorrentes).
- **Balancear as classes não ajuda:** pesos por classe e SMOTE deslocam as probabilidades, mas não melhoram a ordenação.
- **O ponto de corte pesa mais que o algoritmo:** com a Regressão Logística, o corte de 0,36 (máximo F1) aprova 64% dos
  clientes e deixa passar 106 inadimplentes a cada 1.000; o de 0,15 deixa passar 29, mas aprova só 30%. Trocar a
  Regressão Logística pelo Gradient Boosting, aprovando a mesma fração de clientes, muda esse número em no máximo 9.

O relatório completo está em [`docs/relatorio_final.pdf`](docs/relatorio_final.pdf) e a apresentação em
[`docs/apresentacao.pdf`](docs/apresentacao.pdf).

### Onde está cada resultado

| Arquivo | Conteúdo |
|---|---|
| `results/final/completo/leaderboard.md` | métricas de todos os modelos (cadastro + histórico) |
| `results/final/completo/teste_estatistico_roc_auc.md` | Friedman e Wilcoxon com correção de Holm |
| `results/final/completo/escolha_modelo.md` | aplicação da regra de escolha |
| `results/final/aplicacao/` | o mesmo para o cenário só cadastro |
| `results/final/thresholds_todos_modelos.csv` e `ponto_de_operacao.md` | estratégias de ponto de corte |
| `results/final/hipoteses_todos.csv` | testes de hipótese de todos os modelos |
| `entregas/<modelo>/relatorio_<modelo>.html` | relatório completo de cada modelo |
| `entregas/explicabilidade/explicabilidade.md` | explicabilidade do modelo final |

## Dados

**Os dados da Praso não fazem parte deste repositório.** Para reproduzir, coloque os arquivos fornecidos pela disciplina
em `data/raw/` (veja [`data/README.md`](data/README.md)) e gere a divisão fixa entre desenvolvimento e teste:

```bash
python scripts/criar_splits.py        # cria data/splits.csv (80% / 20%, estratificado, semente 42)
```

Pelo mesmo motivo, as pastas `runs/` guardam configurações, métricas, logs e resultados por rodada, mas não as previsões
por cliente (`oof.csv`, `preds_teste.csv`) nem os modelos treinados (`modelo.joblib`). Esses arquivos são recriados ao
rodar o projeto.

O único dado externo, `data/external/macro_mensal.csv` (Selic, IPCA e inadimplência de pessoas jurídicas, do Banco
Central), é público e foi baixado por `scripts/baixar_macro.py`.

## Como rodar

Requer Python 3.10 ou mais recente e os dados em `data/raw/` (seção anterior).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# reproduz tudo: testes de hipótese e tunagem de cada modelo, análise da rede neural, integração e explicabilidade
bash rodar_tudo.sh                     # TRIALS=3 bash rodar_tudo.sh para um teste rápido (apague runs/ e entregas/*/runs.yaml antes)

# ou por partes
python executar.py --config configs/logreg.yaml            # um experimento (validação cruzada)
python executar.py --config configs/logreg.yaml --teste    # avalia também no teste
python integrar.py                                         # compara os modelos e aplica a regra de escolha
python explicar.py --run <id_da_run>                       # explicabilidade de uma run
```

Os notebooks rodam no Jupyter ou no Google Colab (a primeira célula encontra a pasta do projeto, clonada em `/content`
ou no Google Drive). Os notebooks de modelo (`notebooks/modelos/`) reaproveitam por padrão as execuções já salvas
(`REFAZER_HIPOTESES` e `REFAZER_TUNAGEM` valem `False`) e, no fim, regeneram `entregas/<modelo>/relatorio_<modelo>.html`.

## Organização

```
├── README.md · requirements.txt · rodar_tudo.sh
├── executar.py · tunar.py · integrar.py · comparar.py · explicar.py · analise_mlp.py · gerar_relatorio_modelo.py
│                       pontos de entrada (ficam na raiz porque importam uns aos outros e o pacote src/)
├── src/                pipeline: leitura, engenharia de atributos, pré-processamento, modelos, validação,
│                       rastreamento e relatórios
├── configs/            configuração comum e de cada modelo                         → configs/README.md
├── notebooks/          01–02 análise exploratória · 03 seleção de colunas · 04 integração · 05 explicabilidade
│   └── modelos/        um notebook por modelo: testes de hipótese, tunagem, resultado e textos do relatório do modelo
├── scripts/            preparo dos dados (PDF → CSV, divisão dev/teste, dados do Banco Central)
├── data/               dados externos públicos; os da Praso não são versionados    → data/README.md
├── runs/               cada execução registrada (configuração, métricas, log)       → runs/README.md
├── entregas/           relatório de cada modelo e explicabilidade                   → entregas/README.md
├── results/final/      comparação entre os modelos e escolha                        → results/README.md
└── docs/               relatório final e apresentação
```

| Ponto de entrada | Para que serve |
|---|---|
| `executar.py` | roda um experimento (validação cruzada e, com `--teste`, o teste) e salva em `runs/` |
| `tunar.py` | busca de hiperparâmetros com o Optuna |
| `integrar.py` | junta os modelos, roda `comparar.py` e aplica a regra de escolha |
| `comparar.py` | testes estatísticos e gráficos entre execuções |
| `explicar.py` | explicabilidade de uma execução |
| `analise_mlp.py` | análise extra da rede neural (sementes e curva de aprendizado) |
| `gerar_relatorio_modelo.py` | relatório HTML de um modelo |
| `rodar_tudo.sh` | reproduz o projeto inteiro |

O código segue o fluxo de trabalho da Aula 10 (TrailKeeper): cada experimento é descrito por uma configuração YAML,
passa pelo mesmo pipeline e fica salvo em `runs/<id>/`. Todo número do relatório sai de uma dessas execuções.

## Protocolo

1. Divisão fixa: 80% dos clientes (2.400) para desenvolvimento e 20% (600) para teste, estratificada. O teste é usado uma
   única vez, no modelo tunado.
2. Validação cruzada estratificada 5 × 2 no desenvolvimento (10 rodadas, as mesmas para todos os modelos), com todo o
   pré-processamento ajustado só na parte de treino de cada rodada.
3. Testes de hipótese por modelo, mudando um fator por vez: pesos por classe, SMOTE, só cadastro, colunas selecionadas,
   dados macroeconômicos e município (Wilcoxon pareado, p < 0,05).
4. Ajuste de hiperparâmetros com o Optuna (TPE), maximizando a ROC-AUC, nos dois cenários.
5. Ponto de corte escolhido nas previsões fora da amostra da validação (máximo F1; alternativas: Youden, erros iguais e
   menor custo).
6. Escolha do modelo: maior ROC-AUC média como referência; os que não diferem dela (Wilcoxon com correção de Holm)
   empatam; entre os empatados vence o mais interpretável, na ordem Regressão Logística → Árvore → Random Forest →
   Gradient Boosting → SVM → Rede Neural.

## Equipe

| Papel no código | Responsável | Parte |
|---|---|---|
| Pessoa A | Daniel | dados, engenharia de atributos, integração e relatório |
| Pessoa B | Leonardo | Regressão Logística e SVM |
| Pessoa C | Gabriel Mezzalira | Árvore de Decisão, Random Forest e Gradient Boosting |
| Pessoa D | Antonio Albuquerque | Rede Neural (MLP) e explicabilidade |
