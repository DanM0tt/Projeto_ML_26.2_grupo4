# Explicabilidade do modelo final

**Responsável:** Antonio Albuquerque (Pessoa D), com apoio da integração (Pessoa A). Modelo explicado: Regressão Logística, escolhida pela regra do projeto; referência de comparação: Gradient Boosting, o de maior AUC na validação.
Modelo escolhido: `logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828` · referência (maior AUC): `gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028`

## Importância global (Permutation Feature Importance)

As informações que mais pesam na Regressão Logística são o número de pedidos no histórico (queda de 0,203 na AUC ao embaralhar), a marcação "tem histórico" (0,082), a idade do CNPJ (0,057), os tipos de credores no Serasa (0,044), a fração de pedidos atrasados (0,035) e o sócio negativado (0,029).

As duas primeiras são quase a mesma coluna: quase todo cliente com histórico tem exatamente 3 pedidos. O modelo dá a elas pesos grandes e opostos, que se compensam, e embaralhar uma só quebra essa compensação. Por isso as duas barras parecem tão grandes: elas devem ser lidas juntas, como o efeito de já ser cliente.

Fora esse par, o resultado bate com a EDA: idade do CNPJ, credores e sócio negativado no Serasa são os sinais mais fortes. O Gradient Boosting, que aprende de outro jeito, chega ao mesmo topo (idade do CNPJ 0,077, credores 0,048, sócio negativado 0,044) e usa o histórico só pelo número de pedidos. A diferença real entre os dois está no atraso dos pedidos, que a Logística aproveita e o Gradient Boosting quase ignora.

![Importância global (Permutation Feature Importance)](figuras/importancia_permutacao.png)

## Efeito das principais features (PDP / ICE)

A idade do CNPJ tem o efeito mais limpo: a probabilidade média de inadimplência cai de forma contínua, de cerca de 0,53 nas empresas mais novas para 0,18 nas mais antigas, e as linhas ICE são quase paralelas, ou seja, o efeito vale para praticamente todos os clientes. Faz sentido de negócio: empresas mais antigas sobreviveram mais tempo e tendem a pagar melhor.

Os gráficos de "nº de pedidos" e "tem histórico" devem ser lidos com cuidado. O PDP varia uma coluna mantendo a outra fixa, o que cria combinações que não existem nos dados (cliente "com histórico" e zero pedidos). Por isso um mostra a probabilidade caindo e o outro subindo; o efeito real das duas juntas é que clientes com histórico ficam menos inadimplentes (21% contra 34%).

![Efeito das principais features (PDP / ICE)](figuras/pdp_ice.png)

## Coeficientes (odds ratios)

Em razões de chances (por desvio-padrão, com o resto igual): a idade do CNPJ multiplica a chance de inadimplência por 0,53, ou seja, empresas mais antigas têm cerca de metade da chance; a fração de pedidos atrasados por 1,84, quase o dobro; os tipos de credores no Serasa por 1,49; e o sócio negativado por 1,46. Os sinais concordam com a importância por permutação e com o PDP.

O par "tem histórico" (4,47) e "nº de pedidos" (0,11) não deve ser lido separadamente: são pesos opostos que se anulam e, juntos, representam o efeito de já ser cliente. Entre as categorias, alguns segmentos e o CNAE agrupado em "outros" aparecem com pesos altos, mas valem para grupos pequenos de clientes e pesam pouco na importância global.

## Explicações locais (LIME)

**Maior risco (probabilidade 0,97):** cliente com histórico e pedidos atrasados, empresa nova e de um segmento com mais inadimplência. Mesmo sem credores no Serasa, os atrasos e a pouca idade da empresa levam a nota quase ao máximo.

**Perto do corte (0,36):** cliente sem histórico. A empresa nova puxa o risco para cima; por outro lado, não ter credores nem sócio negativado no Serasa puxa para baixo, e as duas colunas de histórico se anulam. É exatamente o tipo de caso que deveria ir para um analista, que receberia esses motivos junto com a nota.

**Menor risco (0,004):** empresa antiga, sem credores e sem sócio negativado no Serasa, vinda de um canal de aquisição com pouca inadimplência.

As explicações locais concordam com a importância global: idade do CNPJ, Serasa e histórico aparecem em todos os casos. Na Regressão Logística, a contribuição de cada fator para um cliente também pode ser calculada de forma exata (peso × valor); o LIME serve aqui como checagem e como a mesma ferramenta usada para o Gradient Boosting.

![Explicações locais (LIME)](figuras/lime_perto_do_threshold.png)

## Limitações das explicações

A importância por permutação divide a importância entre colunas correlacionadas e exagera pares que se compensam, como o do histórico. O PDP supõe colunas independentes e, por isso, mostra combinações impossíveis quando elas não são. O LIME é uma aproximação linear em torno de cada cliente e pode variar um pouco com a amostragem. Todas as explicações mostram associação, não causa: a idade do CNPJ está ligada ao risco, mas não é por envelhecer que uma empresa passa a pagar melhor.

## Conclusão

- O que mais determina o risco no modelo escolhido é já ser cliente e o histórico de pagamento (atrasos com razão de chances 1,84), a idade da empresa (0,53) e as restrições no Serasa (1,46 a 1,49).
- O modelo é coerente com a EDA e com o bom senso de crédito, e o Gradient Boosting, que aprende de outra forma, chega aos mesmos sinais.
- Para a Praso, isso significa que cada negativa pode ser explicada ao cliente ou ao analista com os fatores que pesaram, o que sustenta a escolha da Regressão Logística e a proposta de faixas de decisão com análise humana no meio.
