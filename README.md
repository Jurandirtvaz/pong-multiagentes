# Pong multiagente: estudo dirigido de IA (2026.1)

Ambiente Pong da biblioteca [PettingZoo](https://pettingzoo.farama.org/), na
categoria Atari, configurado para dar como observação só a RAM do console
(`obs_type="ram"`). A cada passo os dois agentes recebem os mesmos 128 bytes da
memória do Atari, com valores de 0 a 255.

Contexto II do estudo dirigido: tipos diferentes de agentes competindo no mesmo
ambiente. O repositório traz o ambiente, o baseline aleatório, o loop de partida
e os agentes heurístico, genético e de reforço.

## Estrutura

```
ambiente_pong.py       # ambiente PettingZoo do Pong com observação de RAM
jogar.py               # roda partidas entre 2 agentes e mostra o placar
torneio.py             # todo-contra-todo com tabela de classificação
treinar_genetico.py    # algoritmo genético que evolui os pesos
treinar_reforco.py     # Q-learning online do agente de reforço
agentes/
  __init__.py          # reexporta a fábrica e as classes de agente
  base.py              # interface Agente (agir / reiniciar / observar)
  fabrica.py           # registro de agentes usado pela linha de comando
  aleatorio.py         # AgenteAleatorio, o piso de referência
  ram.py               # traduz os 128 bytes em bola, raquetes e placar
  heuristico.py        # AgenteHeuristico, regras sobre o estado da RAM
                       # (com a variante heuristico_preditivo)
  genetico.py          # AgenteGenetico, rede evoluída sem regra escrita
  reforco.py           # AgenteReforco, Q-learning tabular sobre a RAM
  pesos_genetico.npz   # pesos campeões, gerados pelo treino
  politica_reforco_esquerda.npz   # tabelas Q treinadas, uma por raquete
  politica_reforco_direita.npz
scripts/
  inspecionar_ram.py   # mede o mapa da RAM na marra
requirements.txt
LICENSE
```

O `reforco` tem uma política por raquete, porque a chave da tabela Q já sai
orientada pelo lado. As duas estão versionadas; apagar uma faz o agente daquele
lado voltar à tabela vazia, que é o mesmo que jogar por sorteio.

## Ambiente

- Jogo: Pong (`pettingzoo.atari.pong_v3`), dois jogadores competindo.
- Agentes: `first_0` é a raquete da direita e `second_0` é a da esquerda, o
  contrário do que os nomes sugerem. Confirmado com
  `scripts/inspecionar_ram.py`: só o `first_0` mexe o byte 51 da RAM, que é a
  raquete da coluna x=188.
- Observação: vetor de 128 bytes da RAM.
- Ação: 6 opções, sendo `0` parado, `1` saque (FIRE), `2` e `3` movimento
  vertical, e `4` e `5` o saque junto com movimento. Qual das duas sobe e qual
  desce não é garantido pela ROM, por isso o heurístico calibra o sentido em vez
  de assumir.
- Recompensa: `+1` ao marcar ponto e `-1` ao sofrer, então a soma é zero.
- Término: fim da partida em 21 pontos ou `max_cycles`.

### Limite de ciclos

`max_cycles` vale 20 mil por padrão. Uma partida até 21 pontos leva de 4 mil a
15 mil passos, mas quando os dois lados defendem bem o peloteio não termina e por
volta do passo 65 mil a ROM congela: a bola some (o byte 54 vai a zero), as
raquetes param e o ALE começa a descontar pontos de um dos lados. Testei as 6
ações dos dois agentes nesse estado e nenhuma destrava. O corte em 20 mil encerra
o episódio como empate antes de chegar lá.

## Mapa da RAM

`agentes/ram.py` traduz o vetor de 128 bytes em posições. Os endereços foram
medidos neste ambiente, não copiados de tabela pronta:

| byte | conteúdo | faixa medida |
|------|----------|--------------|
| 49 | x da bola | 52 a 205 |
| 54 | y da bola | 45 a 207, com 0 quando está fora de jogo |
| 50 | y da raquete esquerda (`second_0`) | 38 a 203 |
| 51 | y da raquete direita (`first_0`) | 38 a 203 |
| 45 e 46 | coluna de cada raquete | 64 e 188 |

Bola e raquete usam origens verticais diferentes. Nas rebatidas o `bola_y` fica
uns 10 pixels acima do byte da raquete, e é isso que o `DESLOCAMENTO_RAQUETE`
corrige.

Para refazer as medições:

```bash
python scripts/inspecionar_ram.py --passos 25000
```

O script move cada raquete e vê qual byte responde, mede os extremos do eixo
vertical e usa os instantes de rebatida para achar a coluna de cada raquete e o
deslocamento entre os referenciais.

## Agentes

### aleatorio

Sorteia uma ação qualquer. É a referência a ser batida.

### heuristico

Decodifica a RAM, alinha a raquete com a altura atual da bola e para de corrigir
quando a diferença cabe numa zona morta de 3 pixels.

Dois detalhes que o ambiente impõe:

O saque, primeiro. Entre um ponto e o próximo a bola some e o jogo espera FIRE.
Como o botão é sensível à borda, segurar FIRE não dispara de novo, então o agente
alterna FIRE e parado para simular apertar e soltar.

O sentido do eixo, depois. O agente testa nos primeiros passos se a ação `2`
aumenta ou diminui o byte da sua raquete. Assim o mesmo código funciona nos dois
lados, sem constante chumbada.

### genetico

Aqui ninguém programa a decisão. O agente é uma rede pequena, com 6 entradas, 4
neurônios `tanh` e 3 saídas, num total de 43 pesos, e o algoritmo genético só
olha o placar do episódio. Sem gradiente e sem recompensa passo a passo.

As entradas normalizadas são altura da bola, altura da própria raquete,
distância horizontal até ela, velocidade vertical da bola, velocidade horizontal
já orientada (positiva quando a bola vem) e um viés. As saídas pontuam parado,
sobe e desce, e ganha a maior. O saque com FIRE alternado fica fora do que
evolui, senão nenhum indivíduo conseguiria pontuar.

Em cada geração, todo mundo joga partidas curtas de 2500 ciclos nos dois lados e
recebe o saldo médio como aptidão. Os 3 melhores passam intactos por elitismo, os
pais saem de torneios de 3, o cruzamento usa máscara uniforme e os filhos levam
ruído gaussiano em cerca de 30% dos genes.

```bash
python treinar_genetico.py                              # cerca de 10 min
python treinar_genetico.py --geracoes 40 --populacao 40
python treinar_genetico.py --adversario heuristico --inicial agentes/pesos_genetico.npz
```

As sementes mudam a cada geração, senão o campeão decora uma partida específica.

O `pesos_genetico.npz` que está no repositório saiu das duas etapas na ordem
acima: primeiro contra o aleatório, depois retomando esses pesos contra o
heurístico por 20 gerações. Dentro do arquivo vão o vetor `genes` de 43 pesos e
os metadados do treino, ou seja `aptidao`, `adversario`, `lado` e o `historico`
de melhor e média por geração:

```python
import numpy as np
with np.load("agentes/pesos_genetico.npz") as d:
    print(d["aptidao"], d["adversario"], d["historico"])
```

### reforco

Aqui o agente aprende direto durante as partidas, atualizando uma tabela Q com
base na recompensa de cada transição. O estado vira uma chave discreta montada a
partir da RAM.

O treinamento é online: a política melhora a cada episódio e a exploração vai
caindo aos poucos com epsilon-greedy.

A atualização usa a transição atrasada de um passo. O `observar` guarda a
recompensa, e o `agir` seguinte é que fecha o par estado-ação com o estado
seguinte. No fim do episódio o alvo é só a recompensa, sem descontar o próximo
estado, e o epsilon decai.

A chave discreta tem quatro dimensões:

| dimensão da chave | bins |
|---|---|
| `bola_x` | 16 |
| `erro` (`bola_y - centro_raquete`) | 13 |
| `aproximando` | 3 |
| `delta_y` | 3 |

São 1.872 estados alcançáveis, vezes 3 ações, 5.616 valores Q. Varrendo a faixa
medida da RAM saem 1.872 chaves distintas, nem uma a mais.

O `erro` não usa bins uniformes: as faixas são ±1, ±4, ±8, ±14, ±24 e ±40 pixels.
Com a raquete quase alinhada a decisão muda com poucos pixels, e com a bola do
outro lado da tela não muda com nada, então dar a mesma resolução aos dois casos
seria desperdício.

A chave começou com sete dimensões, 331.776 estados sobre as 6 ações do ambiente,
quase 2 milhões de valores Q. Quatro saíram por repetirem o que outra já dizia:

- `distancia_x` era `abs(x_raquete - bola_x)`, e `x_raquete` é constante (64 e
  188, bytes 45 e 46), logo função direta de `bola_x`. Não era idêntica bin a bin,
  porque o `abs` dobra a faixa e os bins eram 8 contra 16, mas não separava nenhum
  par de estados que `bola_x` já não separasse. Fator 8.
- `bola_y` e `raquete_y` separados gastavam 12 x 12 combinações para uma decisão
  que só depende da diferença: o agente reaprendia a alinhar em cada uma das 12
  alturas da raquete. Viraram o `erro`. Fator 11.
- `raquete_relativa` binava `centro_raquete - CENTRO_TELA` em 12 faixas sobre a
  mesma largura de 162 px do `raquete_y`. Deslocar os dois lados da divisão não
  muda o bin, e as duas davam sempre o mesmo número em 1800 de 1800 valores
  testados. Fator 12.
- `vindo` era `int(delta_x < 0)` na esquerda e `int(delta_x > 0)` na direita, o
  sinal de `delta_x` lido duas vezes. Virou o próprio `aproximando`, já orientado
  pelo lado, e `delta_x` saiu. Fator 2.

As ações também caíram de 6 para 3. FIRE e as duas de fogo com movimento só
importam no saque, que já é tratado à parte, então sobraram parado, sobe e desce,
como no heurístico e no genético.

O ponto marcado encerra a transição. Quando a bola sai de jogo o peloteio acabou
e não há estado seguinte para o bootstrap; antes, o estado de saque entrava como
próximo, com `bola_x` e `bola_y` zerados, gerando uma chave que a tabela nunca
atualiza.

Na avaliação a exploração fica desligada. `jogar.py` e `torneio.py` criam o agente
pela `criar_agente`, que passa `epsilon=0`; com o padrão de 0.15 uma ação em cada
sete seria aleatória mesmo com a política pronta, e o torneio mediria exploração
em vez de desempenho. O treino instancia a classe direto e usa o próprio epsilon.

O corte por `max_cycles` não é tratado como fim de jogo. Terminar de verdade, aos
21 pontos, significa que o estado seguinte não vale nada; ser cortado no meio
significa que ele valeria, só não foi visto. Confundir os dois ensinava que
posições de peloteio longo valem zero, então a última transição de um episódio
truncado é descartada em vez de virar alvo errado.

A política vale para um lado só: a chave usa o erro vertical e o sentido da bola
já orientados pela raquete do agente. Por isso o arquivo leva o lado no nome e a
`criar_agente` carrega o que corresponde à raquete que o agente vai ocupar.
Cobrir o torneio inteiro exige as duas corridas:

```bash
python treinar_reforco.py --lado esquerda
python treinar_reforco.py --lado direita
```

Contra o heurístico o treino só anda se partir de uma política já formada, mesma
coisa que trava o genético:

```bash
python treinar_reforco.py --lado esquerda --adversario heuristico \
  --inicial agentes/politica_reforco_esquerda.npz
```

O padrão são 800 episódios de 4 mil ciclos. O epsilon decai por episódio, então o
que gasta exploração é a quantidade de partidas e não o tamanho delas: partidas
curtas rendem mais decaimento pelo mesmo tempo de simulação.

## Resultados

Comparar cada agente só contra o aleatório não diz nada, porque qualquer coisa
que rastreie a bola ganha de 21x0. Por isso o torneio é todo-contra-todo, com
cada confronto disputado nos dois lados:

```bash
python torneio.py --episodios 3
python torneio.py --sem-baseline          # só os agentes de verdade
```

Classificação com 3 partidas por lado (V=3, E=1):

| agente | P | V | E | D | saldo |
|---|---|---|---|---|---|
| `heuristico` | 54 | 18 | 0 | 0 | +367 |
| `reforco` | 36 | 12 | 0 | 6 | +108 |
| `genetico` | 18 | 6 | 0 | 12 | -115 |
| `aleatorio` | 0 | 0 | 0 | 18 | -360 |

Saldo por confronto, linha contra coluna:

| | aleatorio | heuristico | genetico | reforco |
|---|---|---|---|---|
| aleatorio | . | -126 | -109 | -125 |
| heuristico | +126 | . | +126 | +115 |
| genetico | +109 | -126 | . | -98 |
| reforco | +125 | -115 | +98 | . |

Com 2 partidas por lado o saldo tem ruído de uns 3 pontos. Medido no confronto
`genetico` x `aleatorio` em cinco sementes: +73, +78, +77, +70, +71. Diferenças
menores que isso entre duas rodadas não significam nada; para comparar de verdade
vale subir o `--episodios`.

Quatro leituras disso.

A previsão do impacto atrapalha. Antes de fechar o heurístico testei uma versão
que antecipava onde a bola ia cruzar a linha da raquete, extrapolando a
velocidade e simulando as ricochetes. Ela perdeu por +44 de saldo para a versão
que só persegue a altura atual da bola: extrapolar de dois frames erra, e a
raquete sai cedo para o lugar errado, enquanto a versão simples chega a tempo do
mesmo jeito. Ficou guardada como `heuristico_preditivo`, fora do torneio padrão,
e a comparação se repete com `python torneio.py --tipos heuristico heuristico_preditivo`.

O genético aprende a jogar, mas não a defender. Ganha do aleatório com folga,
+109 de saldo em seis partidas, uns 18 pontos em cada, e ainda assim perde de
21x0 para o heurístico: saldo +126, o máximo possível. Rebater bola rápida exige
uma precisão que 43 pesos evoluídos só pelo placar não alcançaram no tempo de
treino usado.

O tamanho da chave decide o reforço. Com a chave de sete dimensões eram 331.776
estados por 6 ações, quase 2 milhões de valores Q, e o agente terminava o treino
sorteando porque quase toda chave visitada era inédita. Com as quatro dimensões
atuais são 5.616 valores, e o mesmo algoritmo, com o mesmo Q-learning e a mesma
recompensa, chega a +19,25 de saldo médio contra o aleatório e passa o genético
por +98 no torneio. Também é o primeiro agente do repositório a tirar ponto do
heurístico: leva -115 em seis partidas, ou seja marcou 11, enquanto o genético
marca zero.

O treino trava contra oponente determinístico, e isso vale para os dois agentes
que treinam. No genético, contra o aleatório a aptidão sobe até +17,5; contra o
heurístico ela melhora de -12 para -4 e congela por 15 gerações no mesmo valor
exato. Sem ruído no adversário a paisagem vira degrau e a mutação gaussiana não
acha a próxima subida. O reforço faz igual: partir do zero contra o heurístico
não sai do lugar, e partindo da política já formada contra o aleatório a média
fecha em -4,9 na esquerda e -5,9 na direita. Nos dois casos a receita é a mesma —
aleatório primeiro, heurístico depois.

## Instalação

Requer Python 3.9 até 3.13.

> No Windows: o Atari do PettingZoo depende do `multi-agent-ale-py`, que não
> publica wheel para Windows, só para Linux e macOS ARM. Use WSL2 com Ubuntu,
> onde a wheel instala pronta e o render sai pelo WSLg. Antes de tudo rode
> `sudo apt install -y python3-venv python3-pip`.

```bash
python3 -m venv ~/pong-venv
source ~/pong-venv/bin/activate

pip install -r requirements.txt
```

Os ambientes Atari precisam das ROMs. O pacote `autorom[accept-rom-license]`
instala elas sozinho, mas se faltar alguma coisa force com:

```bash
AutoROM --accept-license
```

## Execução

Ver os espaços de observação e ação:

```bash
python ambiente_pong.py
```

Rodar partidas:

```bash
python jogar.py --episodios 5                       # aleatório x aleatório
python jogar.py --esquerda heuristico               # heurístico x aleatório
python jogar.py --esquerda genetico --direita heuristico
python jogar.py --direita heuristico --render --atraso 0.03   # câmera lenta
python jogar.py --max-ciclos 40000                  # episódios mais longos
python torneio.py                                   # todos contra todos
```

O `--atraso` é a pausa em segundos entre passos. Com `0.03` dá para acompanhar a
jogada e com `0.1` fica quase quadro a quadro.

### Opções de cada script

`jogar.py`

| opção | padrão | o que faz |
|---|---|---|
| `--esquerda` | `aleatorio` | agente do `second_0` |
| `--direita` | `aleatorio` | agente do `first_0` |
| `--episodios` | 5 | partidas a jogar |
| `--render` | desligado | abre a janela do jogo |
| `--atraso` | 0.0 | pausa em segundos entre passos |
| `--max-ciclos` | 20000 | passos máximos por episódio |
| `--seed` | 0 | semente do primeiro episódio |

`torneio.py`

| opção | padrão | o que faz |
|---|---|---|
| `--tipos` | `aleatorio heuristico genetico reforco` | quem entra no torneio |
| `--episodios` | 3 | partidas por lado em cada confronto |
| `--sem-baseline` | desligado | tira o aleatório da lista |
| `--max-ciclos` | 20000 | passos máximos por episódio |
| `--seed` | 0 | semente base, igual para todos os confrontos |

Cada confronto joga as duas ordens com as mesmas sementes, então o ambiente parte
do mesmo estado nas duas e a única diferença é quem ocupa cada raquete. Em troca,
uma mesma `--episodios` cobre metade das condições iniciais distintas de antes.

`treinar_genetico.py`

| opção | padrão | o que faz |
|---|---|---|
| `--geracoes` | 25 | gerações a evoluir |
| `--populacao` | 30 | indivíduos por geração |
| `--episodios` | 2 | partidas por indivíduo em cada lado |
| `--elite` | 3 | melhores que passam intactos |
| `--taxa-mutacao` | 0.3 | fração dos genes que recebe ruído |
| `--mutacao` | 0.25 | desvio do ruído gaussiano |
| `--lado` | `ambos` | onde o indivíduo joga durante a avaliação |
| `--adversario` | `aleatorio` | oponente de treino |
| `--inicial` | nenhum | retoma de pesos já salvos |
| `--saida` | `agentes/pesos_genetico.npz` | onde gravar o campeão |
| `--seed` | 0 | semente do gerador |

O treino usa partidas curtas de 2500 ciclos, valor fixo em `CICLOS_TREINO`.

`treinar_reforco.py`

| opção | padrão | o que faz |
|---|---|---|
| `--episodios` | 800 | partidas de treino |
| `--lado` | `esquerda` | raquete que o agente aprende a defender |
| `--adversario` | `aleatorio` | oponente de treino |
| `--taxa-aprendizado` | 0.12 | passo da atualização Q |
| `--desconto` | 0.95 | peso do valor futuro |
| `--epsilon` | 0.20 | exploração inicial |
| `--epsilon-min` | 0.02 | piso da exploração |
| `--decaimento-epsilon` | 0.997 | fator por episódio |
| `--max-ciclos` | 4000 | passos máximos por episódio, o `CICLOS_TREINO` |
| `--inicial` | nenhum | continua de uma política salva |
| `--saida` | `agentes/politica_reforco_<lado>.npz` | onde gravar a tabela Q |
| `--seed` | 0 | semente do gerador |

A política é treinada para um lado só. Para cobrir os dois, rode duas vezes
mudando o `--lado`; o `--saida` acompanha sozinho.

`scripts/inspecionar_ram.py` aceita só `--passos` (padrão 400).

## Limitações

- Não há testes automatizados. A conferência do mapa da RAM é o
  `scripts/inspecionar_ram.py`, e a dos agentes é o `torneio.py`.
- O agente genético nunca escolhe a ação parado: a rede evoluída sempre devolve
  sobe ou desce. Isso não trava nada, mas explica o tremor da raquete quando
  a bola está longe.
- O `reforco` não generaliza fora dos 1.872 estados da chave. O que a
  discretização joga fora, ele não vê: dentro de um bin de `bola_x` de 10 pixels,
  bola perto e bola longe são o mesmo estado.
- A política do `reforco` foi treinada contra o `aleatorio` e depois contra o
  `heuristico`. Contra um agente novo, com outro padrão de jogo, não há garantia
  de que os mesmos valores Q sirvam.

## Próximos passos

Adicionar em `agentes/`, todos herdando de `Agente` (`base.py`):

- [x] agente heurístico
- [x] agente genético (rede de 43 pesos evoluída pelo placar)
- [x] agente de aprendizado por reforço

Cada agente novo só precisa implementar `agir(observacao) -> int` e registrar o
nome em `agentes/fabrica.py`.

## Licença

MIT, em `LICENSE`.
