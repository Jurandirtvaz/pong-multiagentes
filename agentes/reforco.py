"""Agente por aprendizado por reforço, com Q-learning tabular.

A tabela Q é atualizada a cada transição, com a recompensa observada e o melhor
valor do estado seguinte. O estado vem da RAM discretizada em quatro dimensões,
porque uma tabela sobre os 128 bytes crus nunca fecharia.

O aprendizado é online: reaproveitar a instância entre episódios mantém o que ela
já aprendeu.
"""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import numpy as np

from .base import Agente
from .ram import BOLA_X_MAXIMO, BOLA_X_MINIMO, EstadoPong, decodificar

# Conjunto mínimo de ações do Pong.
NOOP = 0
FIRE = 1
CIMA = 2
BAIXO = 3

# A tabela Q cobre só estas três. FIRE e as duas de fogo com movimento importam
# apenas no saque, que é tratado à parte, então aprender sobre as 6 ações do
# ambiente dobrava o espaço à toa.
ACOES_PELOTEIO = (NOOP, CIMA, BAIXO)

# Faixas do erro vertical, em pixels. Finas perto do zero e grossas longe: com a
# raquete quase alinhada a decisão muda com poucos pixels, e com a bola do outro
# lado da tela não muda com nada.
LIMITES_ERRO = (-40.0, -24.0, -14.0, -8.0, -4.0, -1.0, 1.0, 4.0, 8.0, 14.0, 24.0, 40.0)


def arquivo_politica(lado: str) -> Path:
    """Caminho da política de um lado.

    A chave da tabela sai orientada pela raquete do agente, então a política de um
    lado não serve no outro. Carregar o arquivo trocado não dá erro: só não acerta
    chave nenhuma, e o agente volta a sortear.
    """
    if lado not in ("esquerda", "direita"):
        raise ValueError("lado deve ser 'esquerda' ou 'direita'")
    return Path(__file__).with_name(f"politica_reforco_{lado}.npz")


class AgenteReforco(Agente):
    """Aprende uma política por Q-learning tabular."""

    nome = "reforco"

    def __init__(
        self,
        lado: str,
        n_acoes: int,
        seed: int | None = None,
        arquivo: Path | str | None = None,
        carregar: bool = True,
        taxa_aprendizado: float = 0.12,
        desconto: float = 0.95,
        epsilon: float = 0.15,
        epsilon_min: float = 0.02,
        decaimento_epsilon: float = 0.997,
    ):
        if lado not in ("esquerda", "direita"):
            raise ValueError("lado deve ser 'esquerda' ou 'direita'")
        if n_acoes <= max(ACOES_PELOTEIO):
            raise ValueError(f"ambiente com {n_acoes} ações não cobre {ACOES_PELOTEIO}")
        self.lado = lado
        self.nome = f"reforco_{lado}"
        # Uma coluna por ação de peloteio, não pelas do ambiente.
        self.n_acoes = len(ACOES_PELOTEIO)
        self.taxa_aprendizado = taxa_aprendizado
        self.desconto = desconto
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.decaimento_epsilon = decaimento_epsilon
        self._rng = np.random.default_rng(seed)

        if carregar:
            try:
                self._q = carregar_politica(arquivo or arquivo_politica(lado))
            except FileNotFoundError:
                self._q = {}
        else:
            self._q = {}
        self._estado_anterior: EstadoPong | None = None
        self._chave_anterior: tuple[int, ...] | None = None
        self._acao_anterior: int | None = None
        self._recompensa_pendente = 0.0
        self._tem_recompensa_pendente = False
        self._ultima_acao = NOOP

    def reiniciar(self) -> None:
        self._estado_anterior = None
        self._chave_anterior = None
        self._acao_anterior = None
        self._recompensa_pendente = 0.0
        self._tem_recompensa_pendente = False
        self._ultima_acao = NOOP

    def agir(self, observacao: np.ndarray) -> int:
        estado = decodificar(observacao)
        em_jogo = estado.bola_em_jogo

        if (
            self._tem_recompensa_pendente
            and self._estado_anterior is not None
            and self._chave_anterior is not None
            and self._acao_anterior is not None
        ):
            # Bola fora de jogo quer dizer que o ponto saiu e o peloteio acabou,
            # então não há estado seguinte para o bootstrap. O estado de saque tem
            # bola_x e bola_y zerados e nunca vira chave, então usá-lo como próximo
            # daria uma chave que a tabela jamais atualiza.
            self._aprender(
                self._chave_anterior,
                self._acao_anterior,
                self._recompensa_pendente,
                self._estado_anterior if em_jogo else None,
                estado if em_jogo else None,
            )
            self._tem_recompensa_pendente = False

        if not em_jogo:
            # A ação aqui só serve para o saque, e o botão é sensível à borda:
            # alternar FIRE e NOOP simula apertar e soltar.
            self._estado_anterior = None
            self._chave_anterior = None
            self._acao_anterior = None
            acao = NOOP if self._ultima_acao == FIRE else FIRE
            self._ultima_acao = acao
            return acao

        chave = self._codificar_estado(estado, self._estado_anterior)
        if self._rng.random() < self.epsilon:
            indice = int(self._rng.integers(self.n_acoes))
        else:
            indice = self._escolher_melhor_acao(chave)

        self._estado_anterior = estado
        self._chave_anterior = chave
        self._acao_anterior = indice
        acao = ACOES_PELOTEIO[indice]
        self._ultima_acao = acao
        return acao

    def observar(
        self, recompensa: float, terminou: bool, truncado: bool = False
    ) -> None:
        if (
            self._estado_anterior is None
            or self._chave_anterior is None
            or self._acao_anterior is None
        ):
            return

        if truncado:
            # Corte por max_cycles não é fim de jogo: a partida continuaria. Cair
            # no ramo de terminou ensinaria que posição de peloteio longo vale
            # zero, o que é falso. Sem estado seguinte para o bootstrap, o certo é
            # descartar esta última transição.
            self._estado_anterior = None
            self._chave_anterior = None
            self._acao_anterior = None
            self._tem_recompensa_pendente = False
            self._ultima_acao = NOOP
            self.epsilon = max(self.epsilon_min, self.epsilon * self.decaimento_epsilon)
            return

        if terminou:
            self._aprender(
                self._chave_anterior,
                self._acao_anterior,
                recompensa,
                None,
                None,
            )
            self._estado_anterior = None
            self._chave_anterior = None
            self._acao_anterior = None
            self._tem_recompensa_pendente = False
            self._ultima_acao = NOOP
            self.epsilon = max(self.epsilon_min, self.epsilon * self.decaimento_epsilon)
            return

        self._recompensa_pendente = recompensa
        self._tem_recompensa_pendente = True

    def _aprender(
        self,
        chave: tuple[int, ...],
        acao: int,
        recompensa: float,
        contexto: EstadoPong | None,
        proximo_estado: EstadoPong | None,
    ) -> None:
        # A linha só é criada aqui, que é onde ela vai ser atualizada.
        valores = self._q.setdefault(chave, np.zeros(self.n_acoes, dtype=np.float64))

        if proximo_estado is None:
            alvo = recompensa
        else:
            proxima_chave = self._codificar_estado(proximo_estado, contexto)
            alvo = recompensa + self.desconto * float(np.max(self._valores(proxima_chave)))

        valores[acao] += self.taxa_aprendizado * (alvo - valores[acao])

    def _valores(self, chave: tuple[int, ...]) -> np.ndarray:
        """Lê a linha da tabela sem criar entrada nova.

        Consultar um estado não é aprender sobre ele. Com setdefault aqui, só
        escolher ação já inchava a tabela: 3000 chamadas de agir() sem nenhum
        observar() criavam 257 linhas de zeros, que entravam no arquivo salvo e no
        total de estados que o treino imprime.
        """
        valores = self._q.get(chave)
        if valores is None:
            return np.zeros(self.n_acoes, dtype=np.float64)
        return valores

    def _escolher_melhor_acao(self, chave: tuple[int, ...]) -> int:
        valores = self._valores(chave)
        melhor_valor = float(np.max(valores))
        melhores = np.flatnonzero(valores == melhor_valor)
        return int(self._rng.choice(melhores))

    def _codificar_estado(
        self, estado: EstadoPong, anterior: EstadoPong | None
    ) -> tuple[int, ...]:
        bola_x_bin = self._bin(estado.bola_x, 16, BOLA_X_MINIMO, BOLA_X_MAXIMO)
        erro_bin = self._bin_erro(estado.bola_y - estado.centro_raquete(self.lado))

        if anterior is None:
            delta_x = 0
            delta_y = 0
        else:
            delta_x = self._sinal(estado.bola_x - anterior.bola_x)
            delta_y = self._sinal(estado.bola_y - anterior.bola_y)

        # Positivo quando a bola se aproxima, valendo para os dois lados.
        aproximando = -delta_x if self.lado == "esquerda" else delta_x

        # São 1.872 estados alcançáveis. Quatro dimensões saíram daqui por
        # repetirem o que outra já dizia: distancia_x era função de bola_x, já que
        # x_raquete é constante; vindo era o sinal de delta_x lido de novo;
        # raquete_relativa empatava com raquete_y; e bola_y com raquete_y
        # separados gastavam 12 x 12 combinações para uma decisão que só depende
        # da diferença entre os dois. O README tem os números.
        return (bola_x_bin, erro_bin, aproximando, delta_y)

    @staticmethod
    def _bin(valor: float, bins: int, minimo: float, maximo: float) -> int:
        if maximo <= minimo:
            return 0
        valor = min(max(valor, minimo), maximo)
        frac = (valor - minimo) / (maximo - minimo)
        return min(bins - 1, int(frac * bins))

    @staticmethod
    def _bin_erro(erro: float) -> int:
        return bisect_right(LIMITES_ERRO, erro)

    @staticmethod
    def _sinal(valor: float) -> int:
        if valor > 0:
            return 1
        if valor < 0:
            return -1
        return 0


def carregar_politica(arquivo: Path | str) -> dict[tuple[int, ...], np.ndarray]:
    caminho = Path(arquivo)
    if not caminho.exists():
        raise FileNotFoundError(
            f"política do agente de reforço não encontrada em {caminho}. "
            "Rode: python treinar_reforco.py --lado esquerda (e --lado direita)"
        )

    # Sem allow_pickle de propósito: carregar pickle executa código na
    # desserialização, e aqui chaves e valores são arrays numéricos retangulares.
    with np.load(caminho) as dados:
        estados = dados["estados"]
        valores = dados["valores"]

    politica: dict[tuple[int, ...], np.ndarray] = {}
    if len(estados) != len(valores):
        raise ValueError("política corrompida: chaves e valores com tamanhos diferentes")

    for estado, valor in zip(estados, valores):
        chave = tuple(int(item) for item in np.asarray(estado).tolist())
        politica[chave] = np.asarray(valor, dtype=np.float64)
    return politica


def salvar_politica(
    politica: dict[tuple[int, ...], np.ndarray],
    arquivo: Path | str,
    **extras,
) -> Path:
    """Grava a tabela Q junto com os metadados do treino."""
    caminho = Path(arquivo)
    # Chaves e valores têm sempre o mesmo tamanho, então cabem em arrays
    # retangulares comuns. Com dtype=object o numpy gravava pickle e a leitura
    # exigia allow_pickle.
    if politica:
        estados = np.array(list(politica.keys()), dtype=np.int32)
        valores = np.array(list(politica.values()), dtype=np.float64)
    else:
        estados = np.zeros((0, 0), dtype=np.int32)
        valores = np.zeros((0, 0), dtype=np.float64)
    np.savez(caminho, estados=estados, valores=valores, **extras)
    return caminho
