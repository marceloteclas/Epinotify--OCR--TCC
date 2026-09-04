from collections.abc import Callable
from datetime import datetime
from itertools import combinations, product
from math import exp, log

import cv2
import numpy as np
import pytesseract

from app.alinhamento_service import alinhar_documento
from app.bloco_identificacao_service import (
    _extrair_mascara_tinta_numerica,
    _remover_divisorias_laterais,
    preprocessar_cartao_sus,
    preprocessar_data_obito,
    preprocessar_hora,
    preprocessar_naturalidade,
    reconhecer_cartao_sus_cnn,
    reconhecer_data_obito_cnn,
    reconhecer_hora_cnn,
)
from app.htr_service import (
    limpar_bordas_htr,
    preprocessar_nome_para_htr,
    reconhecer_candidatos_naturalidade,
    reconhecer_nome_manuscrito,
    reconhecer_texto_com_vocabulario,
)
from app.digit_service import (
    classificar_digitos_por_componentes,
)
from app.layout_service import (
    recortar_campo_imagem_alinhada,
)
from app.municipio_service import sugerir_municipios
from app.ocupacao_service import (
    listar_codigos_cbo,
    listar_rotulos_ocupacoes,
    obter_ocupacao_por_texto,
    obter_ocupacoes_por_codigo,
)


CAMPOS_INICIAIS = (
    "tipoObito",
    "dataObito",
    "horaObito",
    "cartaoSus",
    "naturalidade",
    "nomeFalecido",
    "nomePai",
    "nomeMae",
    "dataNascimento",
    "idade",
    "sexo",
    "racaCor",
    "situacaoConjugal",
    "escolaridade",
    "ocupacaoHabitual",
)


CONFIGURACOES_CAIXAS = {
    "localOcorrenciaObito": {
        "caixasFixas": [
            ("hospital", 1, (0.053, 0.292, 0.101, 0.500)),
            (
                "outros estabelecimentos de saúde",
                2,
                (0.053, 0.583, 0.101, 0.792),
            ),
            ("domicílio", 3, (0.415, 0.323, 0.461, 0.531)),
            ("via pública", 4, (0.415, 0.573, 0.461, 0.781)),
            ("outros", 5, (0.671, 0.271, 0.719, 0.479)),
            (
                "aldeia indígena",
                6,
                (0.673, 0.573, 0.715, 0.760),
            ),
            ("ignorado", 9, (0.906, 0.500, 0.950, 0.719)),
        ],
        "colunas": [
            {
                "faixaX": (0.035, 0.125),
                "opcoes": [
                    ("hospital", 1),
                    ("outros estabelecimentos de saúde", 2),
                ],
            },
            {
                "faixaX": (0.43, 0.54),
                "opcoes": [
                    ("domicílio", 3),
                    ("via pública", 4),
                ],
            },
            {
                "faixaX": (0.68, 0.80),
                "opcoes": [
                    ("outros", 5),
                    ("aldeia indígena", 6),
                ],
            },
            {
                "faixaX": (0.89, 0.99),
                "opcoes": [
                    ("ignorado", 9),
                ],
            },
        ],
    },
    "sexo": {
        "limiteTintaColorida": 0.20,
        "limiteSugestaoSemCor": 0.80,
        "limiteAutomaticoSemCor": 0.85,
        "colunas": [
            {
                "faixaX": (0.04, 0.20),
                "opcoes": [
                    ("masculino", 1),
                    ("feminino", 2),
                    ("ignorado", 9),
                ],
            }
        ],
    },
    "racaCor": {
        "limiteTintaColorida": 0.20,
        "limiteSugestaoSemCor": 0.80,
        "limiteAutomaticoSemCor": 0.85,
        # A coluna esquerda possui três caixas e funciona como referência
        # vertical para reconstruir a coluna direita quando o X manuscrito
        # rompe o contorno de uma das caixas.
        "colunaReferencia": 0,
        "colunas": [
            {
                "faixaX": (0.015, 0.145),
                "centroX": 0.065,
                "opcoes": [
                    ("branca", 1),
                    ("preta", 2),
                    ("amarela", 3),
                ],
            },
            {
                "faixaX": (0.45, 0.64),
                "centroX": 0.530,
                "opcoes": [
                    ("parda", 4),
                    ("indígena", 5),
                ],
            },
        ],
    },
    "situacaoConjugal": {
        "limiteTintaColorida": 0.20,
        "limiteSugestaoSemCor": 0.80,
        "limiteAutomaticoSemCor": 0.85,
        # A coluna direita costuma permanecer sem marcações e fornece
        # uma referência estável para as três linhas da coluna esquerda.
        "colunaReferencia": 1,
        "colunas": [
            {
                "faixaX": (0.035, 0.10),
                "centroX": 0.065,
                "opcoes": [
                    ("solteiro", 1),
                    ("casado", 2),
                    ("viúvo", 3),
                ],
            },
            {
                "faixaX": (0.39, 0.51),
                "centroX": 0.435,
                "opcoes": [
                    (
                        "separado judicialmente/divorciado",
                        4,
                    ),
                    ("união estável", 5),
                    ("ignorado", 9),
                ],
            },
        ],
    },
    "escolaridade": {
        "limiteTintaColorida": 0.20,
        "limiteSugestaoSemCor": 0.80,
        "limiteAutomaticoSemCor": 0.85,
        # As caixas desta faixa sofrem mais interferência dos rótulos e
        # linhas do formulário. Leituras intermediárias ficam como sugestão,
        # mas somente uma marca muito nítida pode virar valor automático.
        "limiteSugestao": 0.30,
        "limiteAutomatico": 0.42,
        "colunas": [
            {
                "faixaX": (0.02, 0.13),
                "centroX": 0.060,
                "opcoes": [
                    ("sem escolaridade", 0),
                    ("fundamental I (1ª a 4ª série)", 1),
                    ("fundamental II (5ª a 8ª série)", 2),
                ],
            },
            {
                "faixaX": (0.42, 0.58),
                "centroX": 0.500,
                "opcoes": [
                    ("médio (antigo 2º grau)", 3),
                    ("superior incompleto", 4),
                    ("superior completo", 5),
                ],
            },
            {
                "faixaX": (0.74, 0.90),
                "centroX": 0.820,
                "permitirAusente": True,
                "opcoes": [
                    ("ignorado", 9),
                ],
            },
        ],
    },
    "escolaridadeMae": {
        "limiteSugestao": 0.30,
        "limiteAutomatico": 0.42,
        "colunas": [
            {
                "faixaX": (0.02, 0.13),
                "opcoes": [
                    ("sem escolaridade", 0),
                    ("fundamental I (1ª a 4ª série)", 1),
                    ("fundamental II (5ª a 8ª série)", 2),
                ],
            },
            {
                "faixaX": (0.42, 0.58),
                "opcoes": [
                    ("médio (antigo 2º grau)", 3),
                    ("superior incompleto", 4),
                    ("superior completo", 5),
                ],
            },
            {
                "faixaX": (0.74, 0.90),
                "opcoes": [
                    ("ignorado", 9),
                ],
            },
        ],
    },
    "tipoGravidez": {
        # O Bloco IV é condicional. Ruído e linhas impressas não podem
        # transformar uma ficha adulta em gravidez dupla, por exemplo.
        "limiteSugestao": 0.30,
        "limiteAutomatico": 0.42,
        "diferencaMinima": 0.12,
        "colunas": [
            {
                "faixaX": (0.08, 0.30),
                "opcoes": [
                    ("única", 1),
                    ("dupla", 2),
                    ("tripla e mais", 3),
                    ("ignorada", 9),
                ],
            },
        ],
    },
    "tipoParto": {
        "limiteSugestao": 0.30,
        "limiteAutomatico": 0.42,
        "diferencaMinima": 0.12,
        "colunas": [
            {
                "faixaX": (0.08, 0.32),
                "opcoes": [
                    ("vaginal", 1),
                    ("cesáreo", 2),
                    ("ignorado", 9),
                ],
            },
        ],
    },
    "morteRelacaoParto": {
        "colunas": [
            {
                "faixaX": (0.03, 0.22),
                "opcoes": [("antes", 1)],
            },
            {
                "faixaX": (0.27, 0.47),
                "opcoes": [("durante", 2)],
            },
            {
                "faixaX": (0.52, 0.72),
                "opcoes": [("depois", 3)],
            },
            {
                "faixaX": (0.78, 0.98),
                "opcoes": [("ignorado", 9)],
            },
        ],
    },
    "morteMulherIdadeFertil": {
        "caixasFixas": [
            ("na gravidez", 1, (0.035, 0.48, 0.080, 0.64)),
            ("no parto", 2, (0.035, 0.73, 0.080, 0.89)),
            ("no abortamento", 3, (0.225, 0.48, 0.270, 0.64)),
            (
                "até 42 dias após o término da gestação",
                4,
                (0.225, 0.73, 0.270, 0.89),
            ),
            (
                "de 43 dias a 1 ano após o término da gestação",
                5,
                (0.585, 0.48, 0.630, 0.64),
            ),
            (
                "não ocorreu nesses períodos",
                8,
                (0.585, 0.73, 0.630, 0.89),
            ),
            ("ignorado", 9, (0.940, 0.60, 0.985, 0.78)),
        ],
    },
    "assistenciaMedica": {
        "ladoMinimoAbsoluto": 7,
        "ladoMinimoRelativo": 0.07,
        "colunaReferencia": 2,
        "colunas": [
            {
                "faixaX": (0.08, 0.22),
                "centroX": 0.135,
                "opcoes": [("sim", 1)],
            },
            {
                "faixaX": (0.32, 0.48),
                "centroX": 0.380,
                "opcoes": [("não", 2)],
            },
            {
                "faixaX": (0.56, 0.70),
                "centroX": 0.620,
                "opcoes": [("ignorado", 9)],
            },
        ],
    },
    "necropsia": {
        "ladoMinimoAbsoluto": 7,
        "ladoMinimoRelativo": 0.07,
        "colunaReferencia": 0,
        "colunas": [
            {
                "faixaX": (0.00, 0.15),
                "centroX": 0.045,
                "opcoes": [("sim", 1)],
            },
            {
                "faixaX": (0.22, 0.43),
                "centroX": 0.315,
                "opcoes": [("não", 2)],
            },
            {
                "faixaX": (0.52, 0.75),
                "centroX": 0.630,
                "opcoes": [("ignorado", 9)],
            },
        ],
    },
    "obitoAtestadoPorMedico": {
        "colunaReferencia": 0,
        "ladoMinimoAbsoluto": 7,
        "ladoMinimoRelativo": 0.07,
        "proporcaoMinima": 0.50,
        "colunas": [
            {
                "faixaX": (0.04, 0.18),
                "centroX": 0.090,
                "espacamentoRelativo": 0.23,
                "ancorarReferenciaInicio": True,
                "opcoes": [
                    ("assistente", 1),
                    ("substituto", 2),
                    ("IML", 3),
                ],
            },
            {
                "faixaX": (0.55, 0.72),
                "centroX": 0.610,
                "opcoes": [
                    ("SVO", 4),
                    ("outro", 5),
                ],
            },
        ],
    },
    "tipoMorteNaoNatural": {
        "colunas": [
            {
                "faixaX": (0.12, 0.24),
                "selecionarPrimeiras": True,
                "opcoes": [("acidente", 1), ("suicídio", 2)],
            },
            {
                "faixaX": (0.57, 0.70),
                "selecionarPrimeiras": True,
                "opcoes": [("homicídio", 3), ("outros", 4)],
            },
            {
                "faixaX": (0.88, 0.99),
                "selecionarPrimeiras": True,
                "opcoes": [("ignorado", 9)],
            },
        ],
    },
    "acidenteTrabalho": {
        "colunas": [
            {
                "faixaX": (0.08, 0.26),
                "selecionarPrimeiras": True,
                "opcoes": [("sim", 1), ("não", 2)],
            },
            {
                "faixaX": (0.72, 0.94),
                "selecionarPrimeiras": True,
                "opcoes": [("ignorado", 9)],
            },
        ],
    },
    "fonteInformacao": {
        "ladoMaximoRelativo": 0.40,
        "colunas": [
            {
                "faixaX": (0.01, 0.15),
                "selecionarPrimeiras": True,
                "opcoes": [
                    ("ocorrência policial", 1),
                    ("hospital", 2),
                ],
            },
            {
                "faixaX": (0.28, 0.43),
                "selecionarPrimeiras": True,
                "opcoes": [("família", 3)],
            },
            {
                "faixaX": (0.60, 0.75),
                "selecionarPrimeiras": True,
                "opcoes": [("outros", 4)],
            },
            {
                "faixaX": (0.87, 0.99),
                "selecionarPrimeiras": True,
                "opcoes": [("ignorado", 9)],
            },
        ],
    },
    "tipoLocalAcidenteViolencia": {
        "colunas": [
            {
                "faixaX": (0.01, 0.15),
                "selecionarPrimeiras": True,
                "opcoes": [
                    ("via pública", 1),
                    ("domicílio de residência", 2),
                    ("outro domicílio", 3),
                ],
            },
            {
                "faixaX": (0.48, 0.63),
                "selecionarPrimeiras": True,
                "opcoes": [
                    ("estabelecimento comercial", 4),
                    ("outros", 5),
                    ("ignorado", 9),
                ],
            },
        ],
    },
}


def _recortar_campos(
    imagem: np.ndarray,
    tipo_formulario: str,
) -> dict[str, np.ndarray]:
    return {
        campo: recortar_campo_imagem_alinhada(
            imagem,
            tipo_formulario,
            campo,
        )[0]
        for campo in CAMPOS_INICIAIS
    }


def _reconhecer_tipo_obito(
    campo: np.ndarray,
) -> dict:
    altura, largura = campo.shape[:2]
    cinza = cv2.cvtColor(
        campo,
        cv2.COLOR_BGR2GRAY,
    )
    mascara_tinta = cv2.threshold(
        cinza,
        160,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]

    # Mede o interior das duas caixas, sem depender da cor da
    # caneta. Isso atende tinta azul, preta e digitalizações em
    # tons de cinza, além de excluir os rótulos à direita.
    # O recorte inclui, à esquerda, o número impresso de cada opção.
    # As coordenadas antigas mediam esse número em vez do interior das
    # caixas. A faixa abaixo acompanha as caixas após o alinhamento
    # canônico compartilhado pelas duas versões da DO.
    x1 = int(largura * 0.300)
    x2 = int(largura * 0.400)
    regioes = {
        "fetal": (
            int(altura * 0.535),
            int(altura * 0.650),
        ),
        "naoFetal": (
            int(altura * 0.795),
            int(altura * 0.930),
        ),
    }
    pontuacoes = {}

    for opcao, (y1, y2) in regioes.items():
        regiao = mascara_tinta[y1:y2, x1:x2]
        pontuacoes[opcao] = round(
            float(np.count_nonzero(regiao))
            / max(regiao.size, 1),
            4,
        )

    ordenadas = sorted(
        pontuacoes.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    melhor_opcao, maior = ordenadas[0]
    segunda_maior = ordenadas[1][1]
    diferenca = maior - segunda_maior
    marcada = (
        maior >= 0.18
        and diferenca >= 0.08
    )
    confianca = 0.0

    if marcada:
        confianca = round(
            min(1.0, 0.50 + diferenca * 2.5),
            4,
        )

    valor = None

    if marcada:
        valor = (
            "não fetal"
            if melhor_opcao == "naoFetal"
            else "fetal"
        )

    revisao = (
        valor is None
        or confianca < 0.70
    )

    return {
        "valor": valor,
        "pontuacoes": pontuacoes,
        "confianca": confianca,
        "revisaoNecessaria": revisao,
        "metodo": "deteccao-marcacao-caixa",
    }


def reconhecer_tipo_obito(
    campo: np.ndarray,
) -> dict:
    """Interface compartilhada para a marcação fetal/não fetal."""
    return _reconhecer_tipo_obito(campo)


def _sobreposicao_caixas(
    primeira: tuple[int, int, int, int],
    segunda: tuple[int, int, int, int],
) -> float:
    x1, y1, largura1, altura1 = primeira
    x2, y2, largura2, altura2 = segunda
    esquerda = max(x1, x2)
    topo = max(y1, y2)
    direita = min(x1 + largura1, x2 + largura2)
    base = min(y1 + altura1, y2 + altura2)
    intersecao = max(0, direita - esquerda) * max(
        0,
        base - topo,
    )
    uniao = (
        largura1 * altura1
        + largura2 * altura2
        - intersecao
    )

    return intersecao / max(uniao, 1)


def _localizar_caixas_opcoes(
    campo: np.ndarray,
    configuracao: dict,
) -> tuple[np.ndarray, list[dict]]:
    altura, largura = campo.shape[:2]
    cinza = cv2.cvtColor(
        campo,
        cv2.COLOR_BGR2GRAY,
    )
    mascara = cv2.threshold(
        cinza,
        175,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]
    azul, verde, vermelho = cv2.split(
        campo.astype(np.int16)
    )
    mascara_colorida = (
        (
            (azul - verde >= 12)
            & (azul - vermelho >= 12)
        )
        | (
            (vermelho - verde >= 12)
            & (vermelho - azul >= 12)
        )
    ).astype(np.uint8) * 255
    linhas_horizontais = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(15, int(largura * 0.18)), 1),
        ),
    )
    perfil_horizontal = np.count_nonzero(
        linhas_horizontais,
        axis=1,
    )
    linhas_limite = np.where(
        (
            perfil_horizontal
            >= int(largura * 0.25)
        )
        & (
            np.arange(altura)
            >= int(altura * 0.45)
        )
    )[0]
    linhas_hough = cv2.HoughLinesP(
        cv2.Canny(cinza, 50, 150),
        1,
        np.pi / 180,
        threshold=max(20, int(largura * 0.18)),
        minLineLength=max(30, int(largura * 0.30)),
        maxLineGap=max(8, int(largura * 0.08)),
    )
    limites_hough = []

    if linhas_hough is not None:
        for linha in linhas_hough.reshape(-1, 4):
            x1, y1, x2, y2 = (int(valor) for valor in linha)

            if (
                abs(y2 - y1) <= max(3, int(altura * 0.04))
                and (y1 + y2) / 2 >= altura * 0.45
                and abs(x2 - x1) >= largura * 0.30
            ):
                limites_hough.append((y1 + y2) / 2)

    if limites_hough:
        limite_inferior = int(round(max(limites_hough)))
    elif linhas_limite.size:
        limite_inferior = int(linhas_limite[0])
    else:
        limite_inferior = altura
    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    lado_minimo = max(
        configuracao.get("ladoMinimoAbsoluto", 13),
        int(
            altura
            * configuracao.get(
                "ladoMinimoRelativo",
                0.14,
            )
        ),
    )
    lado_maximo = max(
        lado_minimo + 1,
        int(
            altura
            * configuracao.get(
                "ladoMaximoRelativo",
                0.30,
            )
        ),
    )
    candidatas: list[tuple[int, int, int, int]] = []

    for contorno in contornos:
        x, y, caixa_largura, caixa_altura = cv2.boundingRect(
            contorno
        )
        proporcao = caixa_largura / max(caixa_altura, 1)

        if not (
            lado_minimo <= caixa_largura <= lado_maximo
            and lado_minimo <= caixa_altura <= lado_maximo
            and configuracao.get("proporcaoMinima", 0.70)
            <= proporcao
            <= configuracao.get("proporcaoMaxima", 1.45)
        ):
            continue

        # A linha divisória inferior pode atravessar a última opção em
        # digitalizações ligeiramente deslocadas. Conservamos uma margem de
        # uma caixa para não descartar "ignorado" e outras últimas linhas.
        if (
            y + caixa_altura / 2
            >= limite_inferior + lado_maximo
        ):
            continue

        candidatas.append(
            (x, y, caixa_largura, caixa_altura)
        )

    candidatas.sort(
        key=lambda caixa: caixa[2] * caixa[3],
        reverse=True,
    )
    unicas: list[tuple[int, int, int, int]] = []

    for candidata in candidatas:
        if any(
            _sobreposicao_caixas(candidata, existente)
            >= 0.30
            for existente in unicas
        ):
            continue
        unicas.append(candidata)

    caixas_opcoes: list[dict] = []
    posicoes_y_referencia = None
    caixas_referencia_selecionadas = None
    indice_referencia = configuracao.get(
        "colunaReferencia"
    )

    if indice_referencia is not None:
        coluna_referencia = configuracao["colunas"][
            indice_referencia
        ]
        ref_inicio, ref_fim = coluna_referencia["faixaX"]
        quantidade_referencia = len(
            coluna_referencia["opcoes"]
        )
        caixas_referencia = [
            caixa
            for caixa in unicas
            if ref_inicio
            <= (caixa[0] + caixa[2] / 2) / largura
            <= ref_fim
        ]
        caixas_referencia.sort(key=lambda caixa: caixa[1])
        # A faixa da coluna de referência não inclui o número do campo;
        # por isso, as primeiras caixas formam a grade correta. Usar as
        # últimas poderia capturar um pequeno contorno da linha inferior.
        caixas_referencia = caixas_referencia[
            :quantidade_referencia
        ]

        if (
            len(caixas_referencia) > 1
            and coluna_referencia.get("espacamentoRelativo")
            and (
                caixas_referencia[1][1]
                - caixas_referencia[0][1]
            )
            < altura * 0.12
        ):
            caixas_referencia = caixas_referencia[:1]

        if (
            len(caixas_referencia) == 1
            and quantidade_referencia > 1
            and coluna_referencia.get("espacamentoRelativo")
        ):
            caixa_ref = caixas_referencia[0]
            espacamento_ref = max(
                1,
                int(
                    round(
                        altura
                        * coluna_referencia[
                            "espacamentoRelativo"
                        ]
                    )
                ),
            )
            caixas_referencia = [
                (
                    caixa_ref[0],
                    caixa_ref[1] + indice * espacamento_ref,
                    caixa_ref[2],
                    caixa_ref[3],
                )
                for indice in range(quantidade_referencia)
            ]

        if (
            1 < len(caixas_referencia) < quantidade_referencia
        ):
            larguras_ref = [caixa[2] for caixa in caixas_referencia]
            alturas_ref = [caixa[3] for caixa in caixas_referencia]
            espacamentos_ref = np.diff(
                [caixa[1] for caixa in caixas_referencia]
            )
            espacamento_ref = max(
                1,
                int(round(float(np.median(espacamentos_ref)))),
            )
            largura_ref = int(round(float(np.median(larguras_ref))))
            altura_ref = int(round(float(np.median(alturas_ref))))
            centro_ref = int(
                round(
                    float(
                        np.median(
                            [
                                caixa[0] + caixa[2] / 2
                                for caixa in caixas_referencia
                            ]
                        )
                    )
                )
            )
            if coluna_referencia.get(
                "ancorarReferenciaInicio"
            ):
                inicio_ref = caixas_referencia[0][1]
            else:
                inicio_ref = max(
                    0,
                    caixas_referencia[-1][1]
                    - (quantidade_referencia - 1)
                    * espacamento_ref,
                )
            caixas_referencia = [
                (
                    max(0, centro_ref - largura_ref // 2),
                    inicio_ref + indice * espacamento_ref,
                    largura_ref,
                    altura_ref,
                )
                for indice in range(quantidade_referencia)
            ]

        if len(caixas_referencia) == quantidade_referencia:
            caixas_referencia_selecionadas = caixas_referencia
            posicoes_y_referencia = [
                caixa[1]
                for caixa in caixas_referencia
            ]

    for indice_coluna, coluna in enumerate(
        configuracao["colunas"]
    ):
        faixa_inicio, faixa_fim = coluna["faixaX"]
        quantidade = len(coluna["opcoes"])
        caixas_coluna = [
            caixa
            for caixa in unicas
            if faixa_inicio
            <= (caixa[0] + caixa[2] / 2) / largura
            <= faixa_fim
        ]
        caixas_coluna.sort(key=lambda caixa: caixa[1])

        # O número impresso do campo também pode parecer uma caixa.
        # As opções verdadeiras formam a sequência inferior do grupo.
        if (
            indice_coluna == indice_referencia
            and caixas_referencia_selecionadas is not None
        ):
            caixas_coluna = caixas_referencia_selecionadas
        elif coluna.get("selecionarPrimeiras"):
            caixas_coluna = caixas_coluna[:quantidade]
        else:
            caixas_coluna = caixas_coluna[-quantidade:]

        if (
            posicoes_y_referencia is not None
            and indice_coluna != indice_referencia
        ):
            caixas_base = caixas_coluna or unicas

            if caixas_base:
                largura_media = int(
                    round(
                        float(
                            np.median(
                                [caixa[2] for caixa in caixas_base]
                            )
                        )
                    )
                )
                altura_media = int(
                    round(
                        float(
                            np.median(
                                [caixa[3] for caixa in caixas_base]
                            )
                        )
                    )
                )
                centro_x = int(
                    round(
                        coluna.get(
                            "centroX",
                            float(
                                np.median(
                                    [
                                        caixa[0] + caixa[2] / 2
                                        for caixa in caixas_base
                                    ]
                                )
                            )
                            / largura,
                        )
                        * largura
                    )
                )
                indice_linha = coluna.get(
                    "indiceLinhaReferencia"
                )

                if quantidade == 1 and indice_linha is not None:
                    posicoes_alvo = [
                        posicoes_y_referencia[
                            min(
                                indice_linha,
                                len(posicoes_y_referencia) - 1,
                            )
                        ]
                    ]
                else:
                    posicoes_alvo = list(posicoes_y_referencia)

                    if len(posicoes_alvo) >= 2:
                        espacamento_alvo = int(
                            round(
                                float(
                                    np.median(
                                        np.diff(posicoes_alvo)
                                    )
                                )
                            )
                        )
                    else:
                        espacamento_alvo = max(
                            altura_media + 2,
                            int(round(altura_media * 1.20)),
                        )

                    while len(posicoes_alvo) < quantidade:
                        posicoes_alvo.append(
                            posicoes_alvo[-1]
                            + espacamento_alvo
                        )
                    posicoes_alvo = posicoes_alvo[:quantidade]

                caixas_coluna = [
                    (
                        max(0, centro_x - largura_media // 2),
                        y,
                        largura_media,
                        altura_media,
                    )
                    for y in posicoes_alvo
                ]

        if 0 < len(caixas_coluna) < quantidade:
            alturas = [caixa[3] for caixa in caixas_coluna]
            larguras = [caixa[2] for caixa in caixas_coluna]
            altura_media = int(round(float(np.median(alturas))))
            largura_media = int(round(float(np.median(larguras))))
            espacamento_esperado = max(
                altura_media + 2,
                int(round(altura_media * 1.20)),
            )
            melhor_grade = None
            melhor_custo = float("inf")

            for indices in combinations(
                range(quantidade),
                len(caixas_coluna),
            ):
                if len(caixas_coluna) >= 2:
                    diferenca_indices = (
                        indices[-1] - indices[0]
                    )
                    espacamento = (
                        caixas_coluna[-1][1]
                        - caixas_coluna[0][1]
                    ) / max(diferenca_indices, 1)
                else:
                    espacamento = espacamento_esperado

                if espacamento <= 0:
                    continue

                inicios = [
                    caixa[1] - indice * espacamento
                    for caixa, indice in zip(
                        caixas_coluna,
                        indices,
                        strict=True,
                    )
                ]
                inicio = float(np.mean(inicios))
                residuo = sum(
                    abs(
                        caixa[1]
                        - (inicio + indice * espacamento)
                    )
                    for caixa, indice in zip(
                        caixas_coluna,
                        indices,
                        strict=True,
                    )
                )
                fim_grade = (
                    inicio
                    + (quantidade - 1) * espacamento
                    + altura_media
                )
                penalidade_limites = (
                    max(0.0, -inicio) * 4
                    # A última caixa pode ser parcialmente cortada pelo
                    # recorte do campo. Aceitamos uma caixa de tolerância
                    # antes de penalizar a grade; isso evita deslocar uma
                    # marca da segunda linha para a terceira.
                    + max(
                        0.0,
                        fim_grade - (altura + altura_media),
                    )
                    * 4
                )
                penalidade_espacamento = abs(
                    espacamento - espacamento_esperado
                ) * 0.35
                custo = (
                    residuo
                    + penalidade_limites
                    + penalidade_espacamento
                )

                if custo < melhor_custo:
                    melhor_custo = custo
                    melhor_grade = (
                        inicio,
                        espacamento,
                        indices,
                    )

            if melhor_grade is not None:
                inicio, espacamento, indices = melhor_grade
                por_indice = {
                    indice: caixa
                    for indice, caixa in zip(
                        indices,
                        caixas_coluna,
                        strict=True,
                    )
                }
                centro_x = int(
                    round(
                        float(
                            np.median(
                                [
                                    caixa[0] + caixa[2] / 2
                                    for caixa in caixas_coluna
                                ]
                            )
                        )
                    )
                )
                caixas_coluna = [
                    por_indice.get(
                        indice,
                        (
                            max(0, centro_x - largura_media // 2),
                            max(
                                0,
                                int(
                                    round(
                                        inicio
                                        + indice * espacamento
                                    )
                                ),
                            ),
                            largura_media,
                            altura_media,
                        ),
                    )
                    for indice in range(quantidade)
                ]

        if len(caixas_coluna) != quantidade:
            if coluna.get("permitirAusente"):
                for valor, codigo in coluna["opcoes"]:
                    caixas_opcoes.append(
                        {
                            "valor": valor,
                            "codigo": codigo,
                            "pontuacao": 0.0,
                            "pontuacaoEscura": 0.0,
                            "pontuacaoTintaColorida": 0.0,
                            "caixa": {
                                "x": 0,
                                "y": 0,
                                "largura": 0,
                                "altura": 0,
                            },
                            "caixaNaoLocalizada": True,
                        }
                    )
                continue
            raise ValueError(
                "Não foi possível localizar todas as caixas de "
                "marcação do campo "
                f"(esperadas: {quantidade}; localizadas: "
                f"{len(caixas_coluna)}; faixa X: "
                f"{faixa_inicio:.2f}-{faixa_fim:.2f})."
            )

        for (valor, codigo), caixa in zip(
            coluna["opcoes"],
            caixas_coluna,
            strict=True,
        ):
            x, y, caixa_largura, caixa_altura = caixa
            margem_x = max(2, int(caixa_largura * 0.16))
            margem_y = max(2, int(caixa_altura * 0.16))
            interior = mascara[
                y + margem_y:y + caixa_altura - margem_y,
                x + margem_x:x + caixa_largura - margem_x,
            ]
            interior_colorido = mascara_colorida[
                y + margem_y:y + caixa_altura - margem_y,
                x + margem_x:x + caixa_largura - margem_x,
            ]
            area = max(interior.size, 1)
            densidade_escura = float(
                np.count_nonzero(interior)
            ) / area
            densidade_colorida = float(
                np.count_nonzero(interior_colorido)
            ) / area
            pontuacao = min(
                1.0,
                densidade_escura
                + 2.0 * densidade_colorida,
            )
            caixas_opcoes.append(
                {
                    "valor": valor,
                    "codigo": codigo,
                    "pontuacao": round(pontuacao, 4),
                    "pontuacaoEscura": round(
                        densidade_escura,
                        4,
                    ),
                    "pontuacaoTintaColorida": round(
                        densidade_colorida,
                        4,
                    ),
                    "caixa": {
                        "x": x,
                        "y": y,
                        "largura": caixa_largura,
                        "altura": caixa_altura,
                    },
                }
            )

    return mascara, caixas_opcoes


def _reconhecer_grupo_caixas(
    campo: np.ndarray,
    nome_campo: str,
) -> dict:
    configuracao = CONFIGURACOES_CAIXAS[nome_campo]
    caixas_fixas = configuracao.get(
        "caixasFixas"
    )

    if caixas_fixas:
        altura, largura = campo.shape[:2]
        cinza = cv2.cvtColor(
            campo,
            cv2.COLOR_BGR2GRAY,
        )
        mascara_escura = cv2.threshold(
            cinza,
            175,
            255,
            cv2.THRESH_BINARY_INV,
        )[1]
        azul, verde, vermelho = cv2.split(
            campo.astype(np.int16)
        )
        mascara_colorida = (
            (
                (azul - verde >= 12)
                & (azul - vermelho >= 12)
            )
            | (
                (vermelho - verde >= 12)
                & (vermelho - azul >= 12)
            )
        ).astype(np.uint8) * 255
        opcoes = []

        for valor, codigo, coordenadas in caixas_fixas:
            x1, y1, x2, y2 = coordenadas
            x = int(round(x1 * largura))
            y = int(round(y1 * altura))
            caixa_largura = max(
                1,
                int(round((x2 - x1) * largura)),
            )
            caixa_altura = max(
                1,
                int(round((y2 - y1) * altura)),
            )
            margem_x = max(1, int(caixa_largura * 0.10))
            margem_y = max(1, int(caixa_altura * 0.10))
            fatia_y = slice(
                y + margem_y,
                y + caixa_altura - margem_y,
            )
            fatia_x = slice(
                x + margem_x,
                x + caixa_largura - margem_x,
            )
            interior_escuro = mascara_escura[
                fatia_y,
                fatia_x,
            ]
            interior_colorido = mascara_colorida[
                fatia_y,
                fatia_x,
            ]
            area = max(interior_escuro.size, 1)
            densidade_escura = float(
                np.count_nonzero(interior_escuro)
            ) / area
            densidade_colorida = float(
                np.count_nonzero(interior_colorido)
            ) / area
            pontuacao = min(
                1.0,
                densidade_escura
                + 2.0 * densidade_colorida,
            )
            opcoes.append(
                {
                    "valor": valor,
                    "codigo": codigo,
                    "pontuacao": round(pontuacao, 4),
                    "pontuacaoEscura": round(
                        densidade_escura,
                        4,
                    ),
                    "pontuacaoTintaColorida": round(
                        densidade_colorida,
                        4,
                    ),
                    "caixa": {
                        "x": x,
                        "y": y,
                        "largura": caixa_largura,
                        "altura": caixa_altura,
                    },
                }
            )
    else:
        _, opcoes = _localizar_caixas_opcoes(
            campo,
            configuracao,
        )
    ordenadas = sorted(
        opcoes,
        key=lambda opcao: opcao["pontuacao"],
        reverse=True,
    )
    melhor = ordenadas[0]
    segunda = ordenadas[1]
    diferenca = (
        melhor["pontuacao"]
        - segunda["pontuacao"]
    )
    limite_sugestao = configuracao.get(
        "limiteSugestao",
        0.18,
    )
    limite_automatico = configuracao.get(
        "limiteAutomatico",
        0.18,
    )
    maior_tinta_colorida = max(
        opcao.get("pontuacaoTintaColorida", 0.0)
        for opcao in opcoes
    )
    tem_tinta_na_caixa = (
        maior_tinta_colorida
        >= configuracao.get("limiteTintaColorida", 0.04)
    )
    diferenca_minima = configuracao.get(
        "diferencaMinima",
        0.08,
    )
    if tem_tinta_na_caixa:
        tem_sinal = (
            melhor["pontuacao"] >= limite_sugestao
            and diferenca
            >= configuracao.get(
                "diferencaMinimaSugestao",
                0.04,
            )
        )
        marcada = (
            tem_sinal
            and melhor["pontuacao"] >= limite_automatico
            and diferenca >= diferenca_minima
        )
    else:
        # Sem tinta colorida, bordas, números e rótulos impressos podem ter
        # densidade semelhante a um X. Uma marca preta/cinza continua sendo
        # aceita, porém somente quando for forte e claramente distinta das
        # demais opções. Leituras fracas ficam vazias em vez de gerarem um
        # falso positivo silencioso.
        ordenadas_sem_cor = sorted(
            opcoes,
            key=lambda opcao: opcao.get(
                "pontuacaoEscura",
                opcao["pontuacao"],
            ),
            reverse=True,
        )
        melhor = ordenadas_sem_cor[0]
        segunda = ordenadas_sem_cor[1]
        melhor_escura = melhor.get(
            "pontuacaoEscura",
            melhor["pontuacao"],
        )
        segunda_escura = segunda.get(
            "pontuacaoEscura",
            segunda["pontuacao"],
        )
        diferenca = melhor_escura - segunda_escura
        limite_sugestao_sem_cor = configuracao.get(
            "limiteSugestaoSemCor",
            0.55,
        )
        limite_automatico_sem_cor = configuracao.get(
            "limiteAutomaticoSemCor",
            0.65,
        )
        diferenca_minima_sem_cor = configuracao.get(
            "diferencaMinimaSemCor",
            0.18,
        )
        tem_sinal = (
            melhor_escura >= limite_sugestao_sem_cor
            and diferenca >= diferenca_minima_sem_cor
        )
        marcada = (
            tem_sinal
            and melhor_escura
            >= limite_automatico_sem_cor
        )
    confianca = 0.0

    if marcada:
        confianca = round(
            min(1.0, 0.55 + diferenca * 2.5),
            4,
        )

    return {
        "valor": melhor["valor"] if marcada else None,
        "codigo": melhor["codigo"] if marcada else None,
        "valorSugerido": (
            melhor["valor"] if tem_sinal else None
        ),
        "codigoSugerido": (
            melhor["codigo"] if tem_sinal else None
        ),
        "opcoes": opcoes,
        "campoVazio": not tem_sinal,
        "confianca": confianca,
        "revisaoNecessaria": (
            not marcada or confianca < 0.70
        ),
        "motivoRevisao": (
            None
            if marcada and confianca >= 0.70
            else (
                "A diferença entre as marcações das caixas "
                "não foi suficiente para confirmar a opção."
            )
        ),
        "metodo": "deteccao-marcacao-caixa",
    }


def reconhecer_grupo_caixas(
    campo: np.ndarray,
    nome_campo: str,
) -> dict:
    """Interface compartilhada para campos de opções marcadas."""
    return _reconhecer_grupo_caixas(
        campo,
        nome_campo,
    )


def _previsualizar_grupo_caixas(
    campo: np.ndarray,
    nome_campo: str,
) -> np.ndarray:
    visualizacao = campo.copy()
    resultado = _reconhecer_grupo_caixas(
        campo,
        nome_campo,
    )
    opcoes = resultado["opcoes"]
    codigo_confirmado = resultado["codigo"]
    codigo_sugerido = resultado["codigoSugerido"]

    for opcao in opcoes:
        caixa = opcao["caixa"]
        x = caixa["x"]
        y = caixa["y"]
        caixa_largura = caixa["largura"]
        caixa_altura = caixa["altura"]
        if (
            codigo_confirmado is not None
            and opcao["codigo"] == codigo_confirmado
        ):
            cor = (0, 180, 0)
        elif (
            codigo_confirmado is None
            and opcao["codigo"] == codigo_sugerido
        ):
            cor = (0, 0, 220)
        else:
            cor = (0, 140, 255)
        cv2.rectangle(
            visualizacao,
            (x, y),
            (x + caixa_largura, y + caixa_altura),
            cor,
            2,
        )
        cv2.putText(
            visualizacao,
            f"{opcao['codigo']}:{opcao['pontuacao']:.2f}",
            (x, min(visualizacao.shape[0] - 3, y + caixa_altura + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            cor,
            1,
            cv2.LINE_AA,
        )

    if resultado["revisaoNecessaria"]:
        cv2.putText(
            visualizacao,
            "REVISAR",
            (
                max(3, visualizacao.shape[1] - 85),
                15,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 220),
            1,
            cv2.LINE_AA,
        )

    return visualizacao


def _reconhecer_data(
    campo: np.ndarray | None = None,
    *,
    campo_processado: np.ndarray | None = None,
) -> dict:
    if (
        campo is not None
        and not _tem_tinta_colorida_numerica(campo)
    ):
        return {
            "valor": None,
            "valorSugerido": None,
            "campoVazio": True,
            "confianca": None,
            "revisaoNecessaria": False,
            "motivoRevisao": None,
            "metodo": "cnn-mnist-local",
        }

    resultado, _ = reconhecer_data_obito_cnn(
        campo_data=campo,
        campo_processado=campo_processado,
    )
    confianca = resultado.get(
        "confiancaCombinadaData",
        resultado.get(
            "confiancaMediaPredicaoDireta",
            0.0,
        ),
    )
    revisao = (
        not resultado.get("dataValida", False)
        or resultado.get(
            "ajustePorRegrasDeData",
            False,
        )
        or confianca < 0.75
    )
    data_formatada = resultado.get(
        "dataFormatada"
    )
    quantidade_ajustes = len(
        resultado.get("posicoesAjustadas", [])
    )

    if not resultado.get("dataValida", False):
        motivo_revisao = (
            "A leitura numérica não formou uma data de calendário "
            "válida. Confira os oito algarismos no documento."
        )
    elif quantidade_ajustes:
        motivo_revisao = (
            "A data sugerida exigiu a troca de "
            f"{quantidade_ajustes} algarismo(s) pelas regras de "
            "calendário. Compare a sugestão com o documento."
        )
    elif confianca < 0.75:
        motivo_revisao = (
            "A data é válida, mas a confiança dos algarismos ficou "
            "abaixo do limite de 75%."
        )
    else:
        motivo_revisao = None

    return {
        "valor": (
            None if revisao else data_formatada
        ),
        "valorSugerido": data_formatada,
        "campoVazio": False,
        "confianca": confianca,
        "revisaoNecessaria": revisao,
        "motivoRevisao": motivo_revisao,
        "metodo": "cnn-mnist-local",
        "detalhes": resultado,
    }


def _reconhecer_data_nascimento(
    campo: np.ndarray,
) -> dict:
    """Lê a data, mas exige revisão enquanto o benchmark não a aprovar."""
    if not _tem_tinta_colorida_numerica(campo):
        return {
            "valor": None,
            "valorSugerido": None,
            "campoVazio": True,
            "confianca": None,
            "revisaoNecessaria": False,
            "motivoRevisao": None,
            "metodo": "cnn-mnist-local",
        }

    resultados = [
        _reconhecer_data(
            campo_processado=_preprocessar_data_nascimento(campo)
        ),
        _reconhecer_data(
            campo_processado=_preprocessar_data_nascimento(
                campo,
                proporcao_y_inicio=0.10,
                proporcao_y_fim=0.50,
                saturacao_minima=45,
            )
        ),
    ]
    resultados_validos = [
        candidato
        for candidato in resultados
        if candidato.get("valorSugerido")
    ]
    resultado = max(
        resultados_validos or resultados,
        key=lambda candidato: candidato.get("confianca") or 0.0,
    )
    sugestao = resultado.get("valorSugerido")
    resultado["valor"] = None
    resultado["revisaoNecessaria"] = True
    resultado["motivoRevisao"] = (
        "A data de nascimento permanece como sugestão porque o "
        "classificador numérico ainda não atingiu o critério de "
        "validação para diferentes estilos de escrita."
    )
    resultado["valorSugerido"] = sugestao
    return resultado


def reconhecer_data_nascimento(
    campo: np.ndarray,
) -> dict:
    """Interface compartilhada para a data de nascimento."""
    return _reconhecer_data_nascimento(campo)


def reconhecer_data_obito(
    campo: np.ndarray,
) -> dict:
    """Interface compartilhada para a data do óbito."""
    return _reconhecer_data(campo)


def _tem_tinta_colorida_numerica(
    campo: np.ndarray,
    minimo_pixels: int = 40,
) -> bool:
    """Ignora a grade preta e confirma escrita azul ou vermelha."""
    altura, largura = campo.shape[:2]
    interior = campo[
        int(altura * 0.25):max(int(altura * 0.25) + 1, int(altura * 0.97)),
        int(largura * 0.01):max(int(largura * 0.01) + 1, int(largura * 0.99)),
    ]

    if interior.size == 0:
        return False

    cinza = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY)
    azul, verde, vermelho = cv2.split(interior.astype(np.int16))
    tinta_azul = (
        (azul - verde >= 18)
        & (azul - vermelho >= 18)
    )
    tinta_vermelha = (
        (vermelho - verde >= 18)
        & (vermelho - azul >= 18)
    )
    mascara = (tinta_azul | tinta_vermelha) & (cinza <= 235)
    minimo = max(
        minimo_pixels,
        int(interior.shape[0] * interior.shape[1] * 0.001),
    )
    return int(np.count_nonzero(mascara)) >= minimo


def _reconhecer_hora(campo: np.ndarray) -> dict:
    if not _tem_tinta_colorida_numerica(campo):
        return {
            "valor": None,
            "valorSugerido": None,
            "campoVazio": True,
            "confianca": None,
            "revisaoNecessaria": False,
            "motivoRevisao": None,
            "metodo": "cnn-mnist-local",
            "detalhes": {
                "horaValida": False,
                "motivo": "Campo sem tinta manuscrita detectável.",
            },
        }

    resultado, _ = reconhecer_hora_cnn(
        campo_hora=campo
    )
    hora_formatada = resultado.get("horaFormatada")
    revisao = resultado.get(
        "revisaoNecessaria",
        True,
    )

    if not resultado.get("horaValida", False):
        motivo_revisao = (
            "Os algarismos não formaram uma hora válida entre "
            "00:00 e 23:59. Confira o campo no documento."
        )
    elif resultado.get("ajustePorRegrasDeHora", False):
        motivo_revisao = (
            "A hora sugerida foi ajustada por regras de horário; "
            "confirme os algarismos no documento."
        )
    elif revisao:
        motivo_revisao = (
            "A hora com minutos permanece como sugestão até ser "
            "aprovada com diferentes estilos de escrita."
        )
    else:
        motivo_revisao = None

    return {
        "valor": None if revisao else hora_formatada,
        "valorSugerido": hora_formatada,
        "campoVazio": False,
        "confianca": resultado.get(
            "confiancaCombinada",
            0.0,
        ),
        "revisaoNecessaria": revisao,
        "motivoRevisao": motivo_revisao,
        "metodo": "cnn-mnist-local",
        "detalhes": resultado,
    }


def _reconhecer_cartao_sus(
    campo: np.ndarray,
) -> dict:
    if not _tem_tinta_colorida_numerica(
        campo,
        minimo_pixels=80,
    ):
        return {
            "valor": None,
            "valorSugerido": None,
            "campoVazio": True,
            "confianca": None,
            "revisaoNecessaria": False,
            "motivoRevisao": None,
            "metodo": "cnn-mnist-local",
        }

    resultado, _ = reconhecer_cartao_sus_cnn(
        campo_cartao_sus=campo
    )
    numero_reconhecido = resultado.get(
        "numeroReconhecido"
    )
    revisao = resultado.get(
        "revisaoNecessaria",
        True,
    )
    motivos = []

    if not resultado.get("cnsValido", False):
        motivos.append(
            "o número não passou na validação matemática do CNS"
        )

    posicoes_baixa_confianca = resultado.get(
        "posicoesBaixaConfianca",
        [],
    )

    if posicoes_baixa_confianca:
        motivos.append(
            "há baixa confiança nas posições "
            + ", ".join(
                str(posicao)
                for posicao in posicoes_baixa_confianca
            )
        )

    motivo_revisao = None

    if revisao:
        motivo_revisao = (
            "O Cartão SUS foi mantido apenas como sugestão porque "
            + "; ".join(motivos or ["a leitura não foi confirmada"])
            + "."
        )

    return {
        # Um CNS matematicamente válido ainda pode resultar de uma
        # combinação incorreta de dígitos. Se qualquer posição tiver
        # baixa confiança, o número fica somente como sugestão.
        "valor": (
            None
            if revisao
            else numero_reconhecido
        ),
        "valorSugerido": numero_reconhecido,
        "campoVazio": False,
        "confianca": resultado.get(
            "confiancaMedia",
            0.0,
        ),
        "revisaoNecessaria": revisao,
        "motivoRevisao": motivo_revisao,
        "metodo": "cnn-mnist-local",
        "detalhes": resultado,
    }


def _reconhecer_naturalidade(
    campo: np.ndarray,
) -> dict:
    candidatos, _ = (
        reconhecer_candidatos_naturalidade(
            campo_naturalidade=campo
        )
    )
    sugestoes = sugerir_municipios(
        candidatos,
        limite=5,
    )
    melhor = sugestoes[0] if sugestoes else None
    similaridade = (
        melhor["similaridade"]
        if melhor is not None
        else 0.0
    )

    valor_sugerido = None

    if melhor is not None:
        valor_sugerido = {
            "municipio": melhor["municipio"],
            "uf": melhor["uf"],
            "codigoIbge": melhor["codigoIbge"],
        }

    revisao = (
        valor_sugerido is None
        or similaridade < 0.78
    )

    return {
        # A base IBGE fornece uma aproximação, não uma confirmação.
        # Abaixo do limite ela permanece visível, mas não é assumida
        # como o dado extraído do documento.
        "valor": (
            None
            if revisao
            else valor_sugerido
        ),
        "valorSugerido": valor_sugerido,
        "textoReconhecido": (
            candidatos[0]
            if candidatos
            else None
        ),
        "candidatosHtr": candidatos,
        "sugestoesMunicipio": sugestoes,
        "confianca": similaridade,
        "revisaoNecessaria": revisao,
        "motivoRevisao": (
            "A correspondência com a base de municípios "
            "ficou abaixo do limite de confiança."
            if revisao
            else None
        ),
        "metodo": (
            "microsoft/trocr-base-handwritten"
            "+base-ibge"
        ),
    }


def _reconhecer_nome(
    campo: np.ndarray,
    descricao: str = "nome",
) -> dict:
    texto, _ = reconhecer_nome_manuscrito(
        campo_nome=campo,
        proporcao_y_fim=0.68,
        proporcao_saida_y_fim=0.70,
    )

    return {
        # O TrOCR usado nesta etapa não possui confiança calibrada
        # para a escrita brasileira. O texto permanece disponível,
        # mas precisa de confirmação humana antes de virar dado.
        "valor": None,
        "valorSugerido": texto or None,
        "textoReconhecido": texto or None,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "O modelo HTR ainda não fornece confiança "
            f"calibrada para {descricao}."
        ),
        "metodo": "microsoft/trocr-base-handwritten",
    }


def _preprocessar_nome_bloco_i(
    campo: np.ndarray,
) -> np.ndarray:
    processada = preprocessar_nome_para_htr(
        campo,
        proporcao_y_fim=0.68,
    )
    altura = processada.shape[0]
    processada = processada[
        :max(1, int(altura * 0.70)),
        :,
    ]

    return limpar_bordas_htr(processada)


def _preprocessar_ocupacao_habitual(
    campo: np.ndarray,
) -> np.ndarray:
    # O texto da ocupação ocupa a parte esquerda. A faixa direita é
    # reservada ao código CBO e não deve ser enviada ao modelo HTR.
    processada = preprocessar_nome_para_htr(
        campo,
        proporcao_y_inicio=0.20,
        proporcao_y_fim=0.98,
        proporcao_x_inicio=0.01,
        proporcao_x_fim=0.71,
        saturacao_minima=45,
    )

    return limpar_bordas_htr(processada)


def _reconhecer_ocupacao_habitual(
    campo: np.ndarray,
) -> dict:
    processada = _preprocessar_ocupacao_habitual(
        campo
    )
    altura, largura_campo = campo.shape[:2]
    area_cinza = campo[
        :max(1, int(altura * 0.78)),
        :max(1, int(largura_campo * 0.71)),
    ]
    cinza = cv2.cvtColor(
        area_cinza,
        cv2.COLOR_BGR2GRAY,
    )
    cinza = cv2.GaussianBlur(
        cinza,
        (3, 3),
        0,
    )
    mascara_cinza = cv2.threshold(
        cinza,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]
    largura_cinza = mascara_cinza.shape[1]
    nucleo_linha = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(25, int(largura_cinza * 0.12)), 1),
    )
    linhas_cinza = cv2.morphologyEx(
        mascara_cinza,
        cv2.MORPH_OPEN,
        nucleo_linha,
    )
    mascara_cinza = cv2.subtract(
        mascara_cinza,
        linhas_cinza,
    )
    processada_cinza = limpar_bordas_htr(
        cv2.bitwise_not(mascara_cinza)
    )
    quantidade_tinta = int(
        np.count_nonzero(processada < 200)
    )

    if max(
        quantidade_tinta,
        int(np.count_nonzero(processada_cinza < 200)),
    ) < 25:
        return {
            "valor": None,
            "valorSugerido": None,
            "textoReconhecido": None,
            "confianca": None,
            "revisaoNecessaria": True,
            "motivoRevisao": (
                "Não foi detectada escrita suficiente no campo "
                "Ocupação habitual."
            ),
            "metodo": "microsoft/trocr-base-handwritten",
        }

    vocabulario = listar_rotulos_ocupacoes()
    candidatos_vocabulario = []

    for variante in (
        processada,
        processada_cinza,
    ):
        for candidato in reconhecer_texto_com_vocabulario(
            variante,
            vocabulario,
            quantidade_candidatos=3,
        ):
            if candidato not in candidatos_vocabulario:
                candidatos_vocabulario.append(candidato)

    candidatos_tesseract = []

    for psm in (7, 8, 13):
        texto_ocr = pytesseract.image_to_string(
            processada,
            lang="por",
            config=f"--oem 3 --psm {psm}",
        )
        texto_ocr = " ".join(
            texto_ocr.split()
        ).strip(
            " |()[]{}.,;:_-/\\"
        )
        quantidade_letras = sum(
            caractere.isalpha()
            for caractere in texto_ocr
        )

        if (
            quantidade_letras >= 3
            and texto_ocr not in candidatos_tesseract
        ):
            candidatos_tesseract.append(texto_ocr)

    candidatos_livres = [
        {
            "texto": candidato,
            "metodo": "tesseract-por",
        }
        for candidato in candidatos_tesseract
    ]

    candidatos = []

    for texto in candidatos_vocabulario:
        ocupacao = obter_ocupacao_por_texto(texto)

        candidatos.append(
            {
                **(
                    ocupacao
                    if ocupacao is not None
                    else {
                        "texto": texto,
                        "codigoCbo": None,
                        "origem": "vocabulario-restrito",
                    }
                ),
                "metodo": "trocr-restrito-cbo",
            }
        )

    candidatos.extend(candidatos_livres)
    altura_campo, largura_campo = campo.shape[:2]
    area_codigo = campo[
        int(altura_campo * 0.25):int(altura_campo * 0.98),
        int(largura_campo * 0.72):int(largura_campo * 0.995),
    ]
    hsv_codigo = cv2.cvtColor(
        area_codigo,
        cv2.COLOR_BGR2HSV,
    )
    mascara_codigo = cv2.inRange(
        hsv_codigo,
        (0, 20, 0),
        (179, 255, 245),
    )
    entrada_codigo = cv2.bitwise_not(
        mascara_codigo
    )
    leitura_codigo = None

    if np.count_nonzero(mascara_codigo) >= 25:
        try:
            predicoes_codigo = (
                classificar_digitos_por_componentes(
                    entrada_codigo,
                    quantidade_esperada=6,
                )
            )
            codigos_validos = listar_codigos_cbo()
            melhor_codigo = None
            melhor_pontuacao = float("-inf")

            for combinacao in product(
                *[
                    item["alternativas"]
                    for item in predicoes_codigo
                ]
            ):
                codigo = "".join(
                    item["digito"]
                    for item in combinacao
                )

                if codigo not in codigos_validos:
                    continue

                pontuacao = sum(
                    log(max(item["confianca"], 1e-12))
                    for item in combinacao
                )

                if pontuacao > melhor_pontuacao:
                    melhor_pontuacao = pontuacao
                    melhor_codigo = {
                        "codigo": codigo,
                        "confianca": round(
                            exp(pontuacao / 6),
                            4,
                        ),
                    }

            leitura_codigo = {
                "predicoes": predicoes_codigo,
                "codigoPredicaoDireta": "".join(
                    item["digito"]
                    for item in predicoes_codigo
                ),
                "codigoSugerido": (
                    melhor_codigo["codigo"]
                    if melhor_codigo
                    else None
                ),
                "confianca": (
                    melhor_codigo["confianca"]
                    if melhor_codigo
                    else 0.0
                ),
            }
        except ValueError:
            leitura_codigo = None

    codigo_validado_pelos_digitos = (
        leitura_codigo.get("codigoSugerido")
        if leitura_codigo
        else None
    )
    codigo_predicao_direta = (
        leitura_codigo.get("codigoPredicaoDireta")
        if leitura_codigo
        else None
    )
    melhor_candidato = next(
        (
            candidato
            for candidato in candidatos
            if candidato.get("codigoCbo")
        ),
        None,
    )
    texto_reconhecido = (
        melhor_candidato["texto"]
        if melhor_candidato
        else (
            candidatos[0]["texto"]
            if candidatos
            else None
        )
    )
    codigo_sugerido = (
        melhor_candidato.get("codigoCbo")
        if melhor_candidato
        else codigo_validado_pelos_digitos
    )
    conflito_codigo = bool(
        codigo_predicao_direta
        and codigo_sugerido
        and codigo_predicao_direta != codigo_sugerido
    )

    if leitura_codigo is not None:
        leitura_codigo["codigoPredicaoDiretaValido"] = bool(
            codigo_predicao_direta
            and codigo_predicao_direta in listar_codigos_cbo()
        )

    return {
        # Ocupações possuem grande variedade de grafias. Sem uma base
        # CBO para validar a leitura, o HTR produz somente uma sugestão.
        "valor": None,
        "valorSugerido": texto_reconhecido,
        "textoReconhecido": texto_reconhecido,
        "candidatos": candidatos,
        "codigoCboSugerido": codigo_sugerido,
        "codigoCboPredicaoDireta": codigo_predicao_direta,
        "codigoCboValidadoPelosDigitos": (
            codigo_validado_pelos_digitos
        ),
        "conflitoCodigoCbo": conflito_codigo,
        "leituraCodigoCbo": leitura_codigo,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "O texto da ocupação e o código CBO manuscrito não "
            "coincidem; confirme ambos antes de armazenar."
            if conflito_codigo
            else (
                "A ocupação manuscrita e o código CBO devem ser "
                "confirmados antes de serem armazenados."
            )
        ),
        "metodo": "trocr-restrito-cbo+tesseract-por",
    }


def _preprocessar_data_nascimento(
    campo: np.ndarray,
    proporcao_y_inicio: float = 0.18,
    proporcao_y_fim: float = 0.64,
    saturacao_minima: int = 15,
) -> np.ndarray:
    altura = campo.shape[0]
    # O mapa mantém uma pequena sobreposição com Escolaridade para não
    # cortar algarismos descendentes. Nesta etapa usamos somente a faixa
    # entre o rótulo da data e o início efetivo do campo seguinte.
    interior = campo[
        int(altura * proporcao_y_inicio):max(
            int(altura * proporcao_y_inicio) + 1,
            int(altura * proporcao_y_fim),
        ),
        :,
    ]

    hsv = cv2.cvtColor(interior, cv2.COLOR_BGR2HSV)
    mascara_cor_evidencia = cv2.inRange(
        hsv,
        np.array([0, 45, 0], dtype=np.uint8),
        np.array([179, 255, 245], dtype=np.uint8),
    )
    cinza = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY)
    tinta_colorida = int(
        np.count_nonzero(
            (mascara_cor_evidencia > 0) & (cinza < 190)
        )
    )
    # Prefere a cor quando há tinta suficiente; em fichas preenchidas com
    # caneta preta, a função volta automaticamente à estratégia em cinza.
    usar_cor = tinta_colorida >= max(30, int(interior.size / 3 * 0.005))
    if usar_cor:
        # Depois de confirmar que existe tinta colorida, usa um limite de
        # saturação mais tolerante para recuperar partes escuras do mesmo
        # traço que o scanner deixou quase cinza.
        mascara = cv2.inRange(
            hsv,
            np.array([0, saturacao_minima, 0], dtype=np.uint8),
            np.array([179, 255, 245], dtype=np.uint8),
        )
        quantidade, rotulos, estatisticas, _ = (
            cv2.connectedComponentsWithStats(
                mascara,
                connectivity=8,
            )
        )
        limpa = np.zeros_like(mascara)

        for indice in range(1, quantidade):
            area = estatisticas[indice, cv2.CC_STAT_AREA]
            altura_componente = estatisticas[
                indice,
                cv2.CC_STAT_HEIGHT,
            ]

            if area >= 6 and altura_componente >= interior.shape[0] * 0.30:
                limpa[rotulos == indice] = 255
    else:
        limpa = _extrair_mascara_tinta_numerica(
            interior,
            area_minima=6,
            reforcar_tracos=False,
            usar_cor=False,
        )
    limpa = _remover_divisorias_laterais(
        limpa,
        largura_maxima=6,
    )

    return cv2.bitwise_not(limpa)


def _preprocessar_idade(
    campo: np.ndarray,
) -> np.ndarray:
    altura, largura = campo.shape[:2]
    interior = campo[
        int(altura * 0.10):int(altura * 0.74),
        int(largura * 0.03):int(largura * 0.24),
    ]

    if interior.size == 0:
        raise ValueError(
            "A área de anos completos está vazia."
        )

    limpa = _extrair_mascara_tinta_numerica(
        interior,
        area_minima=6,
        reforcar_tracos=False,
    )
    limpa = _remover_divisorias_laterais(
        limpa,
        largura_maxima=6,
    )

    return cv2.bitwise_not(limpa)


def _selecionar_idade_plausivel(
    predicoes: list[dict],
) -> dict | None:
    melhor = None
    melhor_pontuacao = float("-inf")

    for combinacao in product(
        *[
            predicao["alternativas"]
            for predicao in predicoes
        ]
    ):
        digitos = "".join(
            alternativa["digito"]
            for alternativa in combinacao
        )
        idade = int(digitos)

        if not 0 <= idade <= 130:
            continue

        pontuacao = sum(
            log(max(item["confianca"], 1e-12))
            for item in combinacao
        )

        if pontuacao > melhor_pontuacao:
            melhor_pontuacao = pontuacao
            melhor = {
                "digitos": digitos,
                "idade": idade,
                "confianca": round(
                    exp(
                        pontuacao
                        / len(combinacao)
                    ),
                    4,
                ),
                "escolhas": list(combinacao),
            }

    return melhor


def _reconhecer_idade(campo: np.ndarray) -> dict:
    if not _tem_tinta_colorida_numerica(
        campo,
        minimo_pixels=25,
    ):
        return {
            "valor": None,
            "valorSugerido": None,
            "campoVazio": True,
            "unidade": "anos",
            "confianca": None,
            "revisaoNecessaria": False,
            "motivoRevisao": None,
            "metodo": "cnn-mnist-local",
        }

    processada = _preprocessar_idade(campo)
    predicoes = None
    quantidade_detectada = None

    for quantidade in (3, 2, 1):
        try:
            predicoes = (
                classificar_digitos_por_componentes(
                    processada,
                    quantidade_esperada=quantidade,
                )
            )
            quantidade_detectada = quantidade
            break
        except ValueError:
            continue

    if not predicoes:
        raise ValueError(
            "Nenhum número foi encontrado no campo Idade."
        )

    # Um oito manuscrito fechado possui duas regiões internas. Esse sinal
    # geométrico é independente do estilo da escrita e corrige casos em que
    # o classificador MNIST confunde o algarismo com zero. A regra permanece
    # restrita ao campo Idade e a validação posterior pelas datas continua
    # responsável por decidir se o valor pode ser aceito automaticamente.
    for predicao in predicoes:
        if predicao.get("furos", 0) < 2:
            continue

        alternativas = [
            alternativa
            for alternativa in predicao["alternativas"]
            if alternativa["digito"] != "8"
        ]
        alternativas.insert(
            0,
            {
                "digito": "8",
                "confianca": 0.80,
                "origem": "estrutura-do-traco",
            },
        )
        predicao["alternativas"] = alternativas[:3]
        predicao["digito"] = "8"
        predicao["confianca"] = 0.80
        predicao["ajusteEstrutural"] = True

    digitos_diretos = "".join(
        item["digito"]
        for item in predicoes
    )
    melhor = _selecionar_idade_plausivel(
        predicoes
    )

    if melhor is None:
        return {
            "valor": None,
            "valorSugerido": digitos_diretos,
            "unidade": "anos",
            "confianca": 0.0,
            "revisaoNecessaria": True,
            "motivoRevisao": (
                "A leitura não resultou em uma idade "
                "entre 0 e 130 anos."
            ),
            "metodo": "cnn-mnist-local",
            "detalhes": {
                "predicoes": predicoes,
                "quantidadeDigitos": quantidade_detectada,
            },
        }

    ajustada = (
        melhor["digitos"] != digitos_diretos
    )
    confianca = melhor["confianca"]
    revisao = ajustada or confianca < 0.75

    return {
        "valor": (
            None if revisao else melhor["idade"]
        ),
        "valorSugerido": melhor["idade"],
        "campoVazio": False,
        "unidade": "anos",
        "confianca": confianca,
        "revisaoNecessaria": revisao,
        "motivoRevisao": (
            "A idade foi ajustada ou possui baixa confiança."
            if revisao
            else None
        ),
        "metodo": "cnn-mnist-local",
        "detalhes": {
            "predicoes": predicoes,
            "digitosPredicaoDireta": digitos_diretos,
            "digitosReconhecidos": melhor["digitos"],
            "quantidadeDigitos": quantidade_detectada,
            "ajustePorRegraDeIdade": ajustada,
        },
    }


def reconhecer_idade(campo: np.ndarray) -> dict:
    """Interface compartilhada para a idade em anos completos."""
    return _reconhecer_idade(campo)


def _executar_processador(
    campo: str,
    processador: Callable[[], dict],
) -> dict:
    try:
        return processador()
    except Exception as exception:
        return {
            "valor": None,
            "erro": str(exception),
            "revisaoNecessaria": True,
            "metodo": "falhou",
            "campo": campo,
        }


def _validar_idade_com_datas(
    campos: dict[str, dict],
) -> None:
    resultado_idade = campos.get("idade", {})

    if "erro" in resultado_idade:
        return

    resultado_nascimento = campos.get(
        "dataNascimento",
        {},
    )
    resultado_obito = campos.get(
        "dataObito",
        {},
    )
    data_nascimento = (
        resultado_nascimento.get("valor")
        or resultado_nascimento.get("valorSugerido")
    )
    data_obito = (
        resultado_obito.get("valor")
        or resultado_obito.get("valorSugerido")
    )
    idade_sugerida = resultado_idade.get(
        "valorSugerido"
    )

    if not data_nascimento or not data_obito:
        resultado_idade["valor"] = None
        resultado_idade["revisaoNecessaria"] = True
        resultado_idade["motivoRevisao"] = (
            "Não foi possível conferir a idade porque uma "
            "das datas não foi reconhecida com segurança."
        )
        resultado_idade["validacaoComDatas"] = False
        return

    try:
        nascimento = datetime.strptime(
            data_nascimento,
            "%d/%m/%Y",
        )
        obito = datetime.strptime(
            data_obito,
            "%d/%m/%Y",
        )
    except ValueError:
        resultado_idade["valor"] = None
        resultado_idade["revisaoNecessaria"] = True
        resultado_idade["validacaoComDatas"] = False
        return

    if nascimento > obito:
        resultado_nascimento = campos.get(
            "dataNascimento",
            {},
        )
        resultado_nascimento["valorSugerido"] = (
            data_nascimento
        )
        resultado_nascimento["valor"] = None
        resultado_nascimento["revisaoNecessaria"] = True
        resultado_nascimento["motivoRevisao"] = (
            "A data de nascimento ficou posterior à "
            "data do óbito."
        )
        resultado_idade["valor"] = None
        resultado_idade["revisaoNecessaria"] = True
        resultado_idade["motivoRevisao"] = (
            "A data de nascimento ficou posterior à data "
            "do óbito."
        )
        resultado_idade["validacaoComDatas"] = False
        return

    idade_calculada = (
        obito.year
        - nascimento.year
        - (
            (obito.month, obito.day)
            < (nascimento.month, nascimento.day)
        )
    )
    resultado_idade["idadeCalculadaPelasDatas"] = (
        idade_calculada
    )
    confere = idade_sugerida == idade_calculada
    resultado_idade["validacaoComDatas"] = confere

    if not confere:
        resultado_idade["idadeSugeridaOriginal"] = (
            idade_sugerida
        )
        resultado_idade["valorSugerido"] = (
            idade_calculada
        )
        resultado_idade["valor"] = None
        resultado_idade["revisaoNecessaria"] = True
        resultado_idade["motivoRevisao"] = (
            "A idade lida não coincide com as datas. Foi sugerida "
            "a idade calculada; confirme os três campos no documento."
        )
        resultado_nascimento["valorSugerido"] = (
            data_nascimento
        )
        resultado_nascimento["valor"] = None
        resultado_nascimento["revisaoNecessaria"] = True
        resultado_nascimento["motivoRevisao"] = (
            "A data de nascimento e a idade lida "
            "não são coerentes entre si."
        )
        resultado_nascimento[
            "validacaoComIdade"
        ] = False


def _validar_tipo_obito_com_idade(
    campos: dict[str, dict],
) -> None:
    """Impede confirmação automática de fetal em uma idade adulta."""
    resultado_tipo = campos.get("tipoObito", {})
    resultado_idade = campos.get("idade", {})
    tipo_obito = (
        resultado_tipo.get("valor")
        or resultado_tipo.get("valorSugerido")
    )
    idade = (
        resultado_idade.get("valor")
        or resultado_idade.get("valorSugerido")
    )

    if not (
        tipo_obito == "fetal"
        and isinstance(idade, (int, float))
        and not isinstance(idade, bool)
        and idade >= 1
    ):
        return

    resultado_tipo["valor"] = None
    resultado_tipo["valorSugerido"] = "fetal"
    resultado_tipo["revisaoNecessaria"] = True
    resultado_tipo["conflitoComIdade"] = True
    resultado_tipo["motivoRevisao"] = (
        "O tipo de óbito fetal conflita com a idade reconhecida de "
        f"{int(idade)} ano(s). Confirme os dois campos no documento."
    )


def gerar_previsualizacao_entrada_campo(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    recorte = recortar_campo_imagem_alinhada(
        imagem,
        metadados["tipoFormulario"],
        campo,
    )[0]
    processadores = {
        "dataObito": lambda: preprocessar_data_obito(
            recorte,
            reforcar_tracos=False,
        ),
        "horaObito": lambda: preprocessar_hora(
            recorte,
            reforcar_tracos=False,
        ),
        "cartaoSus": lambda: preprocessar_cartao_sus(
            recorte,
            reforcar_tracos=False,
        ),
        "naturalidade": lambda: limpar_bordas_htr(
            preprocessar_naturalidade(recorte)
        ),
        "nomeFalecido": lambda: (
            _preprocessar_nome_bloco_i(recorte)
        ),
        "nomePai": lambda: (
            _preprocessar_nome_bloco_i(recorte)
        ),
        "nomeMae": lambda: (
            _preprocessar_nome_bloco_i(recorte)
        ),
        "dataNascimento": lambda: (
            _preprocessar_data_nascimento(recorte)
        ),
        "idade": lambda: _preprocessar_idade(
            recorte
        ),
        "sexo": lambda: _previsualizar_grupo_caixas(
            recorte,
            "sexo",
        ),
        "racaCor": lambda: _previsualizar_grupo_caixas(
            recorte,
            "racaCor",
        ),
        "situacaoConjugal": lambda: (
            _previsualizar_grupo_caixas(
                recorte,
                "situacaoConjugal",
            )
        ),
        "escolaridade": lambda: (
            _previsualizar_grupo_caixas(
                recorte,
                "escolaridade",
            )
        ),
        "ocupacaoHabitual": lambda: (
            _preprocessar_ocupacao_habitual(recorte)
        ),
    }

    if campo not in processadores:
        raise ValueError(
            "A pré-visualização processada está disponível "
            "para dataObito, horaObito, cartaoSus, "
            "naturalidade, nomeFalecido, nomePai, nomeMae, "
            "dataNascimento, idade, sexo, racaCor e "
            "situacaoConjugal, escolaridade e "
            "ocupacaoHabitual."
        )

    processada = processadores[campo]()
    sucesso, codificada = cv2.imencode(
        ".jpg",
        processada,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            f"Não foi possível visualizar a entrada de '{campo}'."
        )

    return (
        codificada.tobytes(),
        metadados,
    )


def extrair_campo_marcacao_bloco_i(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    if campo not in CONFIGURACOES_CAIXAS:
        disponiveis = ", ".join(
            CONFIGURACOES_CAIXAS
        )
        raise ValueError(
            f"Campo de marcação '{campo}' não configurado. "
            f"Disponíveis: {disponiveis}."
        )

    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    recorte = recortar_campo_imagem_alinhada(
        imagem,
        metadados["tipoFormulario"],
        campo,
    )[0]

    return {
        "campo": campo,
        "tipoFormulario": metadados["tipoFormulario"],
        "resultado": _reconhecer_grupo_caixas(
            recorte,
            campo,
        ),
    }


def extrair_resultado_campo_bloco_i(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    if campo in CONFIGURACOES_CAIXAS:
        return extrair_campo_marcacao_bloco_i(
            conteudo,
            tipo_arquivo,
            campo,
        )

    processadores = {
        "ocupacaoHabitual": _reconhecer_ocupacao_habitual,
    }

    if campo not in processadores:
        disponiveis = sorted(
            [
                *CONFIGURACOES_CAIXAS,
                *processadores,
            ]
        )
        raise ValueError(
            f"Resultado individual do campo '{campo}' não "
            "configurado. Disponíveis: "
            f"{', '.join(disponiveis)}."
        )

    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    recorte = recortar_campo_imagem_alinhada(
        imagem,
        metadados["tipoFormulario"],
        campo,
    )[0]

    return {
        "campo": campo,
        "tipoFormulario": metadados["tipoFormulario"],
        "resultado": processadores[campo](recorte),
    }


def extrair_bloco_i_imagem(
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    tipo_formulario = metadados[
        "tipoFormulario"
    ]
    recortes = _recortar_campos(
        imagem,
        tipo_formulario,
    )
    processadores = {
        "tipoObito": lambda: _reconhecer_tipo_obito(
            recortes["tipoObito"]
        ),
        "dataObito": lambda: _reconhecer_data(
            recortes["dataObito"]
        ),
        "horaObito": lambda: _reconhecer_hora(
            recortes["horaObito"]
        ),
        "cartaoSus": lambda: _reconhecer_cartao_sus(
            recortes["cartaoSus"]
        ),
        "naturalidade": lambda: _reconhecer_naturalidade(
            recortes["naturalidade"]
        ),
        "nomeFalecido": lambda: _reconhecer_nome(
            recortes["nomeFalecido"],
            "o nome do falecido",
        ),
        "nomePai": lambda: _reconhecer_nome(
            recortes["nomePai"],
            "o nome do pai",
        ),
        "nomeMae": lambda: _reconhecer_nome(
            recortes["nomeMae"],
            "o nome da mãe",
        ),
        "dataNascimento": lambda: _reconhecer_data_nascimento(
            recortes["dataNascimento"]
        ),
        "idade": lambda: _reconhecer_idade(
            recortes["idade"]
        ),
        "sexo": lambda: _reconhecer_grupo_caixas(
            recortes["sexo"],
            "sexo",
        ),
        "racaCor": lambda: _reconhecer_grupo_caixas(
            recortes["racaCor"],
            "racaCor",
        ),
        "situacaoConjugal": lambda: (
            _reconhecer_grupo_caixas(
                recortes["situacaoConjugal"],
                "situacaoConjugal",
            )
        ),
        "escolaridade": lambda: _reconhecer_grupo_caixas(
            recortes["escolaridade"],
            "escolaridade",
        ),
        "ocupacaoHabitual": lambda: (
            _reconhecer_ocupacao_habitual(
                recortes["ocupacaoHabitual"]
            )
        ),
    }
    campos = {
        campo: _executar_processador(
            campo,
            processadores[campo],
        )
        for campo in CAMPOS_INICIAIS
    }
    _validar_idade_com_datas(campos)
    _validar_tipo_obito_com_idade(campos)
    campos_com_erro = [
        campo
        for campo, resultado in campos.items()
        if "erro" in resultado
    ]
    campos_para_revisao = [
        campo
        for campo, resultado in campos.items()
        if resultado.get(
            "revisaoNecessaria",
            False,
        )
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-i-v6",
        "alinhamento": {
            "metodo": metadados[
                "metodoAlinhamento"
            ],
            "perspectivaCorrigida": metadados[
                "perspectivaCorrigida"
            ],
            "tamanhoCanonico": {
                "largura": metadados[
                    "larguraCanonica"
                ],
                "altura": metadados[
                    "alturaCanonica"
                ],
            },
        },
        "campos": campos,
        "camposComErro": campos_com_erro,
        "camposParaRevisao": campos_para_revisao,
        "revisaoNecessaria": bool(
            campos_para_revisao
        ),
    }


def extrair_bloco_i(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    return extrair_bloco_i_imagem(
        imagem,
        metadados,
    )
