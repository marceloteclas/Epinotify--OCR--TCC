from collections.abc import Callable

import cv2
import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_i_pipeline_service import (
    reconhecer_grupo_caixas,
)
from app.bloco_ii_pipeline_service import (
    processar_campo_por_tipo,
    tem_tinta_colorida,
)
from app.htr_service import reconhecer_nome_manuscrito
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)


CAMPOS_MARCACAO = {
    "morteMulherIdadeFertil",
    "assistenciaMedica",
    "necropsia",
}

CAMPOS_DIAGNOSTICO = {
    "causaParteIa",
    "causaParteIb",
    "causaParteIc",
    "causaParteId",
    "outrasCondicoesParteII",
}

CAMPOS_TEMPO = {
    "tempoParteIa",
    "tempoParteIb",
    "tempoParteIc",
    "tempoParteId",
    "tempoParteII",
}

CAMPOS_CID = {
    "cidParteIa",
    "cidParteIb",
    "cidParteIc",
    "cidParteId",
    "cidParteII",
}


def _resultado_vazio(metodo: str) -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "textoReconhecidoBruto": None,
        "campoVazio": True,
        "confianca": None,
        "revisaoNecessaria": False,
        "motivoRevisao": None,
        "metodo": metodo,
    }


def _resultado_escrita_nao_reconhecida(
    metodo: str,
) -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "textoReconhecidoBruto": None,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Há escrita no campo, mas ela não foi reconhecida com "
            "segurança. Confira o recorte antes de armazenar."
        ),
        "metodo": metodo,
    }


def _resultado_nao_aplicavel() -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "campoVazio": True,
        "naoAplicavel": True,
        "confianca": None,
        "revisaoNecessaria": False,
        "motivoRevisao": None,
        "metodo": "regra-condicional-campo-37",
    }


def _resultado_erro(
    campo: str,
    exception: Exception,
) -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            f"Não foi possível interpretar {campo}: {exception}"
        ),
        "metodo": "erro-controlado",
    }


def _executar_processador(
    campo: str,
    processador: Callable[[], dict],
) -> dict:
    try:
        return processador()
    except Exception as exception:
        return _resultado_erro(
            campo,
            exception,
        )


def _tem_conteudo_escuro(
    campo: np.ndarray,
    inicio_vertical: float,
    altura_minima: int,
) -> bool:
    altura, largura = campo.shape[:2]
    interior = campo[
        int(altura * inicio_vertical):max(
            int(altura * inicio_vertical) + 1,
            int(altura * 0.90),
        ),
        int(largura * 0.02):max(
            int(largura * 0.02) + 1,
            int(largura * 0.98),
        ),
    ]

    if interior.size == 0:
        return False

    cinza = cv2.cvtColor(
        interior,
        cv2.COLOR_BGR2GRAY,
    )
    mascara = cv2.threshold(
        cinza,
        115,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]
    linhas_horizontais = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(12, int(interior.shape[1] * 0.18)), 1),
        ),
    )
    linhas_verticais = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, max(10, int(interior.shape[0] * 0.60))),
        ),
    )
    limpa = cv2.bitwise_and(
        mascara,
        cv2.bitwise_not(
            cv2.bitwise_or(
                linhas_horizontais,
                linhas_verticais,
            )
        ),
    )
    quantidade, _, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            limpa,
            connectivity=8,
        )
    )
    area_util = 0
    componentes_validos = 0

    for indice in range(1, quantidade):
        largura_componente = estatisticas[
            indice,
            cv2.CC_STAT_WIDTH,
        ]
        altura_componente = estatisticas[
            indice,
            cv2.CC_STAT_HEIGHT,
        ]
        area = estatisticas[
            indice,
            cv2.CC_STAT_AREA,
        ]

        if (
            area >= 18
            and largura_componente >= 8
            and altura_componente >= altura_minima
            and not (
                largura_componente <= 4
                and altura_componente >= interior.shape[0] * 0.75
            )
        ):
            componentes_validos += 1
            area_util += int(area)

    minimo_area = max(
        18,
        int(interior.shape[0] * interior.shape[1] * 0.0012),
    )
    return (
        componentes_validos >= 2
        and area_util >= minimo_area
    )


def _processar_texto_clinico(
    campo: str,
    recorte: np.ndarray,
) -> dict:
    if campo in CAMPOS_DIAGNOSTICO:
        inicio_vertical = 0.05
    elif campo == "tempoParteIa":
        inicio_vertical = 0.48
    elif campo in CAMPOS_CID:
        inicio_vertical = 0.10
    else:
        inicio_vertical = 0.05
    tinta_colorida = tem_tinta_colorida(
        recorte,
        minimo_pixels=50,
        diferenca_minima=35,
    )
    tinta_escura = _tem_conteudo_escuro(
        recorte,
        inicio_vertical=inicio_vertical,
        altura_minima=(
            18
            if campo in CAMPOS_DIAGNOSTICO
            else 8
        ),
    )
    metodo = (
        "htr-clinico-com-revisao"
        if campo in CAMPOS_DIAGNOSTICO
        else "htr-alfanumerico-com-revisao"
    )

    if not tinta_colorida and not tinta_escura:
        return _resultado_vazio(metodo)

    if not tinta_colorida:
        return _resultado_escrita_nao_reconhecida(
            metodo,
        )

    if campo in CAMPOS_DIAGNOSTICO:
        texto, _ = reconhecer_nome_manuscrito(
            campo_nome=recorte,
            proporcao_y_inicio=0.02,
            proporcao_y_fim=0.95,
            proporcao_x_inicio=0.01,
            proporcao_x_fim=0.99,
            saturacao_minima=25,
        )
        resultado = {
            "valor": None,
            "valorSugerido": None,
            "textoReconhecidoBruto": texto or None,
            "campoVazio": False,
            "confianca": None,
        }
    else:
        resultado = processar_campo_por_tipo(
            "alfanumerico",
            recorte,
        )
    resultado["valor"] = None
    resultado["campoVazio"] = False
    resultado["revisaoNecessaria"] = True
    resultado["motivoRevisao"] = (
        "Leitura clínica mantida apenas para revisão humana; "
        "confirme diagnóstico, tempo ou CID no recorte original."
    )
    resultado["metodo"] = metodo
    return resultado


def _avaliar_campo_37(
    imagem: np.ndarray,
    tipo_formulario: str,
) -> dict:
    recorte_sexo, _ = recortar_campo_imagem_alinhada(
        imagem,
        tipo_formulario,
        "sexo",
    )
    resultado_sexo = reconhecer_grupo_caixas(
        recorte_sexo,
        "sexo",
    )
    sexo = resultado_sexo.get("valor")

    if sexo == "masculino":
        return {
            "aplicavel": False,
            "motivo": (
                "O campo 37 é exclusivo para óbito de mulher em "
                "idade fértil e o sexo foi confirmado como masculino."
            ),
            "sexoDetectado": sexo,
            "confiancaSexo": resultado_sexo.get("confianca"),
        }

    if sexo == "feminino":
        return {
            "aplicavel": True,
            "motivo": (
                "Sexo feminino confirmado; a marcação do campo 37 "
                "será lida e mantida sob revisão."
            ),
            "sexoDetectado": sexo,
            "confiancaSexo": resultado_sexo.get("confianca"),
        }

    return {
        "aplicavel": None,
        "motivo": (
            "O sexo não foi confirmado; revise a aplicabilidade do "
            "campo 37 antes de armazenar."
        ),
        "sexoDetectado": sexo,
        "confiancaSexo": resultado_sexo.get("confianca"),
    }


def _processar_campo(
    campo: str,
    recorte: np.ndarray,
    aplicabilidade_campo_37: dict,
) -> dict:
    if campo == "morteMulherIdadeFertil":
        if aplicabilidade_campo_37["aplicavel"] is False:
            return _resultado_nao_aplicavel()

        if not tem_tinta_colorida(
            recorte,
            minimo_pixels=50,
            diferenca_minima=35,
        ):
            resultado = _resultado_vazio(
                "deteccao-marcacao-caixa"
            )
            resultado["naoAplicavel"] = (
                None
                if aplicabilidade_campo_37["aplicavel"] is None
                else False
            )
            return resultado

        resultado = reconhecer_grupo_caixas(
            recorte,
            campo,
        )
        resultado["naoAplicavel"] = None

        if aplicabilidade_campo_37["aplicavel"] is None:
            resultado["valor"] = None
            resultado["revisaoNecessaria"] = True
            resultado["motivoRevisao"] = (
                "Confirme primeiro se o campo 37 é aplicável."
            )

        return resultado

    if campo in CAMPOS_MARCACAO:
        if not tem_tinta_colorida(
            recorte,
            minimo_pixels=50,
            diferenca_minima=35,
        ):
            return _resultado_vazio(
                "deteccao-marcacao-caixa"
            )

        return reconhecer_grupo_caixas(
            recorte,
            campo,
        )

    return _processar_texto_clinico(
        campo,
        recorte,
    )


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
        for campo in listar_campos_bloco(
            tipo_formulario,
            "V",
        )
    }


def _estruturar_causas(resultados: dict) -> dict:
    parte_i = []

    for linha in ("a", "b", "c", "d"):
        chave_causa = f"causaParteI{linha}"
        chave_tempo = f"tempoParteI{linha}"
        chave_cid = f"cidParteI{linha}"
        parte_i.append(
            {
                "linha": linha,
                "diagnostico": resultados[chave_causa],
                "tempoAproximado": resultados[chave_tempo],
                "cid": resultados[chave_cid],
            }
        )

    return {
        "parteI": parte_i,
        "parteII": {
            "diagnostico": resultados[
                "outrasCondicoesParteII"
            ],
            "tempoAproximado": resultados["tempoParteII"],
            "cid": resultados["cidParteII"],
        },
    }


def extrair_resultado_campo_bloco_v(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    tipo_formulario = metadados["tipoFormulario"]
    recortes = _recortar_campos(
        imagem,
        tipo_formulario,
    )

    if campo not in recortes:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco V. "
            f"Campos disponíveis: {', '.join(recortes)}."
        )

    aplicabilidade = _avaliar_campo_37(
        imagem,
        tipo_formulario,
    )
    resultado = _executar_processador(
        campo,
        lambda: _processar_campo(
            campo,
            recortes[campo],
            aplicabilidade,
        ),
    )

    return {
        "campo": campo,
        "tipoFormulario": tipo_formulario,
        "aplicabilidadeCampo37": aplicabilidade,
        "resultado": resultado,
    }


def extrair_bloco_v_imagem(
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    tipo_formulario = metadados["tipoFormulario"]
    recortes = _recortar_campos(
        imagem,
        tipo_formulario,
    )
    aplicabilidade = _avaliar_campo_37(
        imagem,
        tipo_formulario,
    )
    resultados = {
        campo: _executar_processador(
            campo,
            lambda campo=campo, recorte=recorte: _processar_campo(
                campo,
                recorte,
                aplicabilidade,
            ),
        )
        for campo, recorte in recortes.items()
    }
    campos_com_erro = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("metodo") == "erro-controlado"
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-v-v1",
        "alinhamento": metadados,
        "aplicabilidadeCampo37": aplicabilidade,
        "campos": resultados,
        "causasEstruturadas": _estruturar_causas(resultados),
        "resumo": {
            "quantidadeCampos": len(resultados),
            "camposAutomaticos": sum(
                resultado.get("valor") is not None
                for resultado in resultados.values()
            ),
            "camposComSugestao": sum(
                resultado.get("valorSugerido") is not None
                for resultado in resultados.values()
            ),
            "camposParaRevisao": sum(
                bool(resultado.get("revisaoNecessaria"))
                for resultado in resultados.values()
            ),
            "camposVazios": sum(
                resultado.get("campoVazio") is True
                for resultado in resultados.values()
            ),
            "camposComErro": campos_com_erro,
            "falsosAutomaticosPossiveis": 0,
        },
    }


def extrair_bloco_v(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    return extrair_bloco_v_imagem(
        imagem,
        metadados,
    )
