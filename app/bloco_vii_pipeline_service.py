from collections.abc import Callable

import cv2
import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_i_pipeline_service import reconhecer_grupo_caixas
from app.bloco_ii_pipeline_service import (
    processar_campo_por_tipo,
    tem_tinta_colorida,
)
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)


CAMPOS_MARCACAO = {
    "tipoMorteNaoNatural",
    "acidenteTrabalho",
    "fonteInformacao",
    "tipoLocalAcidenteViolencia",
}

CAMPOS_PARA_PROCESSADOR = {
    "descricaoSumariaEvento": "texto",
    "logradouroAcidenteViolencia": "texto",
    "numeroAcidenteViolencia": "alfanumerico",
    "bairroAcidenteViolencia": "texto",
    "municipioAcidenteViolencia": "municipio",
    "ufAcidenteViolencia": "uf-revisao",
}


def _resultado_vazio(metodo: str) -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "campoVazio": True,
        "confianca": None,
        "revisaoNecessaria": False,
        "motivoRevisao": None,
        "metodo": metodo,
    }


def _resultado_erro(campo: str, exception: Exception) -> dict:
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
        return _resultado_erro(campo, exception)


def _reconhecer_marcacao(
    campo: np.ndarray,
    nome_campo: str,
) -> dict:
    metodo = "deteccao-marcacao-caixa"
    try:
        resultado = reconhecer_grupo_caixas(
            campo,
            nome_campo,
        )
    except ValueError:
        return {
            **_resultado_vazio(metodo),
            "campoVazio": False,
            "deteccaoIndeterminada": True,
            "revisaoNecessaria": True,
            "motivoRevisao": (
                "A grade de caixas ficou incompleta; confirme este "
                "campo no recorte original."
            ),
        }

    # Neste bloco, as bordas e os números impressos são especialmente
    # próximos das caixas. Nas DOs digitalizadas em cores, só promovemos uma
    # opção quando há tinta manuscrita dentro de alguma caixa. Isso impede
    # que "Não", "Hospital" ou "Domicílio" surjam em campos vazios apenas
    # por causa do formulário impresso.
    maior_tinta_colorida = max(
        (
            opcao.get("pontuacaoTintaColorida", 0.0)
            for opcao in resultado["opcoes"]
        ),
        default=0.0,
    )

    if maior_tinta_colorida < 0.04:
        vazio = _resultado_vazio(metodo)
        vazio["opcoes"] = resultado["opcoes"]
        return vazio

    cinza = cv2.cvtColor(campo, cv2.COLOR_BGR2GRAY)
    mascara = cv2.threshold(
        cinza,
        160,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]
    pontuacoes = []

    for opcao in resultado["opcoes"]:
        caixa = opcao["caixa"]
        x = caixa["x"]
        y = caixa["y"]
        largura = caixa["largura"]
        altura = caixa["altura"]
        margem_x = max(2, int(largura * 0.30))
        margem_y = max(2, int(altura * 0.30))
        interior = mascara[
            y + margem_y:y + altura - margem_y,
            x + margem_x:x + largura - margem_x,
        ]
        pontuacao = float(np.count_nonzero(interior)) / max(
            interior.size,
            1,
        )

        # Nos campos 48 e 53, o número impresso do campo pode parecer
        # uma caixa na borda superior. Ele nunca deve gerar automação.
        if (
            nome_campo in {
                "tipoMorteNaoNatural",
                "tipoLocalAcidenteViolencia",
                "fonteInformacao",
            }
            and y < campo.shape[0] * 0.10
        ):
            pontuacao = 0.0

        opcao["pontuacaoCentral"] = round(pontuacao, 4)
        pontuacoes.append((pontuacao, opcao))

    pontuacoes.sort(key=lambda item: item[0], reverse=True)
    melhor_pontuacao, melhor = pontuacoes[0]
    segunda_pontuacao = (
        pontuacoes[1][0]
        if len(pontuacoes) > 1
        else 0.0
    )
    diferenca = melhor_pontuacao - segunda_pontuacao
    tem_marcacao = melhor_pontuacao >= 0.30
    confirmada = tem_marcacao and diferenca >= 0.15

    if not tem_marcacao:
        vazio = _resultado_vazio(metodo)
        vazio["opcoes"] = resultado["opcoes"]
        return vazio

    confianca = round(
        min(1.0, 0.55 + diferenca * 1.8),
        4,
    )
    return {
        "valor": melhor["valor"] if confirmada else None,
        "codigo": melhor["codigo"] if confirmada else None,
        "valorSugerido": melhor["valor"],
        "codigoSugerido": melhor["codigo"],
        "opcoes": resultado["opcoes"],
        "campoVazio": False,
        "confianca": confianca if confirmada else 0.0,
        "revisaoNecessaria": not confirmada,
        "motivoRevisao": (
            None
            if confirmada
            else
            "Há tinta em mais de uma região; confirme a opção marcada."
        ),
        "metodo": metodo,
    }


def _processar_campo(campo: str, imagem: np.ndarray) -> dict:
    if campo in CAMPOS_MARCACAO:
        return _reconhecer_marcacao(imagem, campo)

    tipo = CAMPOS_PARA_PROCESSADOR[campo]
    if not tem_tinta_colorida(
        imagem,
        minimo_pixels=200,
        diferenca_minima=30,
    ):
        return _resultado_vazio("htr-generico")
    return processar_campo_por_tipo(tipo, imagem)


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
            "VII",
        )
    }


def _aplicabilidade(resultados: dict) -> dict:
    preenchidos = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("campoVazio") is False
    ]
    aplicavel = bool(preenchidos)
    return {
        "aplicavel": aplicavel,
        "motivo": (
            "Foi detectado preenchimento em campo do Bloco VII."
            if aplicavel
            else
            "Não foi detectado preenchimento no Bloco VII."
        ),
        "camposComEvidenciaDePreenchimento": preenchidos,
    }


def _resolver_fonte_indeterminada(resultados: dict) -> None:
    fonte = resultados.get("fonteInformacao", {})
    outras_marcacoes = [
        campo
        for campo in CAMPOS_MARCACAO - {"fonteInformacao"}
        if resultados.get(campo, {}).get("campoVazio") is False
    ]
    if outras_marcacoes:
        if not fonte.get("deteccaoIndeterminada"):
            return
        fonte["motivoRevisao"] = (
            "O Bloco VII possui outras marcações, mas a opção da fonte "
            "da informação deve ser confirmada visualmente."
        )
        return

    resultados["fonteInformacao"] = _resultado_vazio(
        "deteccao-marcacao-caixa"
    )


def extrair_resultado_campo_bloco_vii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(tipo_formulario, "VII")

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco VII. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    recorte, _ = recortar_campo_imagem_alinhada(
        imagem,
        tipo_formulario,
        campo,
    )
    resultado = _executar_processador(
        campo,
        lambda: _processar_campo(campo, recorte),
    )
    return {
        "campo": campo,
        "tipoFormulario": tipo_formulario,
        "resultado": resultado,
    }


def extrair_bloco_vii_imagem(
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    tipo_formulario = metadados["tipoFormulario"]
    recortes = _recortar_campos(imagem, tipo_formulario)
    resultados = {
        campo: _executar_processador(
            campo,
            lambda campo=campo, recorte=recorte: _processar_campo(
                campo,
                recorte,
            ),
        )
        for campo, recorte in recortes.items()
    }
    _resolver_fonte_indeterminada(resultados)
    campos_com_erro = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("metodo") == "erro-controlado"
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-vii-v1",
        "alinhamento": metadados,
        "aplicabilidade": _aplicabilidade(resultados),
        "campos": resultados,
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


def extrair_bloco_vii(conteudo: bytes, tipo_arquivo: str) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    return extrair_bloco_vii_imagem(imagem, metadados)
