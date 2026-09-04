from collections.abc import Callable
from datetime import datetime
from statistics import mean

import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_ii_pipeline_service import (
    processar_campo_por_tipo,
    tem_tinta_colorida,
)
from app.bloco_identificacao_service import preprocessar_cartao_sus
from app.digit_service import classificar_digitos_celulas_fixas
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)


CAMPO_PARA_PROCESSADOR = {
    "cartorioRegistroCivil": "texto",
    "codigoCartorio": "codigo-livre",
    "registroCartorio": "alfanumerico",
    "dataRegistroCartorio": "data",
    "ufCartorio": "uf-revisao",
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


def _reconhecer_data_registro(campo: np.ndarray) -> dict:
    metodo = "cnn-mnist-local+regra-data-com-revisao"
    if not tem_tinta_colorida(
        campo,
        minimo_pixels=80,
        diferenca_minima=18,
    ):
        return _resultado_vazio(metodo)

    processada = preprocessar_cartao_sus(
        campo,
        reforcar_tracos=False,
    )
    predicoes = classificar_digitos_celulas_fixas(
        processada,
        quantidade_celulas=8,
    )
    digitos = "".join(item["digito"] for item in predicoes)
    confianca = round(
        mean(item["confianca"] for item in predicoes),
        4,
    )
    data_formatada = f"{digitos[:2]}/{digitos[2:4]}/{digitos[4:]}"

    try:
        datetime.strptime(data_formatada, "%d/%m/%Y")
        data_valida = True
    except ValueError:
        data_valida = False

    sugestao_segura = data_valida and confianca >= 0.90
    return {
        "valor": None,
        "valorSugerido": data_formatada if sugestao_segura else None,
        "digitosReconhecidosBrutos": digitos,
        "dataFormatadaBruta": data_formatada,
        "dataValida": data_valida,
        "predicoes": predicoes,
        "campoVazio": False,
        "confianca": confianca,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Data do registro reconhecida como sugestão; confirme no "
            "documento antes de armazenar."
            if sugestao_segura
            else
            "A data do registro ficou apenas como leitura bruta porque "
            "a confiança ou a validação de calendário foi insuficiente."
        ),
        "metodo": metodo,
    }


def _processar_campo(campo: str, imagem: np.ndarray) -> dict:
    tipo = CAMPO_PARA_PROCESSADOR[campo]
    minimo_pixels = 20 if campo == "ufCartorio" else 50
    metodo_vazio = {
        "texto": "htr-generico",
        "codigo-livre": "tesseract-numerico",
        "alfanumerico": "htr-generico",
        "data": "cnn-mnist-local+regra-data-com-revisao",
        "uf-revisao": "trocr-restrito-uf",
    }[tipo]

    # Esta faixa fica próxima de linhas verdes e artefatos cromáticos do
    # scanner. A diferença de cor maior evita tratar essas bordas como
    # escrita, mantendo tinta azul ou vermelha real detectável.
    if not tem_tinta_colorida(
        imagem,
        minimo_pixels=minimo_pixels,
        diferenca_minima=30,
    ):
        return _resultado_vazio(metodo_vazio)

    if tipo == "data":
        return _reconhecer_data_registro(imagem)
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
            "VIII",
        )
    }


def _aplicabilidade(resultados: dict) -> dict:
    preenchidos = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("campoVazio") is False
    ]
    aplicavel = bool(preenchidos)
    obrigatorios = list(resultados)
    ausentes = [
        campo
        for campo in obrigatorios
        if campo not in preenchidos
    ]
    preenchimento_completo = (
        aplicavel and not ausentes
    )
    return {
        "aplicavel": aplicavel,
        "motivo": (
            "Foi detectado preenchimento cartorial no Bloco VIII."
            if aplicavel
            else
            "Não foi detectado preenchimento cartorial no Bloco VIII."
        ),
        "responsavelPreenchimento": "Oficial do Registro Civil",
        "camposComEvidenciaDePreenchimento": preenchidos,
        "camposAusentes": ausentes if aplicavel else [],
        "preenchimentoCompleto": preenchimento_completo,
        "revisaoNecessaria": (
            aplicavel and not preenchimento_completo
        ),
        "motivoRevisao": (
            "O Bloco VIII possui preenchimento parcial. Confirme os "
            "dados cartoriais diretamente no documento."
            if aplicavel and not preenchimento_completo
            else None
        ),
    }


def extrair_resultado_campo_bloco_viii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(tipo_formulario, "VIII")

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco VIII. "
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


def extrair_bloco_viii_imagem(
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
    campos_com_erro = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("metodo") == "erro-controlado"
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-viii-v1",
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


def extrair_bloco_viii(conteudo: bytes, tipo_arquivo: str) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    return extrair_bloco_viii_imagem(imagem, metadados)
