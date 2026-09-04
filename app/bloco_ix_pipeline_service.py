from collections.abc import Callable

import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_ii_pipeline_service import (
    processar_campo_por_tipo,
    tem_tinta_colorida,
)
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)


CAMPOS_OBRIGATORIOS_QUANDO_APLICAVEL = {
    "declaranteLocalidadeSemMedico",
    "testemunhaA",
    "testemunhaB",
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


def _tem_conteudo(campo: np.ndarray, minimo_pixels: int) -> bool:
    return tem_tinta_colorida(
        campo,
        minimo_pixels=minimo_pixels,
        diferenca_minima=35,
    )


def _detectar_declarante(campo: np.ndarray) -> dict:
    metodo = "deteccao-presenca-com-revisao"
    if not _tem_conteudo(campo, minimo_pixels=80):
        return _resultado_vazio(metodo)

    return {
        "valor": None,
        "valorSugerido": None,
        "conteudoDetectado": True,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Foi detectado conteúdo no campo Declarante. Confirme o "
            "nome ou a assinatura diretamente no documento."
        ),
        "metodo": metodo,
    }


def _reconhecer_testemunha(campo: np.ndarray) -> dict:
    if not _tem_conteudo(campo, minimo_pixels=50):
        return _resultado_vazio("htr-generico")
    return processar_campo_por_tipo("texto", campo)


def _processar_campo(campo: str, imagem: np.ndarray) -> dict:
    if campo == "declaranteLocalidadeSemMedico":
        return _detectar_declarante(imagem)
    return _reconhecer_testemunha(imagem)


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
            "IX",
        )
    }


def _avaliar_aplicabilidade(resultados: dict) -> dict:
    preenchidos = {
        campo
        for campo, resultado in resultados.items()
        if resultado.get("campoVazio") is False
    }
    aplicavel = bool(preenchidos)
    ausentes = sorted(
        CAMPOS_OBRIGATORIOS_QUANDO_APLICAVEL - preenchidos
    )
    completo = aplicavel and not ausentes

    return {
        "aplicavel": aplicavel,
        "motivo": (
            "Foi detectado preenchimento no Bloco IX."
            if aplicavel
            else
            "Não foi detectado preenchimento no Bloco IX."
        ),
        "usoPrevisto": "Óbito ocorrido em localidade sem médico",
        "preenchimentoCompleto": completo,
        "camposComEvidenciaDePreenchimento": sorted(preenchidos),
        "camposObrigatoriosAusentes": ausentes if aplicavel else [],
        "revisaoNecessaria": aplicavel and not completo,
        "motivoRevisao": (
            "O Bloco IX possui preenchimento parcial. Confirme o "
            "Declarante e as duas testemunhas."
            if aplicavel and not completo
            else None
        ),
    }


def extrair_resultado_campo_bloco_ix(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(tipo_formulario, "IX")

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco IX. "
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


def extrair_bloco_ix_imagem(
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
    aplicabilidade = _avaliar_aplicabilidade(resultados)
    campos_com_erro = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("metodo") == "erro-controlado"
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-ix-v1",
        "alinhamento": metadados,
        "aplicabilidade": aplicabilidade,
        "campos": resultados,
        "resumo": {
            "quantidadeCampos": len(resultados),
            "camposAutomaticos": 0,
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
            "blocoIncompleto": (
                aplicabilidade["aplicavel"]
                and not aplicabilidade["preenchimentoCompleto"]
            ),
            "camposComErro": campos_com_erro,
            "falsosAutomaticosPossiveis": 0,
        },
    }


def extrair_bloco_ix(conteudo: bytes, tipo_arquivo: str) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    return extrair_bloco_ix_imagem(imagem, metadados)
