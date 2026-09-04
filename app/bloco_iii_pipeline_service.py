from collections.abc import Callable

import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_i_pipeline_service import (
    reconhecer_grupo_caixas,
)
from app.bloco_ii_pipeline_service import (
    processar_campo_por_tipo,
)
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)


CAMPO_PARA_PROCESSADOR = {
    "localOcorrenciaObito": "marcacao-local",
    "estabelecimentoOcorrencia": "texto",
    "codigoCnes": "codigo-cnes",
    "enderecoOcorrencia": "texto",
    "numeroOcorrencia": "numero-endereco",
    "complementoOcorrencia": "texto",
    "cepOcorrencia": "cep",
    "bairroDistritoOcorrencia": "texto",
    "codigoBairroDistritoOcorrencia": "codigo-livre",
    "municipioOcorrencia": "municipio",
    "codigoMunicipioOcorrencia": "codigo-ibge",
    "ufOcorrencia": "uf-revisao",
}


def _processar_campo(
    campo: str,
    imagem: np.ndarray,
) -> dict:
    tipo = CAMPO_PARA_PROCESSADOR[campo]

    if tipo == "marcacao-local":
        return reconhecer_grupo_caixas(
            imagem,
            "localOcorrenciaObito",
        )

    return processar_campo_por_tipo(
        tipo,
        imagem,
    )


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


def _aplicar_consistencia_municipio_uf(
    resultados: dict,
) -> None:
    municipio = resultados.get(
        "municipioOcorrencia",
        {},
    )
    uf = resultados.get(
        "ufOcorrencia",
        {},
    )
    uf_do_municipio = municipio.get(
        "ufSugerida"
    )

    if not uf_do_municipio:
        return

    uf["valorSugerido"] = uf_do_municipio
    uf["origemSugestao"] = (
        "municipioOcorrencia-validado-na-base-ibge"
    )
    uf["motivoRevisao"] = (
        "UF sugerida a partir do município que atingiu a "
        "similaridade mínima na base do IBGE; confirme o conjunto."
    )


def extrair_resultado_campo_bloco_iii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(
        tipo_formulario,
        "III",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco III. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    recorte, _ = recortar_campo_imagem_alinhada(
        imagem,
        tipo_formulario,
        campo,
    )
    resultado = _executar_processador(
        campo,
        lambda: _processar_campo(
            campo,
            recorte,
        ),
    )

    return {
        "campo": campo,
        "tipoFormulario": tipo_formulario,
        "resultado": resultado,
    }


def extrair_bloco_iii_imagem(
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(
        tipo_formulario,
        "III",
    )
    resultados = {}

    for campo in campos:
        recorte, _ = recortar_campo_imagem_alinhada(
            imagem,
            tipo_formulario,
            campo,
        )
        resultados[campo] = _executar_processador(
            campo,
            lambda campo=campo, recorte=recorte: (
                _processar_campo(
                    campo,
                    recorte,
                )
            ),
        )

    _aplicar_consistencia_municipio_uf(
        resultados
    )

    campos_com_erro = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("metodo") == "erro-controlado"
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-iii-v2",
        "alinhamento": metadados,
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
            "camposComErro": campos_com_erro,
            "falsosAutomaticosPossiveis": 0,
        },
    }


def extrair_bloco_iii(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    return extrair_bloco_iii_imagem(
        imagem,
        metadados,
    )
