from collections.abc import Callable
from datetime import datetime

import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_i_pipeline_service import (
    reconhecer_grupo_caixas,
    reconhecer_data_nascimento,
    reconhecer_data_obito,
    reconhecer_idade,
    reconhecer_tipo_obito,
)
from app.bloco_ii_pipeline_service import (
    processar_campo_por_tipo,
    tem_tinta_colorida,
)
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)


CAMPO_PARA_PROCESSADOR = {
    "idadeMae": "codigo-livre",
    "escolaridadeMae": "marcacao-escolaridade-mae",
    "ocupacaoHabitualMae": "texto",
    "codigoCboMae": "codigo-livre",
    "numeroFilhosNascidosVivos": "codigo-livre",
    "numeroPerdasFetaisAbortos": "codigo-livre",
    "semanasGestacao": "codigo-livre",
    "tipoGravidez": "marcacao-tipo-gravidez",
    "tipoParto": "marcacao-tipo-parto",
    "morteRelacaoParto": "marcacao-morte-parto",
    "pesoNascer": "codigo-livre",
    "numeroDeclaracaoNascidoVivo": "codigo-livre",
}


PROCESSADOR_PARA_MARCACAO = {
    "marcacao-escolaridade-mae": "escolaridadeMae",
    "marcacao-tipo-gravidez": "tipoGravidez",
    "marcacao-tipo-parto": "tipoParto",
    "marcacao-morte-parto": "morteRelacaoParto",
}


def _resultado_erro(
    campo: str,
    exception: Exception,
) -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "campoVazio": False,
        "naoAplicavel": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            f"Não foi possível interpretar {campo}: {exception}"
        ),
        "metodo": "erro-controlado",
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
        "metodo": "regra-condicional-bloco-iv",
    }


def _resultado_aplicabilidade_indefinida() -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "campoVazio": True,
        "naoAplicavel": None,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Não foi possível confirmar se o Bloco IV é aplicável. "
            "Revise o tipo de óbito e a idade antes de prosseguir."
        ),
        "metodo": "regra-condicional-bloco-iv",
    }


def _executar_processador(
    campo: str,
    processador: Callable[[], dict],
) -> dict:
    try:
        resultado = processador()
        resultado["naoAplicavel"] = False
        return resultado
    except Exception as exception:
        return _resultado_erro(
            campo,
            exception,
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
            "IV",
        )
    }


def _avaliar_aplicabilidade(
    imagem: np.ndarray,
    tipo_formulario: str,
    recortes: dict[str, np.ndarray],
) -> dict:
    recorte_tipo_obito, _ = recortar_campo_imagem_alinhada(
        imagem,
        tipo_formulario,
        "tipoObito",
    )
    tipo_obito = reconhecer_tipo_obito(
        recorte_tipo_obito
    )
    campos_com_evidencia = [
        campo
        for campo, recorte in recortes.items()
        if tem_tinta_colorida(
            recorte,
            minimo_pixels=80,
            diferenca_minima=25,
        )
    ]
    valor_tipo_obito = tipo_obito.get("valor")
    recorte_idade, _ = recortar_campo_imagem_alinhada(
        imagem,
        tipo_formulario,
        "idade",
    )
    idade = None
    erro_idade = None

    try:
        resultado_idade = reconhecer_idade(
            recorte_idade
        )
        idade = (
            resultado_idade.get("valor")
            or resultado_idade.get("valorSugerido")
        )
    except Exception as exception:
        erro_idade = str(exception)

    datas = {}
    erros_datas = {}

    for nome_campo, reconhecedor in (
        ("dataObito", reconhecer_data_obito),
        ("dataNascimento", reconhecer_data_nascimento),
    ):
        recorte_data, _ = recortar_campo_imagem_alinhada(
            imagem,
            tipo_formulario,
            nome_campo,
        )

        try:
            leitura = reconhecedor(recorte_data)
            datas[nome_campo] = (
                leitura.get("valor")
                or leitura.get("valorSugerido")
            )
        except Exception as exception:
            datas[nome_campo] = None
            erros_datas[nome_campo] = str(exception)

    idade_dias = None

    try:
        nascimento = datetime.strptime(
            datas["dataNascimento"],
            "%d/%m/%Y",
        ).date()
        obito = datetime.strptime(
            datas["dataObito"],
            "%d/%m/%Y",
        ).date()
        diferenca = (obito - nascimento).days

        if diferenca >= 0:
            idade_dias = diferenca
    except (KeyError, TypeError, ValueError):
        pass

    idade_indica_um_ano_ou_mais = (
        (
            isinstance(idade, (int, float))
            and not isinstance(idade, bool)
            and idade >= 1
        )
        or (
            idade_dias is not None
            and idade_dias >= 365
        )
    )
    conflito_tipo_obito_idade = (
        valor_tipo_obito == "fetal"
        and idade_indica_um_ano_ou_mais
    )

    if (
        valor_tipo_obito == "fetal"
        and not conflito_tipo_obito_idade
    ):
        aplicavel = True
        motivo = "Óbito fetal marcado no Bloco I."
    elif idade_dias is not None and idade_dias < 365:
        aplicavel = True
        motivo = (
            "As datas indicam óbito de pessoa com menos de 1 ano."
        )
    elif campos_com_evidencia:
        aplicavel = True
        if conflito_tipo_obito_idade:
            motivo = (
                "Há conflito entre o tipo de óbito fetal e a idade "
                "de pelo menos 1 ano, mas foi detectado preenchimento "
                "no Bloco IV. Processe o bloco com revisão obrigatória."
            )
        else:
            motivo = (
                "Há evidência de preenchimento manuscrito no Bloco IV; "
                "isso também permite processar óbitos de menores de 1 ano."
            )
    elif conflito_tipo_obito_idade:
        aplicavel = None
        motivo = (
            "A leitura do tipo de óbito fetal conflita com a idade "
            "de pelo menos 1 ano. Como não há preenchimento no Bloco "
            "IV, seus campos não serão sugeridos automaticamente."
        )
    elif (
        valor_tipo_obito == "não fetal"
        and (
            (
                isinstance(idade, int)
                and idade >= 1
            )
            or (
                idade_dias is not None
                and idade_dias >= 365
            )
        )
    ):
        aplicavel = False
        motivo = (
            "Óbito não fetal, idade de pelo menos 1 ano e sem "
            "evidência de preenchimento no Bloco IV."
        )
    else:
        aplicavel = None
        motivo = (
            "O tipo de óbito não foi confirmado e não há evidência "
            "de preenchimento no Bloco IV."
        )

    return {
        "aplicavel": aplicavel,
        "motivo": motivo,
        "tipoObitoDetectado": valor_tipo_obito,
        "confiancaTipoObito": tipo_obito.get("confianca"),
        "revisaoTipoObito": tipo_obito.get(
            "revisaoNecessaria"
        ),
        "idadeAnosDetectada": idade,
        "erroLeituraIdade": erro_idade,
        "datasDetectadas": datas,
        "idadeDiasCalculada": idade_dias,
        "errosLeituraDatas": erros_datas,
        "camposComEvidenciaDePreenchimento": (
            campos_com_evidencia
        ),
        "conflitoTipoObitoIdade": (
            conflito_tipo_obito_idade
        ),
        "revisaoNecessaria": (
            conflito_tipo_obito_idade
        ),
    }


def _processar_campo_ativo(
    campo: str,
    recorte: np.ndarray,
) -> dict:
    tipo = CAMPO_PARA_PROCESSADOR[campo]
    nome_marcacao = PROCESSADOR_PARA_MARCACAO.get(tipo)

    if nome_marcacao:
        resultado = reconhecer_grupo_caixas(
            recorte,
            nome_marcacao,
        )
    else:
        resultado = processar_campo_por_tipo(
            tipo,
            recorte,
        )

    # Evita classificar como vazio um campo que tem tinta, mas cuja
    # escrita o reconhecedor não conseguiu interpretar.
    if (
        resultado.get("campoVazio")
        and tem_tinta_colorida(recorte)
    ):
        resultado["campoVazio"] = False
        resultado["revisaoNecessaria"] = True
        resultado["motivoRevisao"] = (
            "Há escrita no campo, mas ela não foi reconhecida com "
            "segurança. Confira a imagem antes de armazenar."
        )

    return resultado


def _resultado_campo_conforme_aplicabilidade(
    campo: str,
    recorte: np.ndarray,
    aplicabilidade: dict,
) -> dict:
    if aplicabilidade["aplicavel"] is False:
        return _resultado_nao_aplicavel()

    if aplicabilidade["aplicavel"] is None:
        return _resultado_aplicabilidade_indefinida()

    return _executar_processador(
        campo,
        lambda: _processar_campo_ativo(
            campo,
            recorte,
        ),
    )


def extrair_resultado_campo_bloco_iv(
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
            f"Campo '{campo}' não pertence ao Bloco IV. "
            f"Campos disponíveis: {', '.join(recortes)}."
        )

    aplicabilidade = _avaliar_aplicabilidade(
        imagem,
        tipo_formulario,
        recortes,
    )
    resultado = _resultado_campo_conforme_aplicabilidade(
        campo,
        recortes[campo],
        aplicabilidade,
    )

    return {
        "campo": campo,
        "tipoFormulario": tipo_formulario,
        "aplicabilidade": aplicabilidade,
        "resultado": resultado,
    }


def extrair_bloco_iv_imagem(
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    tipo_formulario = metadados["tipoFormulario"]
    recortes = _recortar_campos(
        imagem,
        tipo_formulario,
    )
    aplicabilidade = _avaliar_aplicabilidade(
        imagem,
        tipo_formulario,
        recortes,
    )
    resultados = {
        campo: _resultado_campo_conforme_aplicabilidade(
            campo,
            recorte,
            aplicabilidade,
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
        "versaoPipeline": "bloco-iv-v1",
        "alinhamento": metadados,
        "aplicabilidade": aplicabilidade,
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
            "camposNaoAplicaveis": sum(
                resultado.get("naoAplicavel") is True
                for resultado in resultados.values()
            ),
            "camposComErro": campos_com_erro,
            "falsosAutomaticosPossiveis": 0,
        },
    }


def extrair_bloco_iv(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    return extrair_bloco_iv_imagem(
        imagem,
        metadados,
    )
