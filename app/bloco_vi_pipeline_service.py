from collections.abc import Callable
from datetime import datetime
import re
from statistics import mean

import numpy as np
import pytesseract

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
    "nomeMedico": "texto",
    "crm": "codigo-livre",
    "obitoAtestadoPorMedico": "marcacao-medico",
    "municipioUfSvoIml": "texto",
    "meioContatoMedico": "texto",
    "dataAtestado": "data",
    "assinaturaMedico": "assinatura",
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


def _reconhecer_tipo_medico(campo: np.ndarray) -> dict:
    metodo = "deteccao-presenca-marcacao"
    if not tem_tinta_colorida(
        campo,
        minimo_pixels=100,
        diferenca_minima=18,
    ):
        return _resultado_vazio("deteccao-marcacao-caixa")

    return {
        "valor": None,
        "valorSugerido": None,
        "codigo": None,
        "codigoSugerido": None,
        "marcacaoDetectada": True,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Foi detectada marcação no campo 43, mas a categoria deve "
            "ser confirmada no recorte original."
        ),
        "metodo": metodo,
    }


def _reconhecer_crm(campo: np.ndarray) -> dict:
    metodo = "tesseract-numerico-com-revisao"
    if not tem_tinta_colorida(
        campo,
        minimo_pixels=20,
        diferenca_minima=12,
    ):
        return _resultado_vazio(metodo)

    processada = preprocessar_cartao_sus(
        campo,
        reforcar_tracos=False,
    )
    texto = pytesseract.image_to_string(
        processada,
        config="--psm 7 -c tessedit_char_whitelist=0123456789",
    )
    digitos = re.sub(r"\D", "", texto)
    return {
        "valor": None,
        "valorSugerido": None,
        "digitosReconhecidosBrutos": digitos or None,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "A leitura numérica do CRM foi mantida apenas como resultado "
            "bruto; confirme o número e a UF antes de armazenar."
            if digitos
            else
            "Há escrita no campo CRM, mas a leitura numérica não foi "
            "segura. Confira o recorte original."
        ),
        "metodo": metodo,
    }


def _reconhecer_data(campo: np.ndarray) -> dict:
    metodo = "cnn-mnist-local+regra-data"
    if not tem_tinta_colorida(
        campo,
        minimo_pixels=100,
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
    digitos = "".join(
        item["digito"] for item in predicoes
    )
    confianca = round(
        mean(item["confianca"] for item in predicoes),
        4,
    )
    data_formatada = (
        f"{digitos[:2]}/{digitos[2:4]}/{digitos[4:]}"
    )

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
            "Data reconhecida como sugestão; confirme antes de armazenar."
            if sugestao_segura
            else
            "A data foi mantida apenas como leitura bruta porque a "
            "confiança ou a validação de calendário foi insuficiente."
        ),
        "metodo": metodo,
    }


def _detectar_assinatura(campo: np.ndarray) -> dict:
    metodo = "deteccao-presenca-tinta"
    presente = tem_tinta_colorida(
        campo,
        minimo_pixels=100,
        diferenca_minima=18,
    )
    if not presente:
        return _resultado_vazio(metodo)

    return {
        "valor": None,
        "valorSugerido": "presente",
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Foi detectada tinta no campo de assinatura; confirme "
            "visualmente, pois a identidade do assinante não é verificada."
        ),
        "metodo": metodo,
    }


def _processar_campo(campo: str, imagem: np.ndarray) -> dict:
    tipo = CAMPO_PARA_PROCESSADOR[campo]

    if campo == "crm":
        return _reconhecer_crm(imagem)
    if tipo == "marcacao-medico":
        return _reconhecer_tipo_medico(imagem)
    if tipo == "data":
        return _reconhecer_data(imagem)
    if tipo == "assinatura":
        return _detectar_assinatura(imagem)

    return processar_campo_por_tipo(tipo, imagem)


def _aplicar_consistencia_svo_iml(resultados: dict) -> None:
    tipo_medico = resultados.get("obitoAtestadoPorMedico", {})
    local = resultados.get("municipioUfSvoIml", {})
    codigo = tipo_medico.get("codigoSugerido")

    if local.get("campoVazio") is True:
        return

    if codigo in {1, 2, 5}:
        local["inconsistenciaRegraCampo44"] = True
        local["motivoRevisao"] = (
            "O campo 44 foi preenchido, mas o tipo sugerido de médico "
            "não é IML nem SVO. Confira os campos 43 e 44."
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
            "VI",
        )
    }


def extrair_resultado_campo_bloco_vi(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(tipo_formulario, "VI")

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco VI. "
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


def extrair_bloco_vi_imagem(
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
    _aplicar_consistencia_svo_iml(resultados)
    campos_com_erro = [
        campo
        for campo, resultado in resultados.items()
        if resultado.get("metodo") == "erro-controlado"
    ]

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-vi-v1",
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
            "camposVazios": sum(
                resultado.get("campoVazio") is True
                for resultado in resultados.values()
            ),
            "camposComErro": campos_com_erro,
            "falsosAutomaticosPossiveis": 0,
        },
    }


def extrair_bloco_vi(conteudo: bytes, tipo_arquivo: str) -> dict:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    return extrair_bloco_vi_imagem(imagem, metadados)
