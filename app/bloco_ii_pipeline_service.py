import re
from functools import lru_cache
from statistics import mean

import cv2
import numpy as np
import pytesseract

from app.alinhamento_service import alinhar_documento
from app.bloco_identificacao_service import (
    preprocessar_cartao_sus,
    preprocessar_grade_numerica,
)
from app.digit_service import (
    classificar_digitos_celulas_fixas,
    classificar_digitos_por_componentes,
)
from app.htr_service import (
    limpar_bordas_htr,
    preprocessar_nome_para_htr,
    reconhecer_nome_manuscrito,
    reconhecer_texto_com_vocabulario,
)
from app.layout_service import (
    listar_campos_bloco,
    recortar_campo_imagem_alinhada,
)
from app.municipio_service import (
    carregar_municipios_normalizados,
    sugerir_municipios,
)


UFS = [
    "AC", "AL", "AP", "AM", "BA", "CE", "DF",
    "ES", "GO", "MA", "MT", "MS", "MG", "PA",
    "PB", "PR", "PE", "PI", "RJ", "RN", "RS",
    "RO", "RR", "SC", "SP", "SE", "TO",
]

CAMPO_PARA_PROCESSADOR = {
    "logradouroResidencia": "texto",
    "numeroResidencia": "numero-endereco",
    "complementoResidencia": "texto",
    "cepResidencia": "cep",
    "bairroDistritoResidencia": "texto",
    "codigoBairroDistritoResidencia": "codigo-livre",
    "municipioResidencia": "municipio",
    "codigoMunicipioResidencia": "codigo-ibge",
    "ufResidencia": "uf",
}


def _tem_tinta_colorida(
    campo: np.ndarray,
    minimo_pixels: int = 80,
    diferenca_minima: int = 18,
) -> bool:
    altura, largura = campo.shape[:2]
    interior = campo[
        int(altura * 0.25):max(
            int(altura * 0.25) + 1,
            int(altura * 0.97),
        ),
        int(largura * 0.01):max(
            int(largura * 0.01) + 1,
            int(largura * 0.99),
        ),
    ]

    if interior.size == 0:
        return False

    cinza = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY)
    azul, verde, vermelho = cv2.split(
        interior.astype(np.int16)
    )
    tinta_azul = (
        (azul - verde >= diferenca_minima)
        & (azul - vermelho >= diferenca_minima)
    )
    tinta_vermelha = (
        (vermelho - verde >= diferenca_minima)
        & (vermelho - azul >= diferenca_minima)
    )
    mascara = (
        (tinta_azul | tinta_vermelha)
        & (cinza <= 235)
    )
    minimo = max(
        minimo_pixels,
        int(interior.shape[0] * interior.shape[1] * 0.001),
    )
    return int(np.count_nonzero(mascara)) >= minimo


def tem_tinta_colorida(
    campo: np.ndarray,
    minimo_pixels: int = 80,
    diferenca_minima: int = 18,
) -> bool:
    """Indica presença relevante de tinta azul ou vermelha no campo."""
    return _tem_tinta_colorida(
        campo,
        minimo_pixels=minimo_pixels,
        diferenca_minima=diferenca_minima,
    )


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


def _reconhecer_texto(
    campo: np.ndarray,
    permitir_sugestao: bool = False,
) -> dict:
    if not _tem_tinta_colorida(campo):
        return _resultado_vazio("htr-generico")

    texto, _ = reconhecer_nome_manuscrito(
        campo_nome=campo,
        proporcao_y_inicio=0.28,
        proporcao_y_fim=0.96,
        proporcao_x_inicio=0.01,
        proporcao_x_fim=0.99,
        saturacao_minima=20,
    )
    texto = " ".join(texto.split()).strip()

    valor_sugerido = (
        texto
        if permitir_sugestao and texto
        else None
    )

    return {
        "valor": None,
        "valorSugerido": valor_sugerido,
        "textoReconhecidoBruto": texto or None,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Texto manuscrito reconhecido, mas ainda sem confiança para "
            "ser apresentado como sugestão."
            if not permitir_sugestao
            else
            "Conteúdo alfanumérico reconhecido como sugestão; confirme "
            "antes de armazenar."
        ),
        "metodo": "microsoft/trocr-base-handwritten",
    }


def _reconhecer_codigo_livre(campo: np.ndarray) -> dict:
    if not _tem_tinta_colorida(campo):
        return _resultado_vazio("tesseract-numerico")

    processada = preprocessar_cartao_sus(
        campo,
        reforcar_tracos=False,
    )
    texto = pytesseract.image_to_string(
        processada,
        config=(
            "--psm 7 -c tessedit_char_whitelist=0123456789"
        ),
    )
    digitos = re.sub(r"\D", "", texto)

    if not digitos:
        return _resultado_vazio(
            "tesseract-numerico"
        )

    return {
        "valor": None,
        "valorSugerido": digitos,
        "digitosReconhecidosBrutos": digitos,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": "Código numérico ainda não validado.",
        "metodo": "tesseract-numerico",
    }


def _reconhecer_grade_numerica(
    campo: np.ndarray,
    quantidade: int,
    metodo: str,
    confianca_minima: float,
    valores_validos: set[str] | None = None,
    minimo_pixels_tinta: int = 200,
) -> dict:
    if not _tem_tinta_colorida(
        campo,
        minimo_pixels=minimo_pixels_tinta,
    ):
        return _resultado_vazio(metodo)

    processada = preprocessar_grade_numerica(
        campo,
        reforcar_tracos=False,
    )
    candidatos_predicoes = [classificar_digitos_celulas_fixas(
        processada,
        quantidade_celulas=quantidade,
    )]
    try:
        candidatos_predicoes.append(
            classificar_digitos_por_componentes(
                processada,
                quantidade_esperada=quantidade,
            )
        )
    except ValueError:
        pass

    predicoes = max(
        candidatos_predicoes,
        key=lambda itens: mean(
            item["confianca"] for item in itens
        ),
    )
    digitos = "".join(
        item["digito"] for item in predicoes
    )
    confianca = round(
        mean(item["confianca"] for item in predicoes),
        4,
    )
    formato_valido = (
        valores_validos is None
        or digitos in valores_validos
    )
    leitura_completa = (
        len(digitos) == quantidade
        and digitos.isdigit()
    )
    sugestao_segura = (
        leitura_completa
        and confianca >= confianca_minima
        and formato_valido
    )

    return {
        "valor": None,
        "valorSugerido": (
            digitos if leitura_completa else None
        ),
        "digitosReconhecidosBrutos": digitos,
        "campoVazio": False,
        "confianca": confianca,
        "revisaoNecessaria": True,
        "motivoRevisao": (
            "Código reconhecido como sugestão; confirme antes de armazenar."
            if sugestao_segura
            else
            "Leitura numérica inserida como sugestão de baixa confiança; "
            "confirme-a no documento antes de armazenar."
            if leitura_completa
            else
            "A leitura numérica ficou incompleta e foi preservada apenas "
            "como resultado bruto para revisão."
        ),
        "metodo": metodo,
        "predicoes": predicoes,
    }


def _reconhecer_cep(campo: np.ndarray) -> dict:
    resultado = _reconhecer_grade_numerica(
        campo,
        8,
        "cnn-mnist-local+regra-cep",
        confianca_minima=0.90,
    )
    digitos_brutos = resultado.get(
        "digitosReconhecidosBrutos"
    )
    digitos_sugeridos = resultado.get(
        "valorSugerido"
    )

    if digitos_brutos:
        resultado["cepFormatadoBruto"] = (
            digitos_brutos[:5]
            + "-"
            + digitos_brutos[5:]
        )

    if digitos_sugeridos:
        resultado["cepFormatado"] = (
            digitos_sugeridos[:5]
            + "-"
            + digitos_sugeridos[5:]
        )
        resultado["valorSugerido"] = resultado[
            "cepFormatado"
        ]

    return resultado


def _quantidade_componentes_numericos(
    imagem: np.ndarray,
) -> int:
    if len(imagem.shape) == 3:
        cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    else:
        cinza = imagem

    binaria = cv2.threshold(
        cinza,
        200,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]
    quantidade, _, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            binaria,
            connectivity=8,
        )
    )
    altura, largura = cinza.shape[:2]
    margem_lateral = max(3, round(largura * 0.03))
    total = 0

    for indice in range(1, quantidade):
        x = estatisticas[indice, cv2.CC_STAT_LEFT]
        w = estatisticas[indice, cv2.CC_STAT_WIDTH]
        h = estatisticas[indice, cv2.CC_STAT_HEIGHT]
        area = estatisticas[indice, cv2.CC_STAT_AREA]
        artefato_lateral = (
            w <= max(2, round(largura * 0.025))
            and h >= altura * 0.20
            and (
                x <= margem_lateral
                or x + w >= largura - margem_lateral
            )
        )
        if (
            area >= 8
            and h >= altura * 0.20
            and not artefato_lateral
        ):
            total += 1

    return total


def _reconhecer_numero_endereco(campo: np.ndarray) -> dict:
    if not _tem_tinta_colorida(campo, minimo_pixels=30):
        return _resultado_vazio(
            "cnn-mnist-local+numero-endereco"
        )

    leitura_htr = _reconhecer_texto(
        campo,
        permitir_sugestao=False,
    )
    texto = leitura_htr.get("textoReconhecidoBruto")
    texto_normalizado = re.sub(
        r"[^a-z0-9]",
        "",
        (texto or "").casefold(),
    )

    if texto_normalizado in {"sn", "sin", "semnumero"}:
        leitura_htr.update(
            {
                "valorSugerido": "S/N",
                "normalizacaoAplicada": "sem-numero",
                "motivoRevisao": (
                    "Número reconhecido como S/N; confirme antes "
                    "de armazenar."
                ),
            }
        )
        return leitura_htr

    processada = preprocessar_grade_numerica(
        campo,
        reforcar_tracos=False,
    )
    quantidade = _quantidade_componentes_numericos(
        processada
    )

    if 1 <= quantidade <= 6:
        try:
            predicoes = classificar_digitos_por_componentes(
                processada,
                quantidade_esperada=quantidade,
            )
            digitos = "".join(
                item["digito"] for item in predicoes
            )
            confianca = round(
                mean(
                    item["confianca"]
                    for item in predicoes
                ),
                4,
            )

            if digitos.isdigit():
                return {
                    "valor": None,
                    "valorSugerido": digitos,
                    "textoReconhecidoBruto": texto or None,
                    "campoVazio": False,
                    "confianca": confianca,
                    "revisaoNecessaria": True,
                    "motivoRevisao": (
                        "Número reconhecido como sugestão; confirme "
                        "antes de armazenar."
                    ),
                    "metodo": (
                        "cnn-mnist-local+numero-endereco"
                    ),
                    "predicoes": predicoes,
                }
        except ValueError:
            pass

    leitura_htr["valorSugerido"] = None
    leitura_htr["motivoRevisao"] = (
        "Foi detectado conteúdo, mas a leitura não formou um número "
        "válido nem S/N. Confirme diretamente no documento."
    )
    return leitura_htr


def _reconhecer_municipio(campo: np.ndarray) -> dict:
    base = _reconhecer_texto(campo)
    texto = base.get("textoReconhecidoBruto")

    if not texto:
        return base

    sugestoes = sugerir_municipios([texto])
    melhor = sugestoes[0] if sugestoes else None
    sugestao_confiavel = bool(
        melhor
        and melhor.get("similaridade", 0) >= 0.75
    )
    base.update(
        {
            "textoReconhecidoBruto": texto,
            "municipiosSugeridos": sugestoes,
            "valorSugerido": (
                melhor["municipio"]
                if sugestao_confiavel
                else None
            ),
            "codigoIbgeSugerido": (
                melhor.get("codigoIbge")
                if sugestao_confiavel
                else None
            ),
            "ufSugerida": (
                melhor.get("uf")
                if sugestao_confiavel
                else None
            ),
            "motivoRevisao": (
                "Município sugerido pela lista do IBGE; confirme antes "
                "de armazenar."
                if sugestao_confiavel
                else
                "Nenhum município atingiu a similaridade mínima de "
                "0,75; mantenha apenas a leitura bruta para revisão."
            ),
            "metodo": "trocr+lista-municipios-ibge",
        }
    )
    return base


@lru_cache(maxsize=1)
def _codigos_municipios_ibge() -> set[str]:
    return {
        str(municipio["codigoIbge"])
        for municipio in carregar_municipios_normalizados()
    }


def _reconhecer_uf(
    campo: np.ndarray,
    permitir_sugestao: bool = True,
) -> dict:
    if not _tem_tinta_colorida(campo):
        return _resultado_vazio("trocr-restrito-uf")

    processada = preprocessar_nome_para_htr(
        campo,
        proporcao_y_inicio=0.25,
        proporcao_y_fim=0.98,
        proporcao_x_inicio=0.01,
        proporcao_x_fim=0.99,
        saturacao_minima=20,
    )
    processada = limpar_bordas_htr(processada)
    candidatos = reconhecer_texto_com_vocabulario(
        processada,
        UFS,
        quantidade_candidatos=3,
    )

    return {
        "valor": None,
        "valorSugerido": (
            candidatos[0]
            if permitir_sugestao and candidatos
            else None
        ),
        "candidatos": candidatos,
        "campoVazio": False,
        "confianca": None,
        "revisaoNecessaria": True,
        "motivoRevisao": "Confirme a UF manuscrita.",
        "metodo": "trocr-restrito-uf",
    }


def processar_campo_por_tipo(
    tipo: str,
    imagem: np.ndarray,
) -> dict:
    if tipo == "texto":
        return _reconhecer_texto(imagem)
    if tipo == "alfanumerico":
        return _reconhecer_texto(
            imagem,
            permitir_sugestao=True,
        )
    if tipo == "numero-endereco":
        return _reconhecer_numero_endereco(imagem)
    if tipo == "cep":
        return _reconhecer_cep(imagem)
    if tipo == "codigo-livre":
        return _reconhecer_codigo_livre(imagem)
    if tipo == "municipio":
        return _reconhecer_municipio(imagem)
    if tipo == "codigo-ibge":
        return _reconhecer_grade_numerica(
            imagem,
            7,
            "cnn-mnist-local+regra-codigo-ibge",
            confianca_minima=0.95,
            valores_validos=_codigos_municipios_ibge(),
        )
    if tipo == "codigo-cnes":
        return _reconhecer_grade_numerica(
            imagem,
            7,
            "cnn-mnist-local+regra-codigo-cnes",
            confianca_minima=0.95,
        )
    if tipo == "uf":
        return _reconhecer_uf(imagem)
    if tipo == "uf-revisao":
        return _reconhecer_uf(
            imagem,
            permitir_sugestao=False,
        )

    raise ValueError(f"Processador não configurado para '{tipo}'.")


def _processar_campo(campo: str, imagem: np.ndarray) -> dict:
    return processar_campo_por_tipo(
        CAMPO_PARA_PROCESSADOR[campo],
        imagem,
    )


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


def extrair_resultado_campo_bloco_ii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    campos = listar_campos_bloco(
        metadados["tipoFormulario"],
        "II",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco II. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    recorte, _ = recortar_campo_imagem_alinhada(
        imagem,
        metadados["tipoFormulario"],
        campo,
    )

    try:
        resultado = _processar_campo(campo, recorte)
    except Exception as exception:
        resultado = _resultado_erro(campo, exception)

    return {
        "campo": campo,
        "tipoFormulario": metadados["tipoFormulario"],
        "resultado": resultado,
    }


def extrair_bloco_ii_imagem(
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    tipo_formulario = metadados["tipoFormulario"]
    campos = listar_campos_bloco(
        tipo_formulario,
        "II",
    )
    resultados = {}

    for campo in campos:
        recorte, _ = recortar_campo_imagem_alinhada(
            imagem,
            tipo_formulario,
            campo,
        )

        try:
            resultados[campo] = _processar_campo(
                campo,
                recorte,
            )
        except Exception as exception:
            resultados[campo] = _resultado_erro(
                campo,
                exception,
            )

    return {
        "tipoFormulario": tipo_formulario,
        "versaoPipeline": "bloco-ii-v2",
        "alinhamento": metadados,
        "campos": resultados,
        "resumo": {
            "quantidadeCampos": len(resultados),
            "camposComSugestao": sum(
                resultado.get("valorSugerido") is not None
                for resultado in resultados.values()
            ),
            "camposParaRevisao": sum(
                bool(resultado.get("revisaoNecessaria"))
                for resultado in resultados.values()
            ),
            "falsosAutomaticosPossiveis": 0,
        },
    }


def extrair_bloco_ii(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    return extrair_bloco_ii_imagem(
        imagem,
        metadados,
    )
