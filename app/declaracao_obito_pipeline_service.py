from collections.abc import Callable
from datetime import datetime, timezone
import logging
import os
from time import perf_counter

import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_i_pipeline_service import extrair_bloco_i_imagem
from app.bloco_ii_pipeline_service import extrair_bloco_ii_imagem
from app.bloco_iii_pipeline_service import extrair_bloco_iii_imagem
from app.bloco_iv_pipeline_service import extrair_bloco_iv_imagem
from app.bloco_v_pipeline_service import extrair_bloco_v_imagem
from app.bloco_vi_pipeline_service import extrair_bloco_vi_imagem
from app.bloco_vii_pipeline_service import extrair_bloco_vii_imagem
from app.bloco_viii_pipeline_service import extrair_bloco_viii_imagem
from app.bloco_ix_pipeline_service import extrair_bloco_ix_imagem
from app.multimodal_service import extrair_blocos_multimodais


LOGGER = logging.getLogger(__name__)


ProcessadorBloco = Callable[[np.ndarray, dict], dict]


PROCESSADORES_BLOCOS: tuple[
    tuple[str, str, ProcessadorBloco], ...
] = (
    ("I", "Identificação", extrair_bloco_i_imagem),
    ("II", "Residência", extrair_bloco_ii_imagem),
    ("III", "Ocorrência", extrair_bloco_iii_imagem),
    ("IV", "Fetal ou menor de 1 ano", extrair_bloco_iv_imagem),
    ("V", "Condições e causas do óbito", extrair_bloco_v_imagem),
    ("VI", "Médico", extrair_bloco_vi_imagem),
    ("VII", "Causas externas", extrair_bloco_vii_imagem),
    ("VIII", "Cartório", extrair_bloco_viii_imagem),
    ("IX", "Localidade sem médico", extrair_bloco_ix_imagem),
)


def _executar_bloco(
    identificador: str,
    nome: str,
    processador: ProcessadorBloco,
    imagem: np.ndarray,
    metadados: dict,
) -> dict:
    try:
        resultado = processador(imagem, metadados)
        resultado.pop("alinhamento", None)
        return {
            "identificador": identificador,
            "nome": nome,
            "processado": True,
            **resultado,
        }
    except Exception as exception:
        return {
            "identificador": identificador,
            "nome": nome,
            "processado": False,
            "campos": {},
            "erro": str(exception),
        }


def _valor_campo(bloco: dict, campo: str):
    resultado = bloco.get("campos", {}).get(campo, {})
    valor = resultado.get("valor")
    if valor is not None and valor != "":
        return valor
    return resultado.get("valorSugerido")


def _data(valor) -> datetime | None:
    if not isinstance(valor, str):
        return None
    for formato in ("%d/%m/%Y", "%d%m%Y"):
        try:
            return datetime.strptime(valor.strip(), formato)
        except ValueError:
            continue
    return None


def _validacoes_cruzadas(blocos: dict[str, dict]) -> list[dict]:
    validacoes: list[dict] = []
    bloco_i = blocos.get("I", {})
    data_obito = _data(_valor_campo(bloco_i, "dataObito"))
    data_nascimento = _data(
        _valor_campo(bloco_i, "dataNascimento")
    )

    if data_obito and data_nascimento:
        coerente = data_nascimento <= data_obito
        validacoes.append(
            {
                "regra": "data-nascimento-anterior-ao-obito",
                "valida": coerente,
                "revisaoNecessaria": not coerente,
                "mensagem": (
                    "As datas de nascimento e óbito são coerentes."
                    if coerente
                    else "A data de nascimento é posterior à data do óbito."
                ),
            }
        )

    bloco_iv = blocos.get("IV", {})
    aplicabilidade_iv = bloco_iv.get("aplicabilidade", {})
    if aplicabilidade_iv:
        validacoes.append(
            {
                "regra": "aplicabilidade-bloco-iv",
                "valida": True,
                "revisaoNecessaria": bool(
                    aplicabilidade_iv.get("revisaoNecessaria", False)
                ),
                "mensagem": aplicabilidade_iv.get("motivo"),
            }
        )

    bloco_ix = blocos.get("IX", {})
    aplicabilidade_ix = bloco_ix.get("aplicabilidade", {})
    if aplicabilidade_ix.get("blocoIncompleto") or (
        aplicabilidade_ix.get("aplicavel")
        and not aplicabilidade_ix.get("preenchimentoCompleto", True)
    ):
        validacoes.append(
            {
                "regra": "preenchimento-completo-bloco-ix",
                "valida": False,
                "revisaoNecessaria": True,
                "mensagem": aplicabilidade_ix.get(
                    "motivoRevisao",
                    "O Bloco IX possui preenchimento parcial.",
                ),
            }
        )

    bloco_viii = blocos.get("VIII", {})
    aplicabilidade_viii = bloco_viii.get("aplicabilidade", {})
    if (
        aplicabilidade_viii.get("aplicavel")
        and not aplicabilidade_viii.get("preenchimentoCompleto", True)
    ):
        validacoes.append(
            {
                "regra": "preenchimento-completo-bloco-viii",
                "valida": False,
                "revisaoNecessaria": True,
                "mensagem": aplicabilidade_viii.get(
                    "motivoRevisao",
                    "O Bloco VIII possui preenchimento parcial.",
                ),
            }
        )

    for identificador, bloco in blocos.items():
        if bloco.get("processado", True):
            continue
        validacoes.append(
            {
                "regra": f"processamento-bloco-{identificador.lower()}",
                "valida": False,
                "revisaoNecessaria": True,
                "mensagem": bloco.get("erro", "Erro não identificado."),
            }
        )

    return validacoes


def _resumir(blocos: dict[str, dict], validacoes: list[dict]) -> dict:
    quantidade_campos = 0
    campos_automaticos = 0
    campos_com_sugestao = 0
    campos_para_revisao = 0
    campos_vazios = 0
    campos_com_erro: list[str] = []

    for identificador, bloco in blocos.items():
        for campo, resultado in bloco.get("campos", {}).items():
            quantidade_campos += 1
            caminho = f"{identificador}.{campo}"
            if resultado.get("erro"):
                campos_com_erro.append(caminho)
            if resultado.get("campoVazio") is True:
                campos_vazios += 1
            if resultado.get("revisaoNecessaria", False):
                campos_para_revisao += 1
            if resultado.get("valor") not in (None, ""):
                campos_automaticos += 1
            elif resultado.get("valorSugerido") not in (None, ""):
                campos_com_sugestao += 1

    blocos_com_erro = [
        identificador
        for identificador, bloco in blocos.items()
        if not bloco.get("processado", True)
    ]
    revisao_validacoes = sum(
        1
        for validacao in validacoes
        if validacao.get("revisaoNecessaria", False)
    )
    revisao_necessaria = bool(
        campos_para_revisao
        or campos_com_erro
        or blocos_com_erro
        or revisao_validacoes
    )

    return {
        "quantidadeBlocos": len(blocos),
        "blocosProcessados": len(blocos) - len(blocos_com_erro),
        "blocosComErro": blocos_com_erro,
        "quantidadeCampos": quantidade_campos,
        "camposAutomaticos": campos_automaticos,
        "camposComSugestao": campos_com_sugestao,
        "camposParaRevisao": campos_para_revisao,
        "camposVazios": campos_vazios,
        "camposComErro": campos_com_erro,
        "validacoesParaRevisao": revisao_validacoes,
        "revisaoNecessaria": revisao_necessaria,
    }


def _extrair_declaracao_obito_local(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    instante_inicial = datetime.now(timezone.utc)
    cronometro = perf_counter()
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    blocos = {
        identificador: _executar_bloco(
            identificador,
            nome,
            processador,
            imagem,
            metadados,
        )
        for identificador, nome, processador in PROCESSADORES_BLOCOS
    }
    validacoes = _validacoes_cruzadas(blocos)
    resumo = _resumir(blocos, validacoes)

    if resumo["blocosComErro"]:
        status = "processado_com_erros"
    elif resumo["revisaoNecessaria"]:
        status = "aguardando_revisao"
    else:
        status = "concluido_automaticamente"

    return {
        "tipoFormulario": metadados["tipoFormulario"],
        "versaoPipeline": "declaracao-obito-local-v1",
        "status": status,
        "alinhamento": metadados,
        "blocos": blocos,
        "validacoesCruzadas": validacoes,
        "resumo": resumo,
        "processamento": {
            "inicioUtc": instante_inicial.isoformat(),
            "duracaoSegundos": round(perf_counter() - cronometro, 3),
        },
    }


def _extrair_declaracao_obito_multimodal(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    instante_inicial = datetime.now(timezone.utc)
    cronometro = perf_counter()
    blocos, metadados, dados_ia = extrair_blocos_multimodais(
        conteudo,
        tipo_arquivo,
    )
    validacoes = _validacoes_cruzadas(blocos)
    resumo = _resumir(blocos, validacoes)
    return {
        "tipoFormulario": metadados["tipoFormulario"],
        "versaoPipeline": "declaracao-obito-multimodal-v1",
        "status": "aguardando_revisao",
        "alinhamento": metadados,
        "blocos": blocos,
        "validacoesCruzadas": validacoes,
        "resumo": resumo,
        "processamento": {
            "inicioUtc": instante_inicial.isoformat(),
            "duracaoSegundos": round(perf_counter() - cronometro, 3),
            **dados_ia,
        },
    }


def _variavel_verdadeira(nome: str, padrao: bool = False) -> bool:
    valor = os.getenv(nome)
    if valor is None:
        return padrao
    return valor.strip().lower() in {"1", "true", "sim", "yes", "on"}


def extrair_declaracao_obito(
    conteudo: bytes,
    tipo_arquivo: str,
) -> dict:
    """Seleciona IA multimodal ou OCR local sem mudar o contrato público."""
    modo = os.getenv("EPINOTIFY_EXTRACAO_MODE", "local").strip().lower()
    if modo not in {"local", "ia", "multimodal"}:
        raise ValueError(
            "EPINOTIFY_EXTRACAO_MODE deve ser 'local' ou 'ia'."
        )
    if modo == "local":
        return _extrair_declaracao_obito_local(conteudo, tipo_arquivo)

    try:
        return _extrair_declaracao_obito_multimodal(
            conteudo,
            tipo_arquivo,
        )
    except Exception as exception:
        if not _variavel_verdadeira(
            "EPINOTIFY_IA_FALLBACK_LOCAL",
            True,
        ):
            raise
        LOGGER.warning(
            "IA multimodal indisponível; acionando OCR local de contingência: %s",
            exception,
        )
        resultado = _extrair_declaracao_obito_local(
            conteudo,
            tipo_arquivo,
        )
        resultado["processamento"]["fallbackIaMultimodal"] = {
            "acionado": True,
            "motivo": str(exception),
        }
        return resultado
