"""Adaptadores de provedores multimodais usados pelo EpiNotify.

Cada provedor devolve o mesmo modelo Pydantic. Isso permite trocar Gemini por
OpenAI somente por configuração, sem alterar o contrato da API do OCR.
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel


@dataclass(frozen=True)
class ResultadoProvedorIa:
    declaracao: BaseModel
    provedor: str
    modelo: str
    id_resposta: str | None = None
    tokens_entrada: int | None = None
    tokens_saida: int | None = None


def _item_openai(conteudo: bytes, tipo_arquivo: str) -> dict:
    codificado = base64.b64encode(conteudo).decode("ascii")
    if tipo_arquivo == "application/pdf":
        return {
            "type": "input_file",
            "filename": "declaracao-obito.pdf",
            "file_data": f"data:application/pdf;base64,{codificado}",
        }
    if tipo_arquivo in {"image/jpeg", "image/png"}:
        return {
            "type": "input_image",
            "image_url": f"data:{tipo_arquivo};base64,{codificado}",
            "detail": "original",
        }
    raise ValueError(
        "A IA multimodal aceita PDF, JPEG ou PNG para a Declaração de Óbito."
    )


def _extrair_openai(
    conteudo: bytes,
    tipo_arquivo: str,
    prompt: str,
    modelo_resposta: type[BaseModel],
) -> ResultadoProvedorIa:
    chave = os.getenv("OPENAI_API_KEY", "").strip()
    if not chave:
        raise RuntimeError(
            "OPENAI_API_KEY não foi configurada no servidor OCR."
        )

    try:
        from openai import OpenAI
    except ImportError as exception:
        raise RuntimeError(
            "A dependência 'openai' não está instalada. "
            "Execute pip install -r requirements-multimodal.txt."
        ) from exception

    modelo = os.getenv("OPENAI_MULTIMODAL_MODEL", "gpt-5.6").strip()
    tempo_limite = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "240"))
    cliente = OpenAI(api_key=chave, timeout=tempo_limite)
    resposta = cliente.responses.parse(
        model=modelo,
        store=False,
        reasoning={
            "effort": os.getenv("OPENAI_REASONING_EFFORT", "medium")
        },
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    _item_openai(conteudo, tipo_arquivo),
                ],
            }
        ],
        text_format=modelo_resposta,
    )
    declaracao = resposta.output_parsed
    if declaracao is None:
        raise RuntimeError(
            "A OpenAI não retornou uma declaração estruturada."
        )

    uso = getattr(resposta, "usage", None)
    return ResultadoProvedorIa(
        declaracao=declaracao,
        provedor="openai",
        modelo=modelo,
        id_resposta=getattr(resposta, "id", None),
        tokens_entrada=getattr(uso, "input_tokens", None),
        tokens_saida=getattr(uso, "output_tokens", None),
    )


def _extrair_gemini(
    conteudo: bytes,
    tipo_arquivo: str,
    prompt: str,
    modelo_resposta: type[BaseModel],
) -> ResultadoProvedorIa:
    if tipo_arquivo not in {
        "application/pdf",
        "image/jpeg",
        "image/png",
    }:
        raise ValueError(
            "A IA multimodal aceita PDF, JPEG ou PNG para a Declaração de Óbito."
        )

    chave = os.getenv("GEMINI_API_KEY", "").strip()
    if not chave:
        raise RuntimeError(
            "GEMINI_API_KEY não foi configurada no servidor OCR."
        )

    try:
        from google import genai
        from google.genai import errors, types
    except ImportError as exception:
        raise RuntimeError(
            "A dependência 'google-genai' não está instalada. "
            "Execute pip install -r requirements-multimodal.txt."
        ) from exception

    modelo_principal = os.getenv(
        "GEMINI_MULTIMODAL_MODEL",
        "gemini-3.6-flash",
    ).strip()
    modelos = [modelo_principal]
    for modelo_fallback in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.5-flash",
    ).split(","):
        modelo_fallback = modelo_fallback.strip()
        if modelo_fallback and modelo_fallback not in modelos:
            modelos.append(modelo_fallback)
    tempo_limite_ms = int(
        float(os.getenv("GEMINI_TIMEOUT_SECONDS", "240")) * 1000
    )
    cliente = genai.Client(
        api_key=chave,
        http_options=types.HttpOptions(timeout=tempo_limite_ms),
    )
    resolucoes = {
        "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
        "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
    }
    nome_resolucao = os.getenv(
        "GEMINI_MEDIA_RESOLUTION",
        "high",
    ).strip().lower()
    resolucao = resolucoes.get(nome_resolucao)
    if resolucao is None:
        disponiveis = ", ".join(sorted(resolucoes))
        raise ValueError(
            "GEMINI_MEDIA_RESOLUTION inválida: "
            f"'{nome_resolucao}'. Use: {disponiveis}."
        )
    resposta = None
    modelo_utilizado = modelo_principal
    for indice, modelo_candidato in enumerate(modelos):
        try:
            resposta = cliente.models.generate_content(
                model=modelo_candidato,
                contents=[
                    types.Part.from_bytes(
                        data=conteudo,
                        mime_type=tipo_arquivo,
                    ),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    # response_json_schema aceita o JSON Schema completo
                    # gerado pelo Pydantic, inclusive additionalProperties.
                    response_json_schema=(
                        modelo_resposta.model_json_schema()
                    ),
                    temperature=0,
                    # A DO possui dígitos manuscritos pequenos. O padrão do
                    # Gemini para PDF é resolução média; alta destina mais
                    # tokens visuais a datas e códigos.
                    media_resolution=resolucao,
                ),
            )
            modelo_utilizado = modelo_candidato
            break
        except errors.ServerError as exception:
            indisponivel = getattr(exception, "code", None) == 503
            ultimo = indice == len(modelos) - 1
            if not indisponivel or ultimo:
                raise

    if resposta is None:
        raise RuntimeError("O Gemini não retornou resposta.")
    declaracao = getattr(resposta, "parsed", None)
    if declaracao is not None:
        declaracao = modelo_resposta.model_validate(declaracao)
    elif getattr(resposta, "text", None):
        declaracao = modelo_resposta.model_validate_json(resposta.text)
    if declaracao is None:
        raise RuntimeError(
            "O Gemini não retornou uma declaração estruturada."
        )

    uso = getattr(resposta, "usage_metadata", None)
    return ResultadoProvedorIa(
        declaracao=declaracao,
        provedor="gemini",
        modelo=modelo_utilizado,
        id_resposta=getattr(resposta, "response_id", None),
        tokens_entrada=getattr(uso, "prompt_token_count", None),
        tokens_saida=getattr(uso, "candidates_token_count", None),
    )


PROVEDORES: dict[str, Callable[..., ResultadoProvedorIa]] = {
    "gemini": _extrair_gemini,
    "openai": _extrair_openai,
}


def extrair_com_provedor(
    conteudo: bytes,
    tipo_arquivo: str,
    prompt: str,
    modelo_resposta: type[BaseModel],
) -> ResultadoProvedorIa:
    nome = os.getenv("EPINOTIFY_IA_PROVIDER", "gemini").strip().lower()
    extrator = PROVEDORES.get(nome)
    if extrator is None:
        disponiveis = ", ".join(sorted(PROVEDORES))
        raise ValueError(
            f"EPINOTIFY_IA_PROVIDER inválido: '{nome}'. "
            f"Use um destes valores: {disponiveis}."
        )
    return extrator(conteudo, tipo_arquivo, prompt, modelo_resposta)
