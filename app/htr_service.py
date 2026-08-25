from threading import Lock

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

from app.bloco_identificacao_service import (
    normalizar_documento,
    recortar_bloco_i,
    recortar_campo_nome,
    recortar_campo_naturalidade,
    preprocessar_naturalidade,
)
from app.ocr_service import converter_para_imagem


NOME_MODELO = "microsoft/trocr-base-handwritten"

_processador = None
_modelo = None
_lock_modelo = Lock()


def obter_modelo():
    global _processador
    global _modelo

    if _processador is None or _modelo is None:
        with _lock_modelo:
            if _processador is None:
                _processador = (
                    TrOCRProcessor.from_pretrained(
                        NOME_MODELO,
                        local_files_only=True,
                    )
                )

            if _modelo is None:
                _modelo = (
                    VisionEncoderDecoderModel.from_pretrained(
                        NOME_MODELO,
                        local_files_only=True,
                    )
                )

                _modelo.eval()

    return _processador, _modelo


def preprocessar_nome_para_htr(
    campo_nome: object,
    proporcao_y_fim: float = 0.900,
    proporcao_y_inicio: float = 0.250,
    proporcao_x_inicio: float = 0.020,
    proporcao_x_fim: float = 0.980,
    saturacao_minima: int = 45,
):
    altura, largura = campo_nome.shape[:2]

    x1 = int(largura * proporcao_x_inicio)
    y1 = int(altura * proporcao_y_inicio)
    x2 = int(largura * proporcao_x_fim)
    y2 = int(
        altura * proporcao_y_fim
    )

    area_preenchimento = campo_nome[
        y1:y2,
        x1:x2,
    ]

    if area_preenchimento.size == 0:
        raise ValueError(
            "A área do campo Nome está vazia."
        )

    hsv = cv2.cvtColor(
        area_preenchimento,
        cv2.COLOR_BGR2HSV,
    )

    mascara_cor = cv2.inRange(
        hsv,
        (0, saturacao_minima, 0),
        (179, 255, 245),
    )

    quantidade, rotulos, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            mascara_cor,
            connectivity=8,
        )
    )

    mascara_limpa = mascara_cor * 0

    for indice in range(1, quantidade):
        area = estatisticas[
            indice,
            cv2.CC_STAT_AREA,
        ]

        # Preserva pontos e traços finos da escrita.
        if area >= 10:
            mascara_limpa[
                rotulos == indice
            ] = 255

    # Não aplica dilatação para não alterar
    # o formato original das letras.
    return cv2.bitwise_not(
        mascara_limpa
    )


def limpar_bordas_htr(
    imagem: object,
):
    altura, largura = imagem.shape[:2]

    invertida = cv2.bitwise_not(
        imagem
    )

    contornos, _ = cv2.findContours(
        invertida,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    regioes_validas = []

    for contorno in contornos:
        x, y, w, h = cv2.boundingRect(
            contorno
        )

        area = cv2.contourArea(
            contorno
        )

        linha_vertical = (
            w <= 5
            and h >= altura * 0.50
        )

        linha_horizontal = (
            h <= 4
            and w >= largura * 0.15
        )

        altura_suficiente = (
            h >= altura * 0.12
        )

        if (
            area >= 50
            and altura_suficiente
            and not linha_vertical
            and not linha_horizontal
        ):
            regioes_validas.append(
                (x, y, w, h)
            )

    if not regioes_validas:
        return imagem

    menor_x = min(
        regiao[0]
        for regiao in regioes_validas
    )

    menor_y = min(
        regiao[1]
        for regiao in regioes_validas
    )

    maior_x = max(
        regiao[0] + regiao[2]
        for regiao in regioes_validas
    )

    maior_y = max(
        regiao[1] + regiao[3]
        for regiao in regioes_validas
    )

    margem_horizontal = 25
    margem_vertical = 5

    menor_x = max(
        0,
        menor_x - margem_horizontal,
    )

    menor_y = max(
        0,
        menor_y - margem_vertical,
    )

    maior_x = min(
        largura,
        maior_x + margem_horizontal,
    )

    maior_y = min(
        altura,
        maior_y + margem_vertical,
    )

    return imagem[
        menor_y:maior_y,
        menor_x:maior_x,
    ]


def preparar_entrada_htr(
    conteudo: bytes,
    tipo_arquivo: str,
):
    imagem = converter_para_imagem(
        conteudo,
        tipo_arquivo,
    )

    documento, perspectiva_corrigida = (
        normalizar_documento(imagem)
    )

    bloco_i = recortar_bloco_i(
        documento
    )

    campo_nome = recortar_campo_nome(
        bloco_i
    )

    campo_processado = preprocessar_nome_para_htr(
        campo_nome
    )

    campo_processado = limpar_bordas_htr(
        campo_processado
    )

    return (
        campo_processado,
        perspectiva_corrigida,
    )

def preparar_entrada_naturalidade_htr(
    conteudo: bytes,
    tipo_arquivo: str,
):
    imagem = converter_para_imagem(
        conteudo,
        tipo_arquivo,
    )

    documento, perspectiva_corrigida = (
        normalizar_documento(imagem)
    )

    bloco_i = recortar_bloco_i(
        documento
    )

    campo_naturalidade = (
        recortar_campo_naturalidade(
            bloco_i
        )
    )

    campo_processado = (
        preprocessar_naturalidade(
            campo_naturalidade
        )
    )

    campo_processado = limpar_bordas_htr(
        campo_processado
    )

    return (
        campo_processado,
        perspectiva_corrigida,
    )


def reconhecer_naturalidade_manuscrita(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[str, bool]:
    campo_processado, perspectiva_corrigida = (
        preparar_entrada_naturalidade_htr(
            conteudo,
            tipo_arquivo,
        )
    )

    imagem_rgb = cv2.cvtColor(
        campo_processado,
        cv2.COLOR_GRAY2RGB,
    )

    imagem_pil = Image.fromarray(
        imagem_rgb
    )

    processador, modelo = obter_modelo()

    pixels = processador(
        images=imagem_pil,
        return_tensors="pt",
    ).pixel_values

    with torch.inference_mode():
        ids_gerados = modelo.generate(
            pixels,
            max_new_tokens=32,
            num_beams=4,
            early_stopping=True,
        )

    texto = processador.batch_decode(
        ids_gerados,
        skip_special_tokens=True,
    )[0]

    texto_limpo = " ".join(
        texto.split()
    )

    texto_limpo = texto_limpo.strip(
        " |()[]{}.,;:_-/\\"
    )

    return (
        texto_limpo,
        perspectiva_corrigida,
    )

def recortar_primeiro_nome_htr(
    imagem: object,
):
    altura, largura = imagem.shape[:2]

    # Identifica as colunas que contêm tinta.
    tinta = imagem < 128

    # Ignora a margem esquerda, onde ainda
    # pode existir uma linha do formulário.
    margem_esquerda = int(
        largura * 0.03
    )

    tinta[
        :,
        :margem_esquerda,
    ] = False

    colunas_com_tinta = np.any(
        tinta,
        axis=0,
    )

    posicoes = np.flatnonzero(
        colunas_com_tinta
    )

    if len(posicoes) == 0:
        return imagem

    inicio = int(posicoes[0])
    fim = int(posicoes[-1]) + 1

    # Um espaço grande entre colunas representa
    # a separação entre o primeiro e o segundo nome.
    espaco_minimo = max(
        18,
        int(largura * 0.025),
    )

    for anterior, atual in zip(
        posicoes[:-1],
        posicoes[1:],
    ):
        distancia = int(
            atual - anterior - 1
        )

        if distancia >= espaco_minimo:
            fim = int(anterior) + 1
            break

    margem = 15

    inicio = max(
        0,
        inicio - margem,
    )

    fim = min(
        largura,
        fim + margem,
    )

    altura_util = int(
        altura * 0.82
    )

    primeiro_nome = imagem[
        0:altura_util,
        inicio:fim,
    ]

    if primeiro_nome.size == 0:
        return imagem

    return primeiro_nome

def reconhecer_nome_manuscrito(
    conteudo: bytes | None = None,
    tipo_arquivo: str | None = None,
    *,
    campo_nome: object | None = None,
    proporcao_y_fim: float = 0.900,
    proporcao_saida_y_fim: float = 1.0,
    proporcao_y_inicio: float = 0.250,
    proporcao_x_inicio: float = 0.020,
    proporcao_x_fim: float = 0.980,
    saturacao_minima: int = 45,
) -> tuple[str, bool]:
    if campo_nome is None:
        if conteudo is None or tipo_arquivo is None:
            raise ValueError(
                "Informe o documento ou a imagem "
                "recortada do campo Nome."
            )

        campo_processado, perspectiva_corrigida = (
            preparar_entrada_htr(
                conteudo,
                tipo_arquivo,
            )
        )
    else:
        campo_processado = preprocessar_nome_para_htr(
            campo_nome,
            proporcao_y_fim=proporcao_y_fim,
            proporcao_y_inicio=proporcao_y_inicio,
            proporcao_x_inicio=proporcao_x_inicio,
            proporcao_x_fim=proporcao_x_fim,
            saturacao_minima=saturacao_minima,
        )

        if proporcao_saida_y_fim < 1.0:
            altura_processada = (
                campo_processado.shape[0]
            )
            campo_processado = campo_processado[
                :max(
                    1,
                    int(
                        altura_processada
                        * proporcao_saida_y_fim
                    ),
                ),
                :,
            ]

        campo_processado = limpar_bordas_htr(
            campo_processado
        )
        perspectiva_corrigida = False

    imagem_rgb = cv2.cvtColor(
        campo_processado,
        cv2.COLOR_GRAY2RGB,
    )

    imagem_pil = Image.fromarray(
        imagem_rgb
    )

    processador, modelo = obter_modelo()

    pixels = processador(
        images=imagem_pil,
        return_tensors="pt",
    ).pixel_values

    with torch.inference_mode():
        ids_gerados = modelo.generate(
            pixels,
            max_new_tokens=64,
            num_beams=4,
            early_stopping=True,
        )

    texto = processador.batch_decode(
        ids_gerados,
        skip_special_tokens=True,
    )[0]

    texto_limpo = " ".join(
        texto.split()
    )

    # Remove somente símbolos isolados
    # no começo ou final do nome.
    texto_limpo = texto_limpo.strip(
        " |()[]{}.,;:_-/\\"
    )

    return (
        texto_limpo,
        perspectiva_corrigida,
    )


def gerar_previsualizacao_entrada_htr(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
    campo_processado, perspectiva_corrigida = (
        preparar_entrada_htr(
            conteudo,
            tipo_arquivo,
        )
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_processado,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a "
            "pré-visualização da entrada HTR."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_primeiro_nome_htr(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
    campo_processado, perspectiva_corrigida = (
        preparar_entrada_htr(
            conteudo,
            tipo_arquivo,
        )
    )

    primeiro_nome = recortar_primeiro_nome_htr(
        campo_processado
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        primeiro_nome,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "do primeiro nome."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def reconhecer_primeiro_nome_manuscrito(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[str, bool]:
    campo_processado, perspectiva_corrigida = (
        preparar_entrada_htr(
            conteudo,
            tipo_arquivo,
        )
    )

    primeiro_nome = recortar_primeiro_nome_htr(
        campo_processado
    )

    imagem_rgb = cv2.cvtColor(
        primeiro_nome,
        cv2.COLOR_GRAY2RGB,
    )

    imagem_pil = Image.fromarray(
        imagem_rgb
    )

    processador, modelo = obter_modelo()

    pixels = processador(
        images=imagem_pil,
        return_tensors="pt",
    ).pixel_values

    with torch.inference_mode():
        ids_gerados = modelo.generate(
            pixels,
            max_new_tokens=32,
            num_beams=4,
            early_stopping=True,
        )

    texto = processador.batch_decode(
        ids_gerados,
        skip_special_tokens=True,
    )[0]

    texto_limpo = " ".join(
        texto.split()
    )

    texto_limpo = texto_limpo.strip(
        " |()[]{}.,;:_-/\\"
    )

    return (
        texto_limpo,
        perspectiva_corrigida,
    )

def reconhecer_candidatos_naturalidade(
    conteudo: bytes | None = None,
    tipo_arquivo: str | None = None,
    *,
    campo_naturalidade: object | None = None,
) -> tuple[list[str], bool]:
    if campo_naturalidade is None:
        if conteudo is None or tipo_arquivo is None:
            raise ValueError(
                "Informe o documento ou a imagem recortada "
                "do campo Naturalidade."
            )

        campo_processado, perspectiva_corrigida = (
            preparar_entrada_naturalidade_htr(
                conteudo,
                tipo_arquivo,
            )
        )
    else:
        campo_processado = preprocessar_naturalidade(
            campo_naturalidade
        )
        campo_processado = limpar_bordas_htr(
            campo_processado
        )
        perspectiva_corrigida = False

    imagem_rgb = cv2.cvtColor(
        campo_processado,
        cv2.COLOR_GRAY2RGB,
    )

    imagem_pil = Image.fromarray(
        imagem_rgb
    )

    processador, modelo = obter_modelo()

    pixels = processador(
        images=imagem_pil,
        return_tensors="pt",
    ).pixel_values

    with torch.inference_mode():
        ids_gerados = modelo.generate(
            pixels,
            max_new_tokens=32,
            num_beams=10,
            num_return_sequences=5,
            early_stopping=True,
        )

    textos = processador.batch_decode(
        ids_gerados,
        skip_special_tokens=True,
    )

    candidatos = []

    for texto in textos:
        texto_limpo = " ".join(
            texto.split()
        )

        texto_limpo = texto_limpo.strip(
            " |()[]{}.,;:_-/\\"
        )

        if (
            texto_limpo
            and texto_limpo
            not in candidatos
        ):
            candidatos.append(
                texto_limpo
            )

    return (
        candidatos,
        perspectiva_corrigida,
    )


def reconhecer_texto_com_vocabulario(
    imagem_processada: object,
    vocabulario: list[str],
    quantidade_candidatos: int = 3,
) -> list[str]:
    if not vocabulario:
        return []

    if len(imagem_processada.shape) == 2:
        imagem_rgb = cv2.cvtColor(
            imagem_processada,
            cv2.COLOR_GRAY2RGB,
        )
    else:
        imagem_rgb = cv2.cvtColor(
            imagem_processada,
            cv2.COLOR_BGR2RGB,
        )

    imagem_pil = Image.fromarray(imagem_rgb)
    processador, modelo = obter_modelo()
    tokenizador = processador.tokenizer
    token_final = (
        modelo.config.eos_token_id
        if modelo.config.eos_token_id is not None
        else tokenizador.eos_token_id
    )
    arvore: dict = {}

    for texto in dict.fromkeys(vocabulario):
        tokens = tokenizador(
            texto,
            add_special_tokens=False,
        ).input_ids

        if not tokens:
            continue

        no = arvore

        for token in [*tokens, token_final]:
            no = no.setdefault(int(token), {})

    def tokens_permitidos(
        _indice_lote: int,
        tokens_gerados: torch.Tensor,
    ) -> list[int]:
        prefixo = [
            int(token)
            for token in tokens_gerados.tolist()
        ]

        # Em modelos encoder-decoder o primeiro item é sempre o token
        # de início gerado internamente. Ele não pertence ao texto nem
        # à árvore construída com o vocabulário.
        if prefixo:
            prefixo = prefixo[1:]

        no = arvore

        for token in prefixo:
            proximo = no.get(token)

            if proximo is None:
                return [token_final]

            no = proximo

        permitidos = list(no)
        return permitidos or [token_final]

    pixels = processador(
        images=imagem_pil,
        return_tensors="pt",
    ).pixel_values
    quantidade = max(
        1,
        min(quantidade_candidatos, 5),
    )

    with torch.inference_mode():
        ids_gerados = modelo.generate(
            pixels,
            max_new_tokens=32,
            num_beams=max(5, quantidade),
            num_return_sequences=quantidade,
            early_stopping=True,
            prefix_allowed_tokens_fn=tokens_permitidos,
        )

    textos = processador.batch_decode(
        ids_gerados,
        skip_special_tokens=True,
    )
    candidatos = []

    for texto in textos:
        texto_limpo = " ".join(
            texto.split()
        ).strip(
            " |()[]{}.,;:_-/\\"
        )

        if texto_limpo and texto_limpo not in candidatos:
            candidatos.append(texto_limpo)

    return candidatos
