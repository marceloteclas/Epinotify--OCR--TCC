import cv2
import numpy as np
import pytesseract


from app.digit_service import (
    classificar_oito_digitos,
    classificar_digitos_por_componentes,
    gerar_montagem_celulas_mnist,
    gerar_montagem_celulas_fixas,
    classificar_digitos_celulas_fixas,
)

from app.ocr_service import converter_para_imagem


# Coordenadas relativas do Bloco I na folha oficial da Declaração de Óbito.
# O uso de proporções mantém o recorte estável para PDFs e fotos em resoluções
# diferentes. As margens incluem o título do bloco para facilitar a validação.
BLOCO_I = {
    "x_inicio": 0.035,
    "y_inicio": 0.070,
    "x_fim": 0.965,
    "y_fim": 0.285,
}

CAMPO_NOME = {
    "x_inicio": 0.015,
    "y_inicio": 0.285,
    "x_fim": 0.985,
    "y_fim": 0.430,
}

CAMPO_DATA_OBITO = {
    "x_inicio": 0.120,
    "y_inicio": 0.140,
    "x_fim": 0.320,
    "y_fim": 0.300,
}

CAMPO_HORA = {
    "x_inicio": 0.315,
    "y_inicio": 0.140,
    "x_fim": 0.375,
    "y_fim": 0.300,
}

CAMPO_CARTAO_SUS = {
    "x_inicio": 0.365,
    "y_inicio": 0.140,
    "x_fim": 0.615,
    "y_fim": 0.300,
}

CAMPO_NATURALIDADE = {
    "x_inicio": 0.605,
    "y_inicio": 0.140,
    "x_fim": 0.850,
    "y_fim": 0.300,
}


def _ordenar_pontos(pontos: np.ndarray) -> np.ndarray:
    pontos = pontos.reshape(4, 2).astype(np.float32)
    ordenados = np.zeros((4, 2), dtype=np.float32)

    soma = pontos.sum(axis=1)
    diferenca = np.diff(pontos, axis=1).reshape(-1)

    ordenados[0] = pontos[np.argmin(soma)]  # superior esquerdo
    ordenados[2] = pontos[np.argmax(soma)]  # inferior direito
    ordenados[1] = pontos[np.argmin(diferenca)]  # superior direito
    ordenados[3] = pontos[np.argmax(diferenca)]  # inferior esquerdo
    return ordenados


def _corrigir_perspectiva(imagem: np.ndarray, pontos: np.ndarray) -> np.ndarray:
    superior_esquerdo, superior_direito, inferior_direito, inferior_esquerdo = (
        _ordenar_pontos(pontos)
    )

    largura = int(
        max(
            np.linalg.norm(inferior_direito - inferior_esquerdo),
            np.linalg.norm(superior_direito - superior_esquerdo),
        )
    )
    altura = int(
        max(
            np.linalg.norm(superior_direito - inferior_direito),
            np.linalg.norm(superior_esquerdo - inferior_esquerdo),
        )
    )

    destino = np.array(
        [[0, 0], [largura - 1, 0], [largura - 1, altura - 1], [0, altura - 1]],
        dtype=np.float32,
    )
    matriz = cv2.getPerspectiveTransform(
        np.array(
            [superior_esquerdo, superior_direito, inferior_direito, inferior_esquerdo]
        ),
        destino,
    )
    return cv2.warpPerspective(imagem, matriz, (largura, altura))


def normalizar_documento(imagem: np.ndarray) -> tuple[np.ndarray, bool]:
    """Localiza a folha e corrige a perspectiva; usa a original como fallback."""
    altura, largura = imagem.shape[:2]
    escala = min(1.0, 1400.0 / max(altura, largura))
    reduzida = cv2.resize(imagem, None, fx=escala, fy=escala)

    cinza = cv2.cvtColor(reduzida, cv2.COLOR_BGR2GRAY)
    cinza = cv2.GaussianBlur(cinza, (5, 5), 0)
    bordas = cv2.Canny(cinza, 50, 150)
    bordas = cv2.morphologyEx(
        bordas,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        iterations=2,
    )

    contornos, _ = cv2.findContours(
        bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    area_minima = reduzida.shape[0] * reduzida.shape[1] * 0.35

    for contorno in sorted(contornos, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(contorno) < area_minima:
            continue
        perimetro = cv2.arcLength(contorno, True)
        aproximacao = cv2.approxPolyDP(contorno, 0.02 * perimetro, True)
        if len(aproximacao) == 4:
            pontos_originais = aproximacao.reshape(4, 2) / escala
            return _corrigir_perspectiva(imagem, pontos_originais), True

    return imagem.copy(), False


def recortar_bloco_i(imagem: np.ndarray) -> np.ndarray:
    altura, largura = imagem.shape[:2]
    x1 = int(largura * BLOCO_I["x_inicio"])
    y1 = int(altura * BLOCO_I["y_inicio"])
    x2 = int(largura * BLOCO_I["x_fim"])
    y2 = int(altura * BLOCO_I["y_fim"])

    recorte = imagem[y1:y2, x1:x2]
    if recorte.size == 0:
        raise ValueError("Não foi possível recortar o Bloco I da imagem.")
    return recorte


def recortar_campo_nome(bloco_i: np.ndarray) -> np.ndarray:
    altura, largura = bloco_i.shape[:2]

    x1 = int(largura * CAMPO_NOME["x_inicio"])
    y1 = int(altura * CAMPO_NOME["y_inicio"])
    x2 = int(largura * CAMPO_NOME["x_fim"])
    y2 = int(altura * CAMPO_NOME["y_fim"])

    campo_nome = bloco_i[y1:y2, x1:x2]

    if campo_nome.size == 0:
        raise ValueError(
            "Não foi possível recortar o campo Nome do falecido."
        )

    return campo_nome

def recortar_campo_data_obito(
    bloco_i: np.ndarray,
) -> np.ndarray:
    altura, largura = bloco_i.shape[:2]

    x1 = int(
        largura
        * CAMPO_DATA_OBITO["x_inicio"]
    )

    y1 = int(
        altura
        * CAMPO_DATA_OBITO["y_inicio"]
    )

    x2 = int(
        largura
        * CAMPO_DATA_OBITO["x_fim"]
    )

    y2 = int(
        altura
        * CAMPO_DATA_OBITO["y_fim"]
    )

    campo_data = bloco_i[
        y1:y2,
        x1:x2,
    ]

    if campo_data.size == 0:
        raise ValueError(
            "Não foi possível recortar "
            "o campo Data do óbito."
        )

    return campo_data

def recortar_campo_hora(
    bloco_i: np.ndarray,
) -> np.ndarray:
    altura, largura = bloco_i.shape[:2]

    x1 = int(
        largura
        * CAMPO_HORA["x_inicio"]
    )

    y1 = int(
        altura
        * CAMPO_HORA["y_inicio"]
    )

    x2 = int(
        largura
        * CAMPO_HORA["x_fim"]
    )

    y2 = int(
        altura
        * CAMPO_HORA["y_fim"]
    )

    campo_hora = bloco_i[
        y1:y2,
        x1:x2,
    ]

    if campo_hora.size == 0:
        raise ValueError(
            "Não foi possível recortar "
            "o campo Hora do óbito."
        )

    return campo_hora

def recortar_campo_cartao_sus(
    bloco_i: np.ndarray,
) -> np.ndarray:
    altura, largura = bloco_i.shape[:2]

    x1 = int(
        largura
        * CAMPO_CARTAO_SUS["x_inicio"]
    )

    y1 = int(
        altura
        * CAMPO_CARTAO_SUS["y_inicio"]
    )

    x2 = int(
        largura
        * CAMPO_CARTAO_SUS["x_fim"]
    )

    y2 = int(
        altura
        * CAMPO_CARTAO_SUS["y_fim"]
    )

    campo_cartao_sus = bloco_i[
        y1:y2,
        x1:x2,
    ]

    if campo_cartao_sus.size == 0:
        raise ValueError(
            "Não foi possível recortar "
            "o campo Cartão SUS."
        )

    return campo_cartao_sus


def _extrair_mascara_tinta_numerica(
    area_numeros: np.ndarray,
    *,
    area_minima: int = 8,
    reforcar_tracos: bool = False,
    usar_cor: bool | None = None,
) -> np.ndarray:
    """Separa a escrita do formulário sem depender da cor da caneta.

    A máscara por saturação continua sendo preferida para tinta azul ou
    vermelha, pois elimina naturalmente a impressão preta. Quando a escrita
    tem pouca saturação (caneta preta ou digitalização em tons de cinza), a
    função usa limiarização adaptativa e remove somente linhas muito longas
    da grade. O retorno contém tinta branca sobre fundo preto.
    """
    if area_numeros.size == 0:
        raise ValueError("A área numérica está vazia.")

    hsv = cv2.cvtColor(area_numeros, cv2.COLOR_BGR2HSV)
    mascara_cor = cv2.inRange(
        hsv,
        np.array([0, 45, 0], dtype=np.uint8),
        np.array([179, 255, 245], dtype=np.uint8),
    )
    cinza_original = cv2.cvtColor(
        area_numeros,
        cv2.COLOR_BGR2GRAY,
    )
    pixels_escuros = cinza_original < 190
    proporcao_cor_nos_pixels_escuros = float(
        np.count_nonzero(
            (mascara_cor > 0) & pixels_escuros
        )
    ) / max(int(np.count_nonzero(pixels_escuros)), 1)

    # Digitalizações de caneta preta podem apresentar franjas coloridas
    # nas bordas dos traços. A proporção relativa evita confundir esse
    # ruído cromático com uma escrita realmente azul ou vermelha.
    if usar_cor is None:
        usar_cor = proporcao_cor_nos_pixels_escuros >= 0.40

    if usar_cor:
        mascara = mascara_cor
    else:
        cinza = cinza_original
        cinza = cv2.GaussianBlur(cinza, (3, 3), 0)
        mascara = cv2.threshold(
            cinza,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        altura, largura = mascara.shape[:2]
        linhas_horizontais = cv2.morphologyEx(
            mascara,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (max(25, int(largura * 0.28)), 1),
            ),
        )
        mascara = cv2.subtract(mascara, linhas_horizontais)

    quantidade, rotulos, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            mascara,
            connectivity=8,
        )
    )
    mascara_limpa = np.zeros_like(mascara)

    for indice in range(1, quantidade):
        if estatisticas[indice, cv2.CC_STAT_AREA] >= area_minima:
            mascara_limpa[rotulos == indice] = 255

    if reforcar_tracos:
        mascara_limpa = cv2.dilate(
            mascara_limpa,
            np.ones((2, 2), dtype=np.uint8),
            iterations=1,
        )

    return mascara_limpa


def _remover_divisorias_laterais(
    mascara: np.ndarray,
    *,
    margem_relativa: float = 0.03,
    largura_maxima: int = 7,
) -> np.ndarray:
    """Remove somente bordas verticais nas extremidades do recorte."""
    resultado = mascara.copy()
    contornos, _ = cv2.findContours(
        resultado,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    altura, largura = resultado.shape[:2]

    for contorno in contornos:
        x, _, w, h = cv2.boundingRect(contorno)
        linha_lateral = (
            (
                x <= largura * margem_relativa
                or x + w >= largura * (1.0 - margem_relativa)
            )
            and w <= largura_maxima
            and h >= altura * 0.50
        )

        if linha_lateral:
            cv2.drawContours(
                resultado,
                [contorno],
                -1,
                0,
                thickness=-1,
            )

    return resultado

def preprocessar_data_obito(
    campo_data: np.ndarray,
    reforcar_tracos: bool = True,
) -> np.ndarray:
    altura, largura = campo_data.shape[:2]

    # Remove o rótulo superior e as bordas laterais.
    # Alguns preenchimentos começam encostados na borda esquerda.
    # O mapa alinhado já delimita o campo, portanto não descartamos
    # essa faixa antes de dividir a data em oito células.
    x1 = 0
    y1 = int(altura * 0.300)
    x2 = int(largura * 0.980)
    y2 = int(altura * 0.980)

    area_numeros = campo_data[
        y1:y2,
        x1:x2,
    ]

    if area_numeros.size == 0:
        raise ValueError(
            "A área numérica da Data "
            "do óbito está vazia."
        )

    mascara_saida = _extrair_mascara_tinta_numerica(
        area_numeros,
        area_minima=8,
        reforcar_tracos=reforcar_tracos,
    )
    mascara_saida = _remover_divisorias_laterais(
        mascara_saida,
        largura_maxima=7,
    )

    return cv2.bitwise_not(mascara_saida)

def recortar_campo_naturalidade(
    bloco_i: np.ndarray,
) -> np.ndarray:
    altura, largura = bloco_i.shape[:2]

    x1 = int(
        largura
        * CAMPO_NATURALIDADE["x_inicio"]
    )

    y1 = int(
        altura
        * CAMPO_NATURALIDADE["y_inicio"]
    )

    x2 = int(
        largura
        * CAMPO_NATURALIDADE["x_fim"]
    )

    y2 = int(
        altura
        * CAMPO_NATURALIDADE["y_fim"]
    )

    campo_naturalidade = bloco_i[
        y1:y2,
        x1:x2,
    ]

    if campo_naturalidade.size == 0:
        raise ValueError(
            "Não foi possível recortar "
            "o campo Naturalidade."
        )

    return campo_naturalidade


def preprocessar_hora(
    campo_hora: np.ndarray,
    reforcar_tracos: bool = False,
) -> np.ndarray:
    altura, largura = campo_hora.shape[:2]

    # Remove o rótulo superior e mantém
    # a região onde os números foram escritos.
    # Preserva o primeiro algarismo quando ele foi escrito sobre a
    # divisória entre Data e Hora; linhas laterais são removidas abaixo.
    x1 = 0
    y1 = int(altura * 0.350)
    # Aceita tanto HH quanto HH:MM.
    x2 = int(largura * 0.980)
    y2 = int(altura * 0.980)

    area_numeros = campo_hora[
        y1:y2,
        x1:x2,
    ]

    if area_numeros.size == 0:
        raise ValueError(
            "A área numérica da Hora "
            "do óbito está vazia."
        )

    mascara_limpa = _extrair_mascara_tinta_numerica(
        area_numeros,
        area_minima=8,
        reforcar_tracos=reforcar_tracos,
    )
    mascara_limpa = _remover_divisorias_laterais(
        mascara_limpa,
        largura_maxima=6,
    )

    return cv2.bitwise_not(mascara_limpa)

def preprocessar_campo_nome(
    campo_nome: np.ndarray,
) -> np.ndarray:
    altura, largura = campo_nome.shape[:2]

    # Mantém somente a região interna do campo.
    x1 = int(largura * 0.020)
    y1 = int(altura * 0.250)
    x2 = int(largura * 0.980)
    y2 = int(altura * 0.900)

    area_preenchimento = campo_nome[
        y1:y2,
        x1:x2,
    ]

    # HSV facilita separar tinta colorida da impressão preta.
    hsv = cv2.cvtColor(
        area_preenchimento,
        cv2.COLOR_BGR2HSV,
    )

    # Seleciona pixels com cor perceptível e descarta o fundo claro.
    mascara_cor = cv2.inRange(
        hsv,
        np.array([0, 45, 0], dtype=np.uint8),
        np.array([179, 255, 245], dtype=np.uint8),
    )

    # Remove pequenos pontos isolados.
    quantidade, rotulos, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            mascara_cor,
            connectivity=8,
        )
    )

    mascara_limpa = np.zeros_like(
        mascara_cor
    )

    for indice in range(1, quantidade):
        area = estatisticas[
            indice,
            cv2.CC_STAT_AREA,
        ]

        if area >= 20:
            mascara_limpa[
                rotulos == indice
            ] = 255

    # Reforça levemente os traços.
    mascara_limpa = cv2.dilate(
        mascara_limpa,
        np.ones((2, 2), dtype=np.uint8),
        iterations=1,
    )

    # Tesseract espera texto escuro sobre fundo claro.
    return cv2.bitwise_not(
        mascara_limpa
    )

def preprocessar_cartao_sus(
    campo_cartao_sus: np.ndarray,
    reforcar_tracos: bool = False,
) -> np.ndarray:
    altura, largura = (
        campo_cartao_sus.shape[:2]
    )

    # Preserva o primeiro dígito, que está
    # próximo da borda esquerda.
    x1 = 0
    y1 = int(altura * 0.420)
    # Mantém a largura completa da grade de 15 posições. Cortar os
    # últimos 4% deslocava todas as divisões e mutilava o último dígito.
    x2 = int(largura * 0.995)
    y2 = int(altura * 0.980)

    area_numeros = campo_cartao_sus[
        y1:y2,
        x1:x2,
    ]

    if area_numeros.size == 0:
        raise ValueError(
            "A área numérica do Cartão "
            "SUS está vazia."
        )

    mascara_limpa = _extrair_mascara_tinta_numerica(
        area_numeros,
        area_minima=6,
        reforcar_tracos=reforcar_tracos,
    )
    mascara_limpa = _remover_divisorias_laterais(
        mascara_limpa,
        margem_relativa=0.02,
        largura_maxima=7,
    )

    return cv2.bitwise_not(mascara_limpa)


def preprocessar_grade_numerica(
    campo: np.ndarray,
    reforcar_tracos: bool = False,
) -> np.ndarray:
    """Prepara grades numéricas dos Blocos II e III.

    Esses campos possuem a escrita imediatamente abaixo da borda superior.
    Reutilizar o corte vertical do Cartão SUS removia o topo dos algarismos.
    """
    altura, largura = campo.shape[:2]
    area_numeros = campo[
        0:max(1, int(altura * 0.55)),
        0:max(1, int(largura * 0.995)),
    ]

    if area_numeros.size == 0:
        raise ValueError("A área da grade numérica está vazia.")

    mascara_limpa = _extrair_mascara_tinta_numerica(
        area_numeros,
        area_minima=4,
        reforcar_tracos=reforcar_tracos,
    )
    mascara_limpa = _remover_divisorias_laterais(
        mascara_limpa,
        margem_relativa=0.02,
        largura_maxima=7,
    )

    return cv2.bitwise_not(mascara_limpa)


def preprocessar_naturalidade(
    campo_naturalidade: np.ndarray,
) -> np.ndarray:
    altura, largura = (
        campo_naturalidade.shape[:2]
    )

    # Remove o rótulo superior,
    # o texto auxiliar inferior
    # e as bordas laterais.
    x1 = int(largura * 0.020)
    y1 = int(altura * 0.350)
    x2 = int(largura * 0.900)
    y2 = int(altura * 0.950)

    area_preenchimento = (
        campo_naturalidade[
            y1:y2,
            x1:x2,
        ]
    )

    if area_preenchimento.size == 0:
        raise ValueError(
            "A área de preenchimento "
            "da Naturalidade está vazia."
        )

    azul, verde, vermelho = cv2.split(
    area_preenchimento
)

    azul_16 = azul.astype(
        np.int16
    )

    verde_16 = verde.astype(
        np.int16
    )

    vermelho_16 = vermelho.astype(
        np.int16
    )

    # A tinta é considerada azul quando
    # o canal azul supera os demais canais.
    predominio_azul = (
        (azul_16 - vermelho_16 >= 4)
        & (azul_16 - verde_16 >= 2)
    )
    # Evita selecionar regiões quase brancas.
    pixel_visivel = (
        np.minimum.reduce(
            [
                azul,
                verde,
                vermelho,
            ]
        ) < 245
    )

    mascara_cor = (
        predominio_azul
        & pixel_visivel
    ).astype(
        np.uint8
    ) * 255

    quantidade, rotulos, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            mascara_cor,
            connectivity=8,
        )
    )

    mascara_limpa = np.zeros_like(
        mascara_cor
    )

    altura_mascara = mascara_cor.shape[0]

    for indice in range(1, quantidade):
        area = estatisticas[
            indice,
            cv2.CC_STAT_AREA,
        ]

        y = estatisticas[
            indice,
            cv2.CC_STAT_TOP,
        ]

        h = estatisticas[
            indice,
            cv2.CC_STAT_HEIGHT,
        ]

        fragmento_superior = (
            y <= 2
            and y + h
            <= altura_mascara * 0.18
        )

        if (
            area >= 10
            and not fragmento_superior
        ):
            mascara_limpa[
                rotulos == indice
            ] = 255
    # TrOCR espera texto escuro
    # sobre fundo claro.
    return cv2.bitwise_not(
        mascara_limpa
    )

def gerar_previsualizacao_bloco_i(
    conteudo: bytes, tipo_arquivo: str
) -> tuple[bytes, bool]:
    imagem = converter_para_imagem(conteudo, tipo_arquivo)
    documento, perspectiva_corrigida = normalizar_documento(imagem)
    recorte = recortar_bloco_i(documento)

    sucesso, codificada = cv2.imencode(
        ".jpg", recorte, [cv2.IMWRITE_JPEG_QUALITY, 92]
    )
    if not sucesso:
        raise ValueError("Não foi possível gerar a pré-visualização do Bloco I.")

    return codificada.tobytes(), perspectiva_corrigida

def gerar_previsualizacao_campo_nome(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
    imagem = converter_para_imagem(
        conteudo,
        tipo_arquivo,
    )

    documento, perspectiva_corrigida = normalizar_documento(
        imagem
    )

    bloco_i = recortar_bloco_i(
        documento
    )

    campo_nome = recortar_campo_nome(
        bloco_i
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_nome,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem do campo Nome."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_cartao_sus(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_cartao_sus = (
        recortar_campo_cartao_sus(
            bloco_i
        )
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_cartao_sus,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar "
            "a imagem do Cartão SUS."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_nome_preprocessado(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_processado = preprocessar_campo_nome(
        campo_nome
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_processado,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "pré-processada do campo Nome."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_cartao_sus_preprocessado(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_cartao_sus = (
        recortar_campo_cartao_sus(
            bloco_i
        )
    )

    cartao_processado = (
        preprocessar_cartao_sus(
            campo_cartao_sus,
            reforcar_tracos=False,
        )
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        cartao_processado,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar "
            "a imagem pré-processada "
            "do Cartão SUS."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_naturalidade_preprocessada(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    naturalidade_processada = (
        preprocessar_naturalidade(
            campo_naturalidade
        )
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        naturalidade_processada,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar "
            "a imagem pré-processada "
            "da Naturalidade."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_celulas_cartao_sus(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_cartao_sus = (
        recortar_campo_cartao_sus(
            bloco_i
        )
    )

    cartao_processado = (
        preprocessar_cartao_sus(
            campo_cartao_sus,
            reforcar_tracos=False,
        )
    )

    montagem = gerar_montagem_celulas_fixas(
        cartao_processado,
        quantidade_celulas=15,
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        montagem,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar "
            "a montagem das células "
            "do Cartão SUS."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_naturalidade(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_naturalidade,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar "
            "a imagem da Naturalidade."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def reconhecer_nome_falecido(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[str, bool]:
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

    campo_processado = preprocessar_campo_nome(
        campo_nome
    )

    # Aumenta a imagem para facilitar a leitura das letras.
    ampliada = cv2.resize(
        campo_processado,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC,
    )

    # Adiciona espaço branco em volta da escrita.
    ampliada = cv2.copyMakeBorder(
        ampliada,
        30,
        30,
        30,
        30,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    texto = pytesseract.image_to_string(
        ampliada,
        lang="por",
        config="--oem 1 --psm 7",
    )

    texto_limpo = " ".join(
        texto.split()
    )

    return (
        texto_limpo,
        perspectiva_corrigida,
    )

def gerar_previsualizacao_data_obito(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_data = recortar_campo_data_obito(
        bloco_i
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_data,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "do campo Data do óbito."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_hora(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_hora = recortar_campo_hora(
        bloco_i
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_hora,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "do campo Hora do óbito."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_data_obito_preprocessada(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_data = recortar_campo_data_obito(
        bloco_i
    )

    campo_processado = preprocessar_data_obito(
        campo_data
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        campo_processado,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "pré-processada da Data do óbito."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def gerar_previsualizacao_hora_preprocessada(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_hora = recortar_campo_hora(
        bloco_i
    )

    hora_processada = preprocessar_hora(
        campo_hora,
        reforcar_tracos=False,
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        hora_processada,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "pré-processada da Hora."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def reconhecer_celula_numerica(
    celula: np.ndarray,
) -> str:
    invertida = cv2.bitwise_not(
        celula
    )

    contornos, _ = cv2.findContours(
        invertida,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    contornos_validos = [
        contorno
        for contorno in contornos
        if cv2.contourArea(contorno) >= 8
    ]

    if not contornos_validos:
        return ""

    # Mantém o maior componente da célula,
    # que deve corresponder ao dígito manuscrito.
    maior_contorno = max(
        contornos_validos,
        key=cv2.contourArea,
    )

    x, y, w, h = cv2.boundingRect(
        maior_contorno
    )

    digito = celula[
        y:y + h,
        x:x + w,
    ]

    digito = cv2.copyMakeBorder(
        digito,
        20,
        20,
        20,
        20,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    digito = cv2.resize(
        digito,
        None,
        fx=4.0,
        fy=4.0,
        interpolation=cv2.INTER_CUBIC,
    )

    texto = pytesseract.image_to_string(
        digito,
        lang="por",
        config=(
            "--oem 1 --psm 10 "
            "-c tessedit_char_whitelist=0123456789"
        ),
    )

    numeros = "".join(
        caractere
        for caractere in texto
        if caractere.isdigit()
    )

    if not numeros:
        return ""

    return numeros[0]

def reconhecer_oito_digitos(
    imagem: np.ndarray,
) -> list[str]:
    _, largura = imagem.shape[:2]

    resultado = []

    for indice in range(8):
        x1 = round(
            largura * indice / 8
        )

        x2 = round(
            largura * (indice + 1) / 8
        )

        celula = imagem[
            :,
            x1:x2,
        ]

        digito = reconhecer_celula_numerica(
            celula
        )

        resultado.append(
            digito if digito else "?"
        )

    return resultado

def reconhecer_data_obito(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[dict, bool]:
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

    campo_data = recortar_campo_data_obito(
        bloco_i
    )

    campo_processado = preprocessar_data_obito(
        campo_data
    )

    digitos_por_posicao = reconhecer_oito_digitos(
        campo_processado
    )

    digitos = "".join(
        digitos_por_posicao
    ) 

    data_formatada = None
    data_valida = False

    if (
        len(digitos) == 8
        and "?" not in digitos
    ):
        dia = digitos[0:2]
        mes = digitos[2:4]
        ano = digitos[4:8]

        data_formatada = (
            dia
            + "/"
            + mes
            + "/"
            + ano
        )

        try:
            from datetime import datetime

            datetime.strptime(
                data_formatada,
                "%d/%m/%Y",
            )

            data_valida = True

        except ValueError:
            data_valida = False

    resultado = {
        "digitosPorPosicao": digitos_por_posicao,
        "digitosReconhecidos": digitos,
        "dataFormatada": data_formatada,
        "dataValida": data_valida,
    }
    return (
        resultado,
        perspectiva_corrigida,
    )

def gerar_previsualizacao_segmentacao_data_obito(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_data = recortar_campo_data_obito(
        bloco_i
    )

    campo_processado = preprocessar_data_obito(
        campo_data
    )

    visualizacao = cv2.cvtColor(
        campo_processado,
        cv2.COLOR_GRAY2BGR,
    )

    altura, largura = visualizacao.shape[:2]

    for indice in range(1, 8):
        x = round(
            largura * indice / 8
        )

        cv2.line(
            visualizacao,
            (x, 0),
            (x, altura - 1),
            (0, 0, 255),
            thickness=2,
        )

    for indice in range(8):
        x1 = round(
            largura * indice / 8
        )

        cv2.putText(
            visualizacao,
            str(indice + 1),
            (x1 + 5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            thickness=1,
        )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        visualizacao,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a "
            "segmentação da Data do óbito."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def selecionar_data_plausivel(
    predicoes: list[dict],
    ano_minimo: int = 1900,
) -> dict | None:
    from datetime import date, datetime
    from itertools import product
    from math import exp, log

    alternativas_por_posicao = [
        predicao["alternativas"]
        for predicao in predicoes
    ]

    hoje = date.today()
    melhor_resultado = None
    melhor_pontuacao = float("-inf")

    for combinacao in product(
        *alternativas_por_posicao
    ):
        digitos = "".join(
            alternativa["digito"]
            for alternativa in combinacao
        )

        if (
            len(digitos) != 8
            or not digitos.isdigit()
        ):
            continue

        data_formatada = (
            digitos[0:2]
            + "/"
            + digitos[2:4]
            + "/"
            + digitos[4:8]
        )

        try:
            data_candidata = datetime.strptime(
                data_formatada,
                "%d/%m/%Y",
            ).date()

        except ValueError:
            continue

        if data_candidata.year < ano_minimo:
            continue

        if data_candidata > hoje:
            continue

        pontuacao = sum(
            log(
                max(
                    alternativa["confianca"],
                    1e-12,
                )
            )
            for alternativa in combinacao
        )

        if pontuacao > melhor_pontuacao:
            confianca_geometrica = exp(
                pontuacao / len(combinacao)
            )

            melhor_pontuacao = pontuacao

            melhor_resultado = {
                "digitos": digitos,
                "dataFormatada": data_formatada,
                "confiancaCombinada": round(
                    confianca_geometrica,
                    4,
                ),
                "escolhas": [
                    {
                        "posicao": indice + 1,
                        "digito": alternativa[
                            "digito"
                        ],
                        "confianca": alternativa[
                            "confianca"
                        ],
                    }
                    for indice, alternativa
                    in enumerate(combinacao)
                ],
            }

    return melhor_resultado


def selecionar_hora_plausivel(
    predicoes: list[dict],
) -> dict | None:
    from itertools import product
    from math import exp, log

    alternativas_por_posicao = [
        predicao["alternativas"]
        for predicao in predicoes
    ]

    melhor_resultado = None
    melhor_pontuacao = float("-inf")

    for combinacao in product(
        *alternativas_por_posicao
    ):
        digitos = "".join(
            alternativa["digito"]
            for alternativa in combinacao
        )

        if (
            len(digitos) not in {2, 4}
            or not digitos.isdigit()
        ):
            continue

        hora = int(digitos[0:2])
        minuto = (
            int(digitos[2:4])
            if len(digitos) == 4
            else None
        )

        if not 0 <= hora <= 23:
            continue

        if (
            minuto is not None
            and not 0 <= minuto <= 59
        ):
            continue

        pontuacao = sum(
            log(
                max(
                    alternativa["confianca"],
                    1e-12,
                )
            )
            for alternativa in combinacao
        )

        if pontuacao > melhor_pontuacao:
            melhor_pontuacao = pontuacao

            melhor_resultado = {
                "digitos": digitos,
                "hora": hora,
                "minuto": minuto,
                "horaFormatada": (
                    (
                        digitos[0:2]
                        + ":"
                        + digitos[2:4]
                    )
                    if len(digitos) == 4
                    else digitos + ":00"
                ),
                "confiancaCombinada": round(
                    exp(
                        pontuacao
                        / len(combinacao)
                    ),
                    4,
                ),
                "escolhas": [
                    {
                        "posicao": indice + 1,
                        "digito": alternativa[
                            "digito"
                        ],
                        "confianca": alternativa[
                            "confianca"
                        ],
                    }
                    for indice, alternativa
                    in enumerate(combinacao)
                ],
            }

    return melhor_resultado

def reconhecer_data_obito_cnn(
    conteudo: bytes | None = None,
    tipo_arquivo: str | None = None,
    *,
    campo_data: np.ndarray | None = None,
    campo_processado: np.ndarray | None = None,
) -> tuple[dict, bool]:
    if campo_data is None and campo_processado is None:
        if conteudo is None or tipo_arquivo is None:
            raise ValueError(
                "Informe o documento ou a imagem "
                "recortada da Data do óbito."
            )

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

        campo_data = recortar_campo_data_obito(
            bloco_i
        )
    else:
        perspectiva_corrigida = False

    if campo_processado is None:
        campo_processado = preprocessar_data_obito(
            campo_data,
            reforcar_tracos=False,
        )

    predicoes_fixas = classificar_oito_digitos(
        campo_processado
    )
    candidatos_segmentacao = []
    melhor_data_fixa = selecionar_data_plausivel(
        predicoes_fixas,
        ano_minimo=1900,
    )

    if melhor_data_fixa is not None:
        candidatos_segmentacao.append(
            (
                "celulas-fixas",
                predicoes_fixas,
                melhor_data_fixa,
            )
        )

    # Avalia sempre a segmentação pela tinta. Uma leitura incorreta da
    # grade fixa também pode formar uma data de calendário válida; nesse
    # caso, ficar apenas com a primeira estratégia mascara o erro.
    try:
        predicoes_componentes = (
            classificar_digitos_por_componentes(
                campo_processado,
                quantidade_esperada=8,
            )
        )
        melhor_data_componentes = selecionar_data_plausivel(
            predicoes_componentes,
            ano_minimo=1900,
        )

        if melhor_data_componentes is not None:
            candidatos_segmentacao.append(
                (
                    "componentes",
                    predicoes_componentes,
                    melhor_data_componentes,
                )
            )
    except ValueError:
        pass

    if candidatos_segmentacao:
        (
            estrategia_segmentacao,
            predicoes,
            melhor_data,
        ) = max(
            candidatos_segmentacao,
            # Quando as duas leituras praticamente empatam, prefere os
            # componentes reais de tinta à divisão geométrica da grade.
            # Isso evita que uma divisória interna seja lida como "1".
            key=lambda candidato: (
                candidato[2]["confiancaCombinada"]
                + (0.005 if candidato[0] == "componentes" else 0.0)
            ),
        )
    else:
        estrategia_segmentacao = "celulas-fixas"
        predicoes = predicoes_fixas
        melhor_data = None

    digitos_predicao_direta = "".join(
        item["digito"]
        for item in predicoes
    )

    data_predicao_direta = (
        digitos_predicao_direta[0:2]
        + "/"
        + digitos_predicao_direta[2:4]
        + "/"
        + digitos_predicao_direta[4:8]
    )

    confiancas_diretas = [
        item["confianca"]
        for item in predicoes
    ]

    confianca_media_direta = (
        sum(confiancas_diretas)
        / len(confiancas_diretas)
    )

    if melhor_data is None:
        resultado = {
            "predicoes": predicoes,
            "digitosPredicaoDireta": (
                digitos_predicao_direta
            ),
            "dataPredicaoDireta": (
                data_predicao_direta
            ),
            "digitosReconhecidos": (
                digitos_predicao_direta
            ),
            "dataFormatada": None,
            "dataValida": False,
            "ajustePorRegrasDeData": False,
            "estrategiaSegmentacao": (
                estrategia_segmentacao
            ),
            "posicoesAjustadas": [],
            "confiancaMediaPredicaoDireta": round(
                confianca_media_direta,
                4,
            ),
        }

        return (
            resultado,
            perspectiva_corrigida,
        )

    escolhas = melhor_data["escolhas"]

    posicoes_ajustadas = [
        indice + 1
        for indice, escolha
        in enumerate(escolhas)
        if escolha["digito"]
        != predicoes[indice]["digito"]
    ]

    resultado = {
        "predicoes": predicoes,
        "digitosPredicaoDireta": (
            digitos_predicao_direta
        ),
        "dataPredicaoDireta": (
            data_predicao_direta
        ),
        "digitosReconhecidos": (
            melhor_data["digitos"]
        ),
        "dataFormatada": (
            melhor_data["dataFormatada"]
        ),
        "dataValida": True,
        "ajustePorRegrasDeData": (
            len(posicoes_ajustadas) > 0
        ),
        "estrategiaSegmentacao": (
            estrategia_segmentacao
        ),
        "posicoesAjustadas": (
            posicoes_ajustadas
        ),
        "confiancaMediaPredicaoDireta": round(
            confianca_media_direta,
            4,
        ),
        "confiancaCombinadaData": (
            melhor_data["confiancaCombinada"]
        ),
    }

    return (
        resultado,
        perspectiva_corrigida,
    )

def reconhecer_hora_cnn(
    conteudo: bytes | None = None,
    tipo_arquivo: str | None = None,
    *,
    campo_hora: np.ndarray | None = None,
) -> tuple[dict, bool]:
    if campo_hora is None:
        if conteudo is None or tipo_arquivo is None:
            raise ValueError(
                "Informe o documento ou a imagem "
                "recortada da Hora do óbito."
            )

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

        campo_hora = recortar_campo_hora(
            bloco_i
        )
    else:
        perspectiva_corrigida = False

    hora_processada = preprocessar_hora(
        campo_hora,
        reforcar_tracos=False,
    )

    estrategia_segmentacao_hora = "componentes-4"

    try:
        predicoes = (
            classificar_digitos_por_componentes(
                hora_processada,
                quantidade_esperada=4,
            )
        )
    except ValueError:
        try:
            estrategia_segmentacao_hora = (
                "componentes-2"
            )
            predicoes = (
                classificar_digitos_por_componentes(
                    hora_processada,
                    quantidade_esperada=2,
                )
            )
        except ValueError:
            # Quando dois algarismos se tocam, formam um único
            # componente. Recorta a extensão real da tinta e divide
            # essa faixa ao meio para recuperar as duas posições.
            cinza = (
                cv2.cvtColor(
                    hora_processada,
                    cv2.COLOR_BGR2GRAY,
                )
                if len(hora_processada.shape) == 3
                else hora_processada.copy()
            )
            pontos = np.where(cinza < 200)

            if pontos[1].size == 0:
                raise ValueError(
                    "Nenhum dígito foi encontrado "
                    "no campo Hora do óbito."
                )

            esquerda = max(
                0,
                int(pontos[1].min()) - 2,
            )
            direita = min(
                cinza.shape[1],
                int(pontos[1].max()) + 3,
            )
            faixa_digitos = cinza[
                :,
                esquerda:direita,
            ]
            estrategia_segmentacao_hora = (
                "faixa-fixa-2"
            )
            predicoes = (
                classificar_digitos_celulas_fixas(
                    faixa_digitos,
                    quantidade_celulas=2,
                )
            )

    digitos_diretos = "".join(
        item["digito"]
        for item in predicoes
    )

    melhor_hora = selecionar_hora_plausivel(
        predicoes
    )

    if melhor_hora is None:
        return (
            {
                "predicoes": predicoes,
                "digitosPredicaoDireta": (
                    digitos_diretos
                ),
                "digitosReconhecidos": (
                    digitos_diretos
                ),
                "horaFormatada": None,
                "horaValida": False,
                "ajustePorRegrasDeHora": False,
                "posicoesAjustadas": [],
                "revisaoNecessaria": True,
                "estrategiaSegmentacao": (
                    estrategia_segmentacao_hora
                ),
            },
            perspectiva_corrigida,
        )

    posicoes_ajustadas = [
        indice + 1
        for indice, escolha
        in enumerate(
            melhor_hora["escolhas"]
        )
        if escolha["digito"]
        != predicoes[indice]["digito"]
    ]

    confianca = melhor_hora[
        "confiancaCombinada"
    ]

    resultado = {
        "predicoes": predicoes,
        "digitosPredicaoDireta": (
            digitos_diretos
        ),
        "digitosReconhecidos": (
            melhor_hora["digitos"]
        ),
        "horaFormatada": (
            melhor_hora["horaFormatada"]
        ),
        "horaValida": True,
        "ajustePorRegrasDeHora": (
            len(posicoes_ajustadas) > 0
        ),
        "posicoesAjustadas": (
            posicoes_ajustadas
        ),
        "estrategiaSegmentacao": (
            estrategia_segmentacao_hora
        ),
        "confiancaCombinada": confianca,
        "revisaoNecessaria": (
            len(posicoes_ajustadas) > 0
            or confianca < 0.75
            or estrategia_segmentacao_hora
            == "faixa-fixa-2"
            # Horas com minutos manuscritos ainda não foram aprovadas
            # pelo conjunto de validação com diferentes escritas.
            or len(melhor_hora["digitos"]) == 4
        ),
    }

    return (
        resultado,
        perspectiva_corrigida,
    )

def gerar_previsualizacao_celulas_mnist(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, bool]:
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

    campo_data = recortar_campo_data_obito(
        bloco_i
    )

    campo_processado = preprocessar_data_obito(
        campo_data,
        reforcar_tracos=False,
    )

    montagem = gerar_montagem_celulas_mnist(
        campo_processado
    )

    sucesso, imagem_codificada = cv2.imencode(
        ".jpg",
        montagem,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a montagem MNIST."
        )

    return (
        imagem_codificada.tobytes(),
        perspectiva_corrigida,
    )

def validar_numero_cns(
    numero_cns: str,
) -> bool:
    if (
        len(numero_cns) != 15
        or not numero_cns.isdigit()
    ):
        return False

    primeiro_digito = numero_cns[0]

    if primeiro_digito in {"1", "2"}:
        pis = numero_cns[:11]

        soma = sum(
            int(pis[indice])
            * (15 - indice)
            for indice in range(11)
        )

        resto = soma % 11
        digito_verificador = 11 - resto

        if digito_verificador == 11:
            digito_verificador = 0

        if digito_verificador == 10:
            soma += 2
            resto = soma % 11
            digito_verificador = (
                11 - resto
            )

            numero_esperado = (
                pis
                + "001"
                + str(
                    digito_verificador
                )
            )
        else:
            numero_esperado = (
                pis
                + "000"
                + str(
                    digito_verificador
                )
            )

        return (
            numero_cns
            == numero_esperado
        )

    if primeiro_digito in {
        "7",
        "8",
        "9",
    }:
        soma = sum(
            int(numero_cns[indice])
            * (15 - indice)
            for indice in range(15)
        )

        return soma % 11 == 0

    return False

def reconhecer_cartao_sus_cnn(
    conteudo: bytes | None = None,
    tipo_arquivo: str | None = None,
    *,
    campo_cartao_sus: np.ndarray | None = None,
) -> tuple[dict, bool]:
    if campo_cartao_sus is None:
        if conteudo is None or tipo_arquivo is None:
            raise ValueError(
                "Informe o documento ou a imagem "
                "recortada do Cartão SUS."
            )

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

        campo_cartao_sus = (
            recortar_campo_cartao_sus(
                bloco_i
            )
        )
    else:
        perspectiva_corrigida = False

    cartao_processado = (
        preprocessar_cartao_sus(
            campo_cartao_sus,
            reforcar_tracos=False,
        )
    )

    predicoes = (
        classificar_digitos_celulas_fixas(
            cartao_processado,
            quantidade_celulas=15,
        )
    )

    numero_reconhecido = "".join(
        item["digito"]
        for item in predicoes
    )

    confiancas = [
        item["confianca"]
        for item in predicoes
    ]

    confianca_media = (
        sum(confiancas)
        / len(confiancas)
    )

    menor_confianca = min(
        confiancas
    )

    posicoes_baixa_confianca = [
        item["posicao"]
        for item in predicoes
        if item["confianca"] < 0.75
    ]

    cns_valido = validar_numero_cns(
        numero_reconhecido
    )

    resultado = {
        "predicoes": predicoes,
        "numeroReconhecido": (
            numero_reconhecido
        ),
        "quantidadeDigitos": len(
            numero_reconhecido
        ),
        "cnsValido": cns_valido,
        "confiancaMedia": round(
            confianca_media,
            4,
        ),
        "menorConfianca": round(
            menor_confianca,
            4,
        ),
        "posicoesBaixaConfianca": (
            posicoes_baixa_confianca
        ),
        "revisaoNecessaria": (
            not cns_valido
            or len(
                posicoes_baixa_confianca
            ) > 0
        ),
    }

    return (
        resultado,
        perspectiva_corrigida,
    )
