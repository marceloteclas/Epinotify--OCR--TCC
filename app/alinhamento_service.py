import re
import unicodedata

import cv2
import numpy as np
import pytesseract

from app.ocr_service import converter_para_imagem


LARGURA_CANONICA = 1800
ALTURA_CANONICA = 2600
LIMITE_DETECCAO = 1600


def _ordenar_pontos(pontos: np.ndarray) -> np.ndarray:
    pontos = pontos.reshape(4, 2).astype(np.float32)
    ordenados = np.zeros((4, 2), dtype=np.float32)

    soma = pontos.sum(axis=1)
    diferenca = np.diff(pontos, axis=1).reshape(-1)

    ordenados[0] = pontos[np.argmin(soma)]
    ordenados[1] = pontos[np.argmin(diferenca)]
    ordenados[2] = pontos[np.argmax(soma)]
    ordenados[3] = pontos[np.argmax(diferenca)]

    return ordenados


def _proporcao_quadrilatero(pontos: np.ndarray) -> float:
    superior_esquerdo, superior_direito, inferior_direito, inferior_esquerdo = (
        _ordenar_pontos(pontos)
    )

    largura = max(
        np.linalg.norm(superior_direito - superior_esquerdo),
        np.linalg.norm(inferior_direito - inferior_esquerdo),
    )
    altura = max(
        np.linalg.norm(inferior_esquerdo - superior_esquerdo),
        np.linalg.norm(inferior_direito - superior_direito),
    )

    if altura <= 0:
        return 0.0

    return float(largura / altura)


def _detectar_quadrilatero_formulario(
    imagem: np.ndarray,
) -> tuple[np.ndarray | None, float]:
    altura, largura = imagem.shape[:2]
    escala = min(
        1.0,
        LIMITE_DETECCAO / max(altura, largura),
    )

    reduzida = cv2.resize(
        imagem,
        None,
        fx=escala,
        fy=escala,
        interpolation=cv2.INTER_AREA,
    )

    cinza = cv2.cvtColor(
        reduzida,
        cv2.COLOR_BGR2GRAY,
    )
    cinza = cv2.GaussianBlur(
        cinza,
        (5, 5),
        0,
    )

    bordas = cv2.Canny(
        cinza,
        40,
        140,
    )

    # Algumas cópias A4 possuem pequenas falhas na moldura externa.
    # A máscara binária complementa o Canny e ajuda a fechar essas falhas.
    mascara_escura = cv2.threshold(
        cinza,
        205,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]
    bordas = cv2.bitwise_or(
        bordas,
        mascara_escura,
    )
    bordas = cv2.morphologyEx(
        bordas,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (15, 15),
        ),
        iterations=3,
    )

    contornos, _ = cv2.findContours(
        bordas,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    area_imagem = float(
        reduzida.shape[0]
        * reduzida.shape[1]
    )
    melhor_pontuacao = -1.0
    melhor_quadrilatero = None

    for contorno in sorted(
        contornos,
        key=cv2.contourArea,
        reverse=True,
    )[:30]:
        area = cv2.contourArea(contorno)
        proporcao_area = area / area_imagem

        if proporcao_area < 0.45:
            break

        perimetro = cv2.arcLength(
            contorno,
            True,
        )

        for fator in (0.015, 0.02, 0.03):
            aproximacao = cv2.approxPolyDP(
                contorno,
                fator * perimetro,
                True,
            )

            if (
                len(aproximacao) != 4
                or not cv2.isContourConvex(
                    aproximacao
                )
            ):
                continue

            proporcao = _proporcao_quadrilatero(
                aproximacao
            )

            if not 0.55 <= proporcao <= 0.86:
                continue

            proporcao_esperada = (
                LARGURA_CANONICA
                / ALTURA_CANONICA
            )
            penalidade_proporcao = abs(
                proporcao
                - proporcao_esperada
            )
            pontuacao = (
                proporcao_area
                - penalidade_proporcao * 0.35
            )

            if pontuacao > melhor_pontuacao:
                melhor_pontuacao = pontuacao
                melhor_quadrilatero = (
                    aproximacao.reshape(4, 2)
                    / escala
                )

            break

    return (
        melhor_quadrilatero,
        max(melhor_pontuacao, 0.0),
    )


def _detectar_limites_conteudo(
    imagem: np.ndarray,
) -> tuple[int, int, int, int]:
    altura, largura = imagem.shape[:2]
    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY,
    )

    mascara = cv2.threshold(
        cinza,
        225,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]

    # A marca do CamScanner costuma ficar na faixa inferior.
    # Ela não deve ampliar os limites do formulário.
    limite_inferior = int(
        altura * 0.955
    )
    mascara[limite_inferior:, :] = 0

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(9, largura // 120),
                max(9, altura // 160),
            ),
        ),
        iterations=2,
    )

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contornos:
        return 0, 0, largura, altura

    candidatos = sorted(
        contornos,
        key=cv2.contourArea,
        reverse=True,
    )[:20]

    caixas = []
    area_minima = altura * largura * 0.0002

    for contorno in candidatos:
        if cv2.contourArea(contorno) < area_minima:
            continue
        caixas.append(
            cv2.boundingRect(contorno)
        )

    if not caixas:
        return 0, 0, largura, altura

    x1 = min(x for x, _, _, _ in caixas)
    y1 = min(y for _, y, _, _ in caixas)
    x2 = max(x + w for x, _, w, _ in caixas)
    y2 = max(y + h for _, y, _, h in caixas)

    margem_x = int(largura * 0.025)
    margem_superior = int(altura * 0.035)
    margem_inferior = int(altura * 0.015)

    return (
        max(0, x1 - margem_x),
        max(0, y1 - margem_superior),
        min(largura, x2 + margem_x),
        min(altura, y2 + margem_inferior),
    )


def _transformar_para_canonico(
    imagem: np.ndarray,
    pontos: np.ndarray,
) -> np.ndarray:
    origem = _ordenar_pontos(pontos)
    destino = np.array(
        [
            [0, 0],
            [LARGURA_CANONICA - 1, 0],
            [
                LARGURA_CANONICA - 1,
                ALTURA_CANONICA - 1,
            ],
            [0, ALTURA_CANONICA - 1],
        ],
        dtype=np.float32,
    )

    matriz = cv2.getPerspectiveTransform(
        origem,
        destino,
    )

    return cv2.warpPerspective(
        imagem,
        matriz,
        (
            LARGURA_CANONICA,
            ALTURA_CANONICA,
        ),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _normalizar_texto(texto: str) -> str:
    texto = "".join(
        caractere
        for caractere in unicodedata.normalize(
            "NFKD",
            texto.casefold(),
        )
        if not unicodedata.combining(
            caractere
        )
    )

    return re.sub(
        r"[^a-z0-9]+",
        " ",
        texto,
    ).strip()


def _detectar_tipo_formulario(
    imagem_canonica: np.ndarray,
) -> tuple[str, str]:
    altura, largura = (
        imagem_canonica.shape[:2]
    )
    cabecalho = imagem_canonica[
        0:int(altura * 0.18),
        0:largura,
    ]

    hsv = cv2.cvtColor(
        cabecalho,
        cv2.COLOR_BGR2HSV,
    )
    mascara_verde = cv2.inRange(
        hsv,
        np.array([30, 35, 30]),
        np.array([100, 255, 255]),
    )
    proporcao_verde = float(
        np.count_nonzero(mascara_verde)
        / mascara_verde.size
    )

    texto_cabecalho = ""

    try:
        texto_cabecalho = (
            pytesseract.image_to_string(
                cabecalho,
                lang="por",
                config="--oem 1 --psm 6",
            )
        )
    except Exception:
        texto_cabecalho = ""

    texto_normalizado = _normalizar_texto(
        texto_cabecalho
    )

    if (
        "epidemiologica" in texto_normalizado
        or proporcao_verde >= 0.006
    ):
        return (
            "do-epidemiologica-a4",
            texto_cabecalho,
        )

    if (
        "declaracao de obito"
        in texto_normalizado
    ):
        return (
            "do-oficial-01-14",
            texto_cabecalho,
        )

    return (
        "desconhecido",
        texto_cabecalho,
    )


def alinhar_imagem_documento(
    imagem: np.ndarray,
) -> tuple[np.ndarray, dict]:
    altura_original, largura_original = (
        imagem.shape[:2]
    )

    quadrilatero, pontuacao = (
        _detectar_quadrilatero_formulario(
            imagem
        )
    )

    if quadrilatero is not None:
        alinhada = _transformar_para_canonico(
            imagem,
            quadrilatero,
        )
        metodo = "quadrilatero-formulario"
        perspectiva_corrigida = True
    else:
        x1, y1, x2, y2 = (
            _detectar_limites_conteudo(
                imagem
            )
        )
        recorte = imagem[y1:y2, x1:x2]

        if recorte.size == 0:
            recorte = imagem

        alinhada = cv2.resize(
            recorte,
            (
                LARGURA_CANONICA,
                ALTURA_CANONICA,
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        metodo = "limites-conteudo"
        perspectiva_corrigida = False

    tipo_formulario, texto_cabecalho = (
        _detectar_tipo_formulario(
            alinhada
        )
    )

    metadados = {
        "metodoAlinhamento": metodo,
        "perspectivaCorrigida": (
            perspectiva_corrigida
        ),
        "pontuacaoQuadrilatero": round(
            pontuacao,
            4,
        ),
        "tipoFormulario": tipo_formulario,
        "larguraOriginal": largura_original,
        "alturaOriginal": altura_original,
        "larguraCanonica": (
            LARGURA_CANONICA
        ),
        "alturaCanonica": (
            ALTURA_CANONICA
        ),
        "textoCabecalho": " ".join(
            texto_cabecalho.split()
        ),
    }

    return alinhada, metadados


def alinhar_documento(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[np.ndarray, dict]:
    imagem = converter_para_imagem(
        conteudo,
        tipo_arquivo,
    )

    return alinhar_imagem_documento(
        imagem
    )


def gerar_previsualizacao_documento_alinhado(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )

    sucesso, codificada = cv2.imencode(
        ".jpg",
        imagem,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a imagem "
            "do documento alinhado."
        )

    return (
        codificada.tobytes(),
        metadados,
    )
