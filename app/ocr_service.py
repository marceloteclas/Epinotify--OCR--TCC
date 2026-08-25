import cv2
import numpy as np
import pymupdf
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def converter_para_imagem(conteudo: bytes, tipo_arquivo: str):
    if tipo_arquivo == "application/pdf":
        return converter_pdf_para_imagem(conteudo)

    if tipo_arquivo in {
        "image/jpeg",
        "image/png",
    }:
        return converter_bytes_para_imagem(conteudo)

    raise ValueError(
        "Formato não suportado. Envie JPG, JPEG, PNG ou PDF."
    )


def converter_bytes_para_imagem(conteudo: bytes):
    dados = np.frombuffer(
        conteudo,
        dtype=np.uint8,
    )

    imagem = cv2.imdecode(
        dados,
        cv2.IMREAD_COLOR,
    )

    if imagem is None:
        raise ValueError(
            "Não foi possível interpretar a imagem enviada."
        )

    return imagem


def converter_pdf_para_imagem(conteudo: bytes):
    documento = pymupdf.open(
        stream=conteudo,
        filetype="pdf",
    )

    try:
        if documento.page_count == 0:
            raise ValueError(
                "O PDF enviado não possui páginas."
            )

        pagina = documento[0]

        pixmap = pagina.get_pixmap(
            dpi=300,
            alpha=False,
        )

        imagem = np.frombuffer(
            pixmap.samples,
            dtype=np.uint8,
        )

        imagem = imagem.reshape(
            pixmap.height,
            pixmap.width,
            pixmap.n,
        )

        if pixmap.n == 3:
            imagem = cv2.cvtColor(
                imagem,
                cv2.COLOR_RGB2BGR,
            )

        elif pixmap.n == 4:
            imagem = cv2.cvtColor(
                imagem,
                cv2.COLOR_RGBA2BGR,
            )

        return imagem

    finally:
        documento.close()


def preprocessar_imagem(imagem):
    cinza = cv2.cvtColor(
        imagem,
        cv2.COLOR_BGR2GRAY,
    )

    suavizada = cv2.GaussianBlur(
        cinza,
        (3, 3),
        0,
    )

    _, binaria = cv2.threshold(
        suavizada,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    return binaria


def executar_ocr(imagem):
    texto = pytesseract.image_to_string(
        imagem,
        lang="por",
        config="--oem 1 --psm 11",
    )

    return texto.strip()


def processar_documento(
    conteudo: bytes,
    tipo_arquivo: str,
):
    imagem = converter_para_imagem(
        conteudo,
        tipo_arquivo,
    )

    imagem_processada = preprocessar_imagem(
        imagem
    )

    texto = executar_ocr(
        imagem_processada
    )

    return texto