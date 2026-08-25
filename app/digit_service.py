from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch

from app.digit_model import DigitCNN


RAIZ_PROJETO = Path(
    __file__
).resolve().parents[1]

CAMINHO_MODELO = (
    RAIZ_PROJETO
    / "models"
    / "digit_cnn_mnist.pt"
)

CAMINHO_MODELO_ADAPTADO = (
    RAIZ_PROJETO
    / "models"
    / "digit_cnn_formulario.pt"
)

_modelo = None
_lock_modelo = Lock()


def obter_modelo_digitos():
    global _modelo

    if _modelo is None:
        with _lock_modelo:
            if _modelo is None:
                caminho_modelo = (
                    CAMINHO_MODELO_ADAPTADO
                    if CAMINHO_MODELO_ADAPTADO.exists()
                    else CAMINHO_MODELO
                )

                if not caminho_modelo.exists():
                    raise FileNotFoundError(
                        "Modelo de dígitos não encontrado: "
                        + str(caminho_modelo)
                    )

                modelo = DigitCNN()

                pesos = torch.load(
                    caminho_modelo,
                    map_location="cpu",
                    weights_only=True,
                )

                modelo.load_state_dict(
                    pesos
                )

                modelo.eval()
                _modelo = modelo

    return _modelo


def obter_informacoes_modelo_digitos() -> dict:
    adaptado = CAMINHO_MODELO_ADAPTADO.exists()
    caminho = (
        CAMINHO_MODELO_ADAPTADO
        if adaptado
        else CAMINHO_MODELO
    )
    return {
        "modeloAtivo": (
            "formulario-adaptado"
            if adaptado
            else "mnist-base"
        ),
        "arquivo": str(caminho),
        "disponivel": caminho.exists(),
    }


def preparar_celula_mnist(
    celula: np.ndarray,
):
    # MNIST utiliza dígito branco sobre fundo preto.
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
        return None

    maior_contorno = max(
        contornos_validos,
        key=cv2.contourArea,
    )

    x, y, w, h = cv2.boundingRect(
        maior_contorno
    )

    recorte = invertida[
        y:y + h,
        x:x + w,
    ]

    if recorte.size == 0:
        return None

    # O dígito ocupará no máximo 20 × 20,
    # centralizado em uma imagem 28 × 28.
    escala = min(
        20.0 / max(w, 1),
        20.0 / max(h, 1),
    )

    nova_largura = max(
        1,
        round(w * escala),
    )

    nova_altura = max(
        1,
        round(h * escala),
    )

    redimensionada = cv2.resize(
        recorte,
        (
            nova_largura,
            nova_altura,
        ),
        interpolation=cv2.INTER_AREA,
    )

    tela = np.zeros(
        (28, 28),
        dtype=np.uint8,
    )

    x_inicio = (
        28 - nova_largura
    ) // 2

    y_inicio = (
        28 - nova_altura
    ) // 2

    tela[
        y_inicio:y_inicio + nova_altura,
        x_inicio:x_inicio + nova_largura,
    ] = redimensionada

    tensor = torch.from_numpy(
        tela
    ).float()

    tensor = tensor / 255.0

    # Mesma normalização usada no treinamento.
    tensor = (
        tensor - 0.1307
    ) / 0.3081

    return tensor.unsqueeze(
        0
    ).unsqueeze(
        0
    )


def normalizar_celula_mnist_imagem(
    celula: np.ndarray,
) -> np.ndarray:
    """Retorna a mesma imagem 28x28 vista pelo classificador."""
    tensor = preparar_celula_mnist(celula)

    if tensor is None:
        raise ValueError(
            "A célula não contém um dígito utilizável."
        )

    imagem = tensor.squeeze().numpy()
    imagem = (
        (imagem * 0.3081 + 0.1307)
        .clip(0.0, 1.0)
        * 255.0
    ).astype(np.uint8)
    return imagem


def recortar_celulas_fixas(
    imagem: np.ndarray,
    quantidade_celulas: int,
) -> list[np.ndarray]:
    """Divide uma grade numérica em células, da esquerda para a direita."""
    if quantidade_celulas <= 0:
        raise ValueError(
            "A quantidade de células deve ser positiva."
        )

    _, largura = imagem.shape[:2]
    celulas = []

    for indice in range(quantidade_celulas):
        x1 = round(largura * indice / quantidade_celulas)
        x2 = round(
            largura * (indice + 1) / quantidade_celulas
        )
        celula = imagem[:, x1:x2]

        if celula.size == 0:
            raise ValueError(
                f"A célula {indice + 1} ficou vazia."
            )

        celulas.append(celula)

    return celulas


def classificar_celula_top_k(
    celula: np.ndarray,
    quantidade: int = 3,
) -> list[dict]:
    tensor = preparar_celula_mnist(
        celula
    )

    if tensor is None:
        return [
            {
                "digito": "?",
                "confianca": 0.0,
            }
        ]

    modelo = obter_modelo_digitos()

    with torch.inference_mode():
        saida = modelo(
            tensor
        )

        probabilidades = torch.softmax(
            saida,
            dim=1,
        )

        confiancas, classes = torch.topk(
            probabilidades,
            k=quantidade,
            dim=1,
        )

    alternativas = []

    for indice in range(quantidade):
        alternativas.append(
            {
                "digito": str(
                    int(
                        classes[0][indice].item()
                    )
                ),
                "confianca": round(
                    float(
                        confiancas[0][indice].item()
                    ),
                    4,
                ),
            }
        )

    return alternativas

def classificar_celula(
    celula: np.ndarray,
) -> tuple[str, float]:
    alternativas = classificar_celula_top_k(
        celula,
        quantidade=3,
    )

    melhor = alternativas[0]

    return (
        melhor["digito"],
        melhor["confianca"],
    )


def _contar_furos_celula(
    celula: np.ndarray,
) -> int:
    """Conta regiões internas fechadas na forma normalizada do dígito."""
    tensor = preparar_celula_mnist(celula)

    if tensor is None:
        return 0

    normalizada = tensor.squeeze().numpy()
    binaria = np.where(
        normalizada > 0,
        255,
        0,
    ).astype(np.uint8)
    contornos, hierarquia = cv2.findContours(
        binaria,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if hierarquia is None:
        return 0

    return sum(
        1
        for indice in range(len(contornos))
        if hierarquia[0][indice][3] >= 0
    )

def classificar_oito_digitos(
    imagem: np.ndarray,
) -> list[dict]:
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

        alternativas = classificar_celula_top_k(
            celula,
            quantidade=3,
        )

        melhor = alternativas[0]

        resultado.append(
            {
                "posicao": indice + 1,
                "digito": melhor["digito"],
                "confianca": melhor["confianca"],
                "alternativas": alternativas,
            }
        )

    return resultado

def classificar_digitos_por_componentes(
    imagem: np.ndarray,
    quantidade_esperada: int,
) -> list[dict]:
    if len(imagem.shape) == 3:
        cinza = cv2.cvtColor(
            imagem,
            cv2.COLOR_BGR2GRAY,
        )
    else:
        cinza = imagem.copy()

    _, binaria = cv2.threshold(
        cinza,
        200,
        255,
        cv2.THRESH_BINARY_INV,
    )

    quantidade, _, estatisticas, _ = (
        cv2.connectedComponentsWithStats(
            binaria,
            connectivity=8,
        )
    )

    altura, largura = cinza.shape[:2]
    componentes = []

    for indice in range(1, quantidade):
        x = estatisticas[
            indice,
            cv2.CC_STAT_LEFT,
        ]

        y = estatisticas[
            indice,
            cv2.CC_STAT_TOP,
        ]

        w = estatisticas[
            indice,
            cv2.CC_STAT_WIDTH,
        ]

        h = estatisticas[
            indice,
            cv2.CC_STAT_HEIGHT,
        ]

        area = estatisticas[
            indice,
            cv2.CC_STAT_AREA,
        ]

        componente_valido = (
            area >= 8
            and h >= altura * 0.20
        )

        if componente_valido:
            componentes.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "w": int(w),
                    "h": int(h),
                    "area": int(area),
                }
            )

    if len(componentes) < quantidade_esperada:
        raise ValueError(
            "Foram encontrados "
            + str(len(componentes))
            + " dígitos, mas eram esperados "
            + str(quantidade_esperada)
            + "."
        )

    # Se houver componentes extras, mantém
    # aqueles com maior área.
    if len(componentes) > quantidade_esperada:
        componentes = sorted(
            componentes,
            key=lambda item: item["area"],
            reverse=True,
        )[:quantidade_esperada]

    # Reorganiza da esquerda para a direita.
    componentes = sorted(
        componentes,
        key=lambda item: item["x"],
    )

    resultado = []

    for posicao, componente in enumerate(
        componentes,
        start=1,
    ):
        x = componente["x"]
        y = componente["y"]
        w = componente["w"]
        h = componente["h"]

        margem_x = max(
            4,
            round(w * 0.20),
        )

        margem_y = max(
            4,
            round(h * 0.10),
        )

        x1 = max(
            0,
            x - margem_x,
        )

        y1 = max(
            0,
            y - margem_y,
        )

        x2 = min(
            largura,
            x + w + margem_x,
        )

        y2 = min(
            altura,
            y + h + margem_y,
        )

        celula = cinza[
            y1:y2,
            x1:x2,
        ]

        alternativas = classificar_celula_top_k(
            celula,
            quantidade=3,
        )

        melhor = alternativas[0]

        resultado.append(
            {
                "posicao": posicao,
                "digito": melhor["digito"],
                "confianca": melhor["confianca"],
                "alternativas": alternativas,
                "furos": _contar_furos_celula(
                    celula
                ),
                "caixa": {
                    "x": x,
                    "y": y,
                    "largura": w,
                    "altura": h,
                },
            }
        )

    return resultado

def gerar_montagem_celulas_mnist(
    imagem: np.ndarray,
) -> np.ndarray:
    _, largura = imagem.shape[:2]

    tamanho_visual = 112
    largura_bloco = 130
    altura_montagem = 160

    montagem = np.full(
        (
            altura_montagem,
            largura_bloco * 8,
            3,
        ),
        255,
        dtype=np.uint8,
    )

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

        tensor = preparar_celula_mnist(
            celula
        )

        digito, confianca = classificar_celula(
            celula
        )

        if tensor is None:
            imagem_mnist = np.zeros(
                (28, 28),
                dtype=np.uint8,
            )
        else:
            # Desfaz a normalização para visualizar.
            imagem_mnist = tensor.squeeze(
                0
            ).squeeze(
                0
            )

            imagem_mnist = (
                imagem_mnist * 0.3081
                + 0.1307
            )

            imagem_mnist = (
                imagem_mnist
                .clamp(0, 1)
                .mul(255)
                .byte()
                .numpy()
            )

        ampliada = cv2.resize(
            imagem_mnist,
            (
                tamanho_visual,
                tamanho_visual,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        ampliada_bgr = cv2.cvtColor(
            ampliada,
            cv2.COLOR_GRAY2BGR,
        )

        destino_x = (
            indice * largura_bloco
            + 9
        )

        montagem[
            35:35 + tamanho_visual,
            destino_x:
            destino_x + tamanho_visual,
        ] = ampliada_bgr

        texto = (
            str(indice + 1)
            + " -> "
            + digito
        )

        cv2.putText(
            montagem,
            texto,
            (
                indice * largura_bloco + 8,
                23,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            thickness=1,
        )

        cv2.putText(
            montagem,
            f"{confianca:.2f}",
            (
                indice * largura_bloco + 38,
                157,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            thickness=1,
        )

    return montagem

def gerar_montagem_celulas_fixas(
    imagem: np.ndarray,
    quantidade_celulas: int,
) -> np.ndarray:
    _, largura = imagem.shape[:2]

    tamanho_visual = 84
    largura_bloco = 100
    altura_montagem = 130

    montagem = np.full(
        (
            altura_montagem,
            largura_bloco
            * quantidade_celulas,
            3,
        ),
        255,
        dtype=np.uint8,
    )

    for indice in range(
        quantidade_celulas
    ):
        x1 = round(
            largura
            * indice
            / quantidade_celulas
        )

        x2 = round(
            largura
            * (indice + 1)
            / quantidade_celulas
        )

        celula = imagem[
            :,
            x1:x2,
        ]

        tensor = preparar_celula_mnist(
            celula
        )

        digito, confianca = classificar_celula(
            celula
        )

        if tensor is None:
            imagem_mnist = np.zeros(
                (28, 28),
                dtype=np.uint8,
            )
        else:
            imagem_mnist = tensor.squeeze(
                0
            ).squeeze(
                0
            )

            # Desfaz a normalização do MNIST
            # somente para pré-visualização.
            imagem_mnist = (
                imagem_mnist * 0.3081
                + 0.1307
            )

            imagem_mnist = (
                imagem_mnist
                .clamp(0, 1)
                .mul(255)
                .byte()
                .numpy()
            )

        ampliada = cv2.resize(
            imagem_mnist,
            (
                tamanho_visual,
                tamanho_visual,
            ),
            interpolation=cv2.INTER_NEAREST,
        )

        ampliada_bgr = cv2.cvtColor(
            ampliada,
            cv2.COLOR_GRAY2BGR,
        )

        destino_x = (
            indice * largura_bloco
            + 8
        )

        montagem[
            30:30 + tamanho_visual,
            destino_x:
            destino_x + tamanho_visual,
        ] = ampliada_bgr

        texto = (
            str(indice + 1)
            + "->"
            + digito
        )

        cv2.putText(
            montagem,
            texto,
            (
                indice * largura_bloco + 7,
                20,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            thickness=1,
        )

        cv2.putText(
            montagem,
            f"{confianca:.2f}",
            (
                indice * largura_bloco + 28,
                127,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 255),
            thickness=1,
        )

    return montagem

def classificar_digitos_celulas_fixas(
    imagem: np.ndarray,
    quantidade_celulas: int,
) -> list[dict]:
    _, largura = imagem.shape[:2]

    resultado = []

    for indice in range(
        quantidade_celulas
    ):
        x1 = round(
            largura
            * indice
            / quantidade_celulas
        )

        x2 = round(
            largura
            * (indice + 1)
            / quantidade_celulas
        )

        celula = imagem[
            :,
            x1:x2,
        ]

        alternativas = classificar_celula_top_k(
            celula,
            quantidade=3,
        )

        melhor = alternativas[0]

        resultado.append(
            {
                "posicao": indice + 1,
                "digito": melhor["digito"],
                "confianca": melhor[
                    "confianca"
                ],
                "alternativas": alternativas,
            }
        )

    return resultado
