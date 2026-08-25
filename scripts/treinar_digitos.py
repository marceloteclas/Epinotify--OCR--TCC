import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


RAIZ_PROJETO = Path(
    __file__
).resolve().parents[1]

# Permite importar a pasta app quando
# o arquivo é executado diretamente.
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(
        0,
        str(RAIZ_PROJETO),
    )

from app.digit_model import DigitCNN


PASTA_DADOS = (
    RAIZ_PROJETO
    / "data"
    / "mnist"
)

PASTA_MODELOS = (
    RAIZ_PROJETO
    / "models"
)

ARQUIVO_MODELO = (
    PASTA_MODELOS
    / "digit_cnn_mnist.pt"
)


def main():
    torch.manual_seed(42)

    transformacao_treino = transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=10,
                translate=(0.10, 0.10),
                scale=(0.85, 1.15),
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.1307,),
                (0.3081,),
            ),
        ]
    )

    transformacao_teste = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.1307,),
                (0.3081,),
            ),
        ]
    )

    treino = datasets.MNIST(
        root=PASTA_DADOS,
        train=True,
        download=True,
        transform=transformacao_treino,
    )

    teste = datasets.MNIST(
        root=PASTA_DADOS,
        train=False,
        download=True,
        transform=transformacao_teste,
    )

    carregador_treino = DataLoader(
        treino,
        batch_size=128,
        shuffle=True,
        num_workers=0,
    )

    carregador_teste = DataLoader(
        teste,
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    dispositivo = torch.device("cpu")

    modelo = DigitCNN().to(
        dispositivo
    )

    otimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=0.001,
    )

    criterio = nn.CrossEntropyLoss()

    for epoca in range(1, 4):
        modelo.train()

        perda_acumulada = 0.0

        for imagens, rotulos in carregador_treino:
            imagens = imagens.to(
                dispositivo
            )

            rotulos = rotulos.to(
                dispositivo
            )

            otimizador.zero_grad()

            previsoes = modelo(
                imagens
            )

            perda = criterio(
                previsoes,
                rotulos,
            )

            perda.backward()
            otimizador.step()

            perda_acumulada += (
                perda.item()
            )

        print(
            "Época",
            epoca,
            "- perda:",
            round(
                perda_acumulada
                / len(carregador_treino),
                4,
            ),
        )

    modelo.eval()

    acertos = 0
    total = 0

    with torch.inference_mode():
        for imagens, rotulos in carregador_teste:
            previsoes = modelo(
                imagens.to(dispositivo)
            )

            classes = previsoes.argmax(
                dim=1
            ).cpu()

            acertos += (
                classes == rotulos
            ).sum().item()

            total += len(rotulos)

    acuracia = (
        100.0 * acertos / total
    )

    print(
        "Acurácia MNIST:",
        round(acuracia, 2),
        "%",
    )

    PASTA_MODELOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        modelo.state_dict(),
        ARQUIVO_MODELO,
    )

    print(
        "Modelo salvo em:",
        ARQUIVO_MODELO,
    )


if __name__ == "__main__":
    main()