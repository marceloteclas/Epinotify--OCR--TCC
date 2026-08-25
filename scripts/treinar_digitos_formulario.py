import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


RAIZ_PROJETO = Path(__file__).resolve().parents[1]

if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from app.digit_model import DigitCNN


ARQUIVO_MANIFESTO = (
    RAIZ_PROJETO / "data" / "digitos_formulario" / "manifesto.jsonl"
)
MODELO_BASE = RAIZ_PROJETO / "models" / "digit_cnn_mnist.pt"
MODELO_ADAPTADO = RAIZ_PROJETO / "models" / "digit_cnn_formulario.pt"
ARQUIVO_METRICAS = (
    RAIZ_PROJETO / "models" / "digit_cnn_formulario_metricas.json"
)


class DatasetDigitosFormulario(Dataset):
    def __init__(self, registros: list[dict], transformacao):
        self.registros = registros
        self.transformacao = transformacao

    def __len__(self):
        return len(self.registros)

    def __getitem__(self, indice):
        registro = self.registros[indice]
        caminho = RAIZ_PROJETO / registro["arquivo"]

        with Image.open(caminho) as imagem:
            imagem = imagem.convert("L")
            tensor = self.transformacao(imagem)

        return tensor, int(registro["rotulo"])


def carregar_registros() -> list[dict]:
    if not ARQUIVO_MANIFESTO.exists():
        raise FileNotFoundError(
            "O dataset ainda não existe. Adicione fichas pela rota "
            "POST /dataset/digitos/adicionar."
        )

    registros = [
        json.loads(linha)
        for linha in ARQUIVO_MANIFESTO.read_text(
            encoding="utf-8"
        ).splitlines()
        if linha.strip()
    ]

    if not registros:
        raise ValueError("O manifesto do dataset está vazio.")

    return registros


def separar_por_documento(
    registros: list[dict],
    semente: int,
) -> tuple[list[dict], list[dict], list[str]]:
    origens = sorted(
        {registro["origemDocumento"] for registro in registros}
    )

    if len(origens) < 3:
        raise ValueError(
            "São necessários pelo menos 3 documentos diferentes: "
            "dois para treino e um para teste independente."
        )

    random.Random(semente).shuffle(origens)
    quantidade_teste = max(1, round(len(origens) * 0.25))
    origens_teste = set(origens[:quantidade_teste])
    treino = [
        registro
        for registro in registros
        if registro["origemDocumento"] not in origens_teste
    ]
    teste = [
        registro
        for registro in registros
        if registro["origemDocumento"] in origens_teste
    ]
    return treino, teste, sorted(origens_teste)


def validar_cobertura(
    registros: list[dict],
    minimo_por_digito: int,
) -> None:
    contagem = Counter(int(item["rotulo"]) for item in registros)
    insuficientes = {
        digito: contagem.get(digito, 0)
        for digito in range(10)
        if contagem.get(digito, 0) < minimo_por_digito
    }

    if insuficientes:
        detalhes = ", ".join(
            f"{digito}={quantidade}"
            for digito, quantidade in insuficientes.items()
        )
        raise ValueError(
            "Ainda faltam exemplos para alguns dígitos "
            f"(mínimo {minimo_por_digito}): {detalhes}."
        )


def avaliar(modelo, carregador) -> tuple[float, dict[str, float]]:
    modelo.eval()
    acertos = 0
    total = 0
    acertos_classe = Counter()
    total_classe = Counter()

    with torch.inference_mode():
        for imagens, rotulos in carregador:
            classes = modelo(imagens).argmax(dim=1)
            acertos += int((classes == rotulos).sum().item())
            total += len(rotulos)

            for esperado, previsto in zip(
                rotulos.tolist(),
                classes.tolist(),
                strict=True,
            ):
                total_classe[esperado] += 1
                acertos_classe[esperado] += int(esperado == previsto)

    por_classe = {
        str(digito): round(
            acertos_classe.get(digito, 0)
            / max(total_classe.get(digito, 0), 1),
            4,
        )
        for digito in range(10)
    }
    return acertos / max(total, 1), por_classe


def criar_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Adapta a CNN MNIST aos dígitos reais do formulário, "
            "separando a validação por documento."
        )
    )
    parser.add_argument("--epocas", type=int, default=15)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--minimo-por-digito", type=int, default=5)
    parser.add_argument("--acuracia-minima", type=float, default=0.70)
    return parser


def main():
    argumentos = criar_parser().parse_args()
    torch.manual_seed(argumentos.semente)
    registros = carregar_registros()
    validar_cobertura(registros, argumentos.minimo_por_digito)
    treino, teste, origens_teste = separar_por_documento(
        registros,
        argumentos.semente,
    )

    transformacao_treino = transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=9,
                translate=(0.08, 0.08),
                scale=(0.88, 1.12),
                shear=3,
                fill=0,
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    transformacao_teste = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    carregador_treino = DataLoader(
        DatasetDigitosFormulario(treino, transformacao_treino),
        batch_size=min(32, len(treino)),
        shuffle=True,
        num_workers=0,
    )
    carregador_teste = DataLoader(
        DatasetDigitosFormulario(teste, transformacao_teste),
        batch_size=min(64, len(teste)),
        shuffle=False,
        num_workers=0,
    )

    if not MODELO_BASE.exists():
        raise FileNotFoundError(f"Modelo MNIST não encontrado: {MODELO_BASE}")

    modelo = DigitCNN()
    modelo.load_state_dict(
        torch.load(
            MODELO_BASE,
            map_location="cpu",
            weights_only=True,
        )
    )
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=0.00015,
        weight_decay=0.0001,
    )

    for epoca in range(1, argumentos.epocas + 1):
        modelo.train()
        perda_total = 0.0

        for imagens, rotulos in carregador_treino:
            otimizador.zero_grad()
            perda = criterio(modelo(imagens), rotulos)
            perda.backward()
            otimizador.step()
            perda_total += float(perda.item())

        print(
            f"Época {epoca}/{argumentos.epocas} - "
            f"perda: {perda_total / max(len(carregador_treino), 1):.4f}"
        )

    acuracia, acuracia_por_digito = avaliar(modelo, carregador_teste)
    metricas = {
        "totalAmostras": len(registros),
        "amostrasTreino": len(treino),
        "amostrasTeste": len(teste),
        "documentosTeste": origens_teste,
        "acuraciaTeste": round(acuracia, 4),
        "acuraciaPorDigito": acuracia_por_digito,
        "acuraciaMinima": argumentos.acuracia_minima,
        "modeloAtivado": acuracia >= argumentos.acuracia_minima,
    }
    ARQUIVO_METRICAS.parent.mkdir(parents=True, exist_ok=True)
    ARQUIVO_METRICAS.write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Acurácia em documento não visto: {acuracia * 100:.2f}%")

    if acuracia < argumentos.acuracia_minima:
        print(
            "O modelo não foi ativado porque ainda não atingiu a "
            "acurácia mínima. Continue adicionando novas escritas."
        )
        return

    caminho_temporario = MODELO_ADAPTADO.with_suffix(".tmp")
    torch.save(modelo.state_dict(), caminho_temporario)
    caminho_temporario.replace(MODELO_ADAPTADO)
    print(f"Modelo adaptado salvo em: {MODELO_ADAPTADO}")
    print("Reinicie a API e execute novamente a validação do Bloco I.")


if __name__ == "__main__":
    main()
