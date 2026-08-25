import csv
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


PASTA_DADOS = Path(__file__).resolve().parent.parent / "data"
ARQUIVOS_CBO = (
    (PASTA_DADOS / "cbo2002_ocupacao.csv", "ocupacao"),
    (PASTA_DADOS / "cbo2002_sinonimo.csv", "sinonimo"),
)

# Valores frequentes em formulários de saúde que não representam
# necessariamente um vínculo ocupacional formal da CBO.
VALORES_COMPLEMENTARES = (
    "Aposentado",
    "Desempregado",
    "Do lar",
    "Dona de casa",
    "Estudante",
)


def normalizar_ocupacao(texto: str) -> str:
    texto = unicodedata.normalize(
        "NFKD",
        texto,
    )
    texto = "".join(
        caractere
        for caractere in texto
        if not unicodedata.combining(caractere)
    )
    texto = re.sub(
        r"[^a-zA-Z0-9 ]+",
        " ",
        texto,
    )

    return " ".join(
        texto.lower().split()
    )


@lru_cache(maxsize=1)
def carregar_vocabulario_ocupacoes() -> tuple[dict, ...]:
    por_rotulo: dict[str, dict] = {}

    for caminho, origem in ARQUIVOS_CBO:
        if not caminho.exists():
            continue

        with caminho.open(
            "r",
            encoding="latin-1",
            newline="",
        ) as arquivo:
            leitor = csv.DictReader(
                arquivo,
                delimiter=";",
            )

            for linha in leitor:
                codigo = linha.get("CODIGO", "").strip()
                titulo = linha.get("TITULO", "").strip()

                if not titulo:
                    continue

                rotulos = [titulo]
                titulo_curto = titulo.split(
                    " - ",
                    maxsplit=1,
                )[0].strip()

                if titulo_curto != titulo:
                    rotulos.append(titulo_curto)

                for rotulo in rotulos:
                    chave = normalizar_ocupacao(rotulo)

                    if chave and chave not in por_rotulo:
                        por_rotulo[chave] = {
                            "texto": rotulo,
                            "codigoCbo": codigo or None,
                            "origem": origem,
                        }

    for rotulo in VALORES_COMPLEMENTARES:
        chave = normalizar_ocupacao(rotulo)
        por_rotulo.setdefault(
            chave,
            {
                "texto": rotulo,
                "codigoCbo": None,
                "origem": "valor-complementar-do",
            },
        )

    return tuple(por_rotulo.values())


@lru_cache(maxsize=1)
def _indice_ocupacoes() -> dict[str, dict]:
    return {
        normalizar_ocupacao(item["texto"]): item
        for item in carregar_vocabulario_ocupacoes()
    }


def listar_rotulos_ocupacoes() -> list[str]:
    return [
        item["texto"]
        for item in carregar_vocabulario_ocupacoes()
    ]


def obter_ocupacao_por_texto(
    texto: str,
) -> dict | None:
    item = _indice_ocupacoes().get(
        normalizar_ocupacao(texto)
    )

    return dict(item) if item is not None else None


@lru_cache(maxsize=1)
def _indice_por_codigo() -> dict[str, tuple[dict, ...]]:
    agrupado: dict[str, list[dict]] = {}

    for item in carregar_vocabulario_ocupacoes():
        codigo = item.get("codigoCbo")

        if codigo:
            agrupado.setdefault(
                codigo,
                [],
            ).append(item)

    return {
        codigo: tuple(itens)
        for codigo, itens in agrupado.items()
    }


def listar_codigos_cbo() -> set[str]:
    return set(_indice_por_codigo())


def obter_ocupacoes_por_codigo(
    codigo: str,
) -> list[dict]:
    return [
        dict(item)
        for item in _indice_por_codigo().get(
            codigo,
            (),
        )
    ]
