import json
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path


CAMINHO_MUNICIPIOS = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "municipios_ibge.json"
)


def normalizar_texto(texto: str) -> str:
    texto = str(texto).casefold()

    texto_sem_acentos = "".join(
        caractere
        for caractere in unicodedata.normalize(
            "NFKD",
            texto,
        )
        if not unicodedata.combining(
            caractere
        )
    )

    texto_limpo = "".join(
        caractere
        if caractere.isalnum()
        else " "
        for caractere in texto_sem_acentos
    )

    return " ".join(
        texto_limpo.split()
    )


@lru_cache(maxsize=1)
def carregar_municipios_normalizados() -> tuple:
    if not CAMINHO_MUNICIPIOS.exists():
        raise FileNotFoundError(
            "A base municipios_ibge.json "
            "não foi encontrada."
        )

    with CAMINHO_MUNICIPIOS.open(
        "r",
        encoding="utf-8-sig",
    ) as arquivo:
        dados = json.load(arquivo)

    # Aceita tanto uma lista direta quanto
    # o formato criado pelo PowerShell.
    if isinstance(dados, dict):
        dados = dados.get(
            "value",
            [],
        )

    if not isinstance(dados, list):
        raise ValueError(
            "Formato inválido da base "
            "de municípios."
        )

    municipios_normalizados = []

    for registro in dados:
        nome = str(
            registro.get(
                "municipio-nome",
                "",
            )
        ).strip()

        uf = str(
            registro.get(
                "UF-sigla",
                "",
            )
        ).strip()

        codigo = registro.get(
            "municipio-id"
        )

        if not nome or codigo is None:
            continue

        municipios_normalizados.append(
            {
                "municipio": nome,
                "nomeNormalizado": (
                    normalizar_texto(nome)
                ),
                "uf": uf,
                "codigoIbge": codigo,
            }
        )

    # A tupla evita alterações acidentais
    # nos dados armazenados em cache.
    return tuple(
        municipios_normalizados
    )


def calcular_similaridade_normalizada(
    candidato_normalizado: str,
    municipio_normalizado: str,
) -> float:
    if (
        not candidato_normalizado
        or not municipio_normalizado
    ):
        return 0.0

    similaridade = SequenceMatcher(
        None,
        candidato_normalizado,
        municipio_normalizado,
        autojunk=False,
    ).ratio()

    palavras_candidato = (
        candidato_normalizado.split()
    )
    palavras_municipio = (
        municipio_normalizado.split()
    )

    if (
        len(palavras_candidato)
        == len(palavras_municipio)
    ):
        similaridade += 0.04

    if (
        palavras_candidato
        and palavras_municipio
        and palavras_candidato[0][0]
        == palavras_municipio[0][0]
    ):
        similaridade += 0.03

    if (
        palavras_candidato
        and palavras_municipio
        and palavras_candidato[-1][0]
        == palavras_municipio[-1][0]
    ):
        similaridade += 0.03

    return min(
        similaridade,
        1.0,
    )


def sugerir_municipios(
    candidatos: list[str],
    limite: int = 5,
) -> list[dict]:
    municipios = (
        carregar_municipios_normalizados()
    )

    candidatos_normalizados = []

    # Cada candidato também é normalizado
    # somente uma vez.
    for candidato in candidatos:
        candidato_normalizado = (
            normalizar_texto(candidato)
        )

        if candidato_normalizado:
            candidatos_normalizados.append(
                (
                    candidato,
                    candidato_normalizado,
                )
            )

    if not candidatos_normalizados:
        return []

    sugestoes = []

    for municipio in municipios:
        melhor_similaridade = 0.0
        melhor_candidato = ""

        for (
            candidato_original,
            candidato_normalizado,
        ) in candidatos_normalizados:
            similaridade = (
                calcular_similaridade_normalizada(
                    candidato_normalizado,
                    municipio[
                        "nomeNormalizado"
                    ],
                )
            )

            if (
                similaridade
                > melhor_similaridade
            ):
                melhor_similaridade = (
                    similaridade
                )
                melhor_candidato = (
                    candidato_original
                )

        sugestoes.append(
            {
                "municipio": municipio[
                    "municipio"
                ],
                "uf": municipio["uf"],
                "codigoIbge": municipio[
                    "codigoIbge"
                ],
                "similaridade": round(
                    melhor_similaridade,
                    4,
                ),
                "origemCandidato": (
                    melhor_candidato
                ),
            }
        )

    sugestoes.sort(
        key=lambda item: item[
            "similaridade"
        ],
        reverse=True,
    )

    return sugestoes[:limite]