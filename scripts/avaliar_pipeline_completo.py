import argparse
import json
import sys
import unicodedata
from pathlib import Path


RAIZ_PROJETO = Path(__file__).resolve().parents[1]
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from app.declaracao_obito_pipeline_service import (  # noqa: E402
    extrair_declaracao_obito,
)


def _normalizar(valor) -> str | None:
    if valor is None:
        return None
    texto = unicodedata.normalize("NFKD", str(valor))
    texto = "".join(
        caractere
        for caractere in texto
        if not unicodedata.combining(caractere)
    )
    return " ".join(texto.casefold().split())


def _obter_campo(resultado: dict, caminho: str) -> dict:
    bloco, campo = caminho.split(".", 1)
    return resultado.get("blocos", {}).get(bloco, {}).get(
        "campos", {}
    ).get(campo, {})


def _avaliar_documento(documento: dict, base: Path) -> dict:
    caminho = Path(documento["arquivo"])
    if not caminho.is_absolute():
        caminho = (base / caminho).resolve()
    if not caminho.exists():
        raise FileNotFoundError(f"Documento não encontrado: {caminho}")

    resultado = extrair_declaracao_obito(
        caminho.read_bytes(),
        "application/pdf" if caminho.suffix.lower() == ".pdf" else "image/jpeg",
    )
    campos_avaliados = []

    for identificador, esperado in documento.get("campos", {}).items():
        campo = _obter_campo(resultado, identificador)
        valor = campo.get("valor")
        sugestao = campo.get("valorSugerido")
        leitura = valor if valor not in (None, "") else sugestao
        correto = _normalizar(leitura) == _normalizar(esperado)
        automatico = valor not in (None, "")
        campos_avaliados.append(
            {
                "campo": identificador,
                "esperado": esperado,
                "valor": valor,
                "valorSugerido": sugestao,
                "leituraConsiderada": leitura,
                "correto": correto,
                "automatico": automatico,
                "erroAutomatico": automatico and not correto,
                "revisaoNecessaria": bool(
                    campo.get("revisaoNecessaria", False)
                ),
            }
        )

    return {
        "arquivo": str(caminho),
        "status": resultado["status"],
        "duracaoSegundos": resultado["processamento"]["duracaoSegundos"],
        "blocosComErro": resultado["resumo"]["blocosComErro"],
        "campos": campos_avaliados,
    }


def _percentual(numerador: int, denominador: int) -> float | None:
    if not denominador:
        return None
    return round(100 * numerador / denominador, 2)


def _resumir(documentos: list[dict]) -> dict:
    campos = [
        campo
        for documento in documentos
        for campo in documento["campos"]
    ]
    automaticos = [campo for campo in campos if campo["automatico"]]
    corretos = [campo for campo in campos if campo["correto"]]
    erros_automaticos = [
        campo for campo in campos if campo["erroAutomatico"]
    ]
    revisoes = [
        campo for campo in campos if campo["revisaoNecessaria"]
    ]
    duracoes = [documento["duracaoSegundos"] for documento in documentos]

    return {
        "documentos": len(documentos),
        "camposAvaliados": len(campos),
        "camposCorretos": len(corretos),
        "taxaAcertoLeituraPercentual": _percentual(
            len(corretos), len(campos)
        ),
        "camposAutomaticos": len(automaticos),
        "errosAutomaticos": len(erros_automaticos),
        "precisaoAutomaticaPercentual": _percentual(
            len(automaticos) - len(erros_automaticos),
            len(automaticos),
        ),
        "camposParaRevisao": len(revisoes),
        "tempoMedioSegundos": (
            round(sum(duracoes) / len(duracoes), 3) if duracoes else None
        ),
    }


def _markdown(relatorio: dict) -> str:
    resumo = relatorio["resumo"]
    linhas = [
        "# Avaliação do pipeline completo",
        "",
        f"- Documentos: {resumo['documentos']}",
        f"- Campos avaliados: {resumo['camposAvaliados']}",
        f"- Taxa de acerto da leitura: {resumo['taxaAcertoLeituraPercentual']}%",
        f"- Campos automáticos: {resumo['camposAutomaticos']}",
        f"- Erros automáticos: {resumo['errosAutomaticos']}",
        f"- Precisão automática: {resumo['precisaoAutomaticaPercentual']}%",
        f"- Campos para revisão: {resumo['camposParaRevisao']}",
        f"- Tempo médio: {resumo['tempoMedioSegundos']} s",
        "",
        "## Documentos",
        "",
    ]
    for documento in relatorio["documentos"]:
        linhas.extend(
            [
                f"### {Path(documento['arquivo']).name}",
                "",
                f"Status: `{documento['status']}`; tempo: "
                f"{documento['duracaoSegundos']} s; blocos com erro: "
                f"{documento['blocosComErro'] or 'nenhum'}.",
                "",
            ]
        )
    return "\n".join(linhas)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avalia o pipeline completo usando um gabarito JSON."
    )
    parser.add_argument("--gabarito", required=True, type=Path)
    parser.add_argument(
        "--saida",
        type=Path,
        default=RAIZ_PROJETO / "relatorios" / "avaliacao_pipeline_completo",
    )
    argumentos = parser.parse_args()
    gabarito = json.loads(
        argumentos.gabarito.read_text(encoding="utf-8")
    )
    documentos = [
        _avaliar_documento(documento, argumentos.gabarito.parent)
        for documento in gabarito["documentos"]
    ]
    relatorio = {
        "versao": "avaliacao-pipeline-v1",
        "resumo": _resumir(documentos),
        "documentos": documentos,
    }
    argumentos.saida.parent.mkdir(parents=True, exist_ok=True)
    argumentos.saida.with_suffix(".json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    argumentos.saida.with_suffix(".md").write_text(
        _markdown(relatorio),
        encoding="utf-8",
    )
    print(json.dumps(relatorio["resumo"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
