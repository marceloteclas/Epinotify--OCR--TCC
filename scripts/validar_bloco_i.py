import argparse
import json
import re
import sys
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path


RAIZ_PROJETO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_PROJETO))

from app.bloco_i_pipeline_service import extrair_bloco_i


CAMPOS_TEXTO = {
    "naturalidade",
    "nomeFalecido",
    "nomePai",
    "nomeMae",
    "ocupacaoHabitual",
}

CAMPOS_IDENTIFICADORES = {
    "cartaoSus",
    "dataObito",
    "dataNascimento",
    "horaObito",
    "idade",
}


def normalizar_texto(valor):
    if valor is None:
        return None

    if isinstance(valor, (int, float)):
        return str(valor)

    texto = unicodedata.normalize("NFKD", str(valor))
    texto = "".join(
        caractere
        for caractere in texto
        if not unicodedata.combining(caractere)
    )
    partes = re.findall(r"[a-z0-9]+", texto.casefold())
    return " ".join(partes)


def primeiro_valor(resultado, *chaves):
    for chave in chaves:
        valor = resultado.get(chave)

        if valor is not None and valor != "":
            return valor

    return None


def valor_observado(campo, resultado):
    if campo == "naturalidade":
        return primeiro_valor(
            resultado,
            "textoReconhecido",
            "valor",
            "valorSugerido",
        )

    if campo in {
        "nomeFalecido",
        "nomePai",
        "nomeMae",
    }:
        return primeiro_valor(
            resultado,
            "textoReconhecido",
            "valorSugerido",
            "valor",
        )

    if campo == "ocupacaoHabitual":
        return {
            "texto": primeiro_valor(
                resultado,
                "textoReconhecido",
                "valorSugerido",
                "valor",
            ),
            "codigoCboPreenchido": resultado.get(
                "codigoCboPredicaoDireta"
            ),
        }

    return primeiro_valor(
        resultado,
        "valor",
        "valorSugerido",
        "dataFormatada",
        "horaFormatada",
        "numeroFormatado",
        "digitosReconhecidos",
    )


def comparar_escalar(campo, esperado, observado):
    esperado_normalizado = normalizar_texto(esperado)
    observado_normalizado = normalizar_texto(observado)

    if esperado_normalizado is None:
        correto = observado_normalizado is None
        return {
            "status": "vazio-correto" if correto else "divergente",
            "aceito": correto,
            "similaridade": 1.0 if correto else 0.0,
        }

    if observado_normalizado is None:
        return {
            "status": "não reconhecido",
            "aceito": False,
            "similaridade": 0.0,
        }

    if esperado_normalizado == observado_normalizado:
        return {
            "status": "correto",
            "aceito": True,
            "similaridade": 1.0,
        }

    similaridade = SequenceMatcher(
        None,
        esperado_normalizado,
        observado_normalizado,
    ).ratio()
    aproximado = (
        campo in CAMPOS_TEXTO
        and similaridade >= 0.88
    )

    return {
        "status": "aproximado" if aproximado else "divergente",
        "aceito": aproximado,
        "similaridade": round(similaridade, 4),
    }


def comparar_campo(campo, esperado, observado):
    if campo != "ocupacaoHabitual":
        return comparar_escalar(
            campo,
            esperado,
            observado,
        )

    texto = comparar_escalar(
        campo,
        esperado.get("texto"),
        observado.get("texto"),
    )
    codigo = comparar_escalar(
        "codigoCbo",
        esperado.get("codigoCboPreenchido"),
        observado.get("codigoCboPreenchido"),
    )
    aceito = texto["aceito"] and codigo["aceito"]

    return {
        "status": "correto" if aceito else "divergente",
        "aceito": aceito,
        "similaridade": texto["similaridade"],
        "componentes": {
            "texto": texto,
            "codigoCboPreenchido": codigo,
        },
    }


def carregar_resultado(documento, diretorio_pdfs, resultados_prontos):
    if resultados_prontos is not None:
        caminho = resultados_prontos / documento["resultadoArquivo"]
        return json.loads(caminho.read_text(encoding="utf-8"))

    caminho_pdf = diretorio_pdfs / documento["arquivo"]

    if not caminho_pdf.exists():
        raise FileNotFoundError(
            f"PDF de validação não encontrado: {caminho_pdf}"
        )

    return extrair_bloco_i(
        caminho_pdf.read_bytes(),
        "application/pdf",
    )


def validar_documento(documento, resultado):
    verificacoes = []

    for campo, esperado in documento["esperado"].items():
        resultado_campo = resultado.get("campos", {}).get(campo, {})
        observado = valor_observado(campo, resultado_campo)
        comparacao = comparar_campo(
            campo,
            esperado,
            observado,
        )
        revisao = bool(
            resultado_campo.get("revisaoNecessaria", False)
        )
        falso_automatico = (
            not comparacao["aceito"]
            and not revisao
        )
        verificacoes.append(
            {
                "campo": campo,
                "esperado": esperado,
                "observado": observado,
                **comparacao,
                "revisaoInformada": revisao,
                "falsoAutomatico": falso_automatico,
            }
        )

    return {
        "id": documento["id"],
        "arquivo": documento["arquivo"],
        "tipoFormulario": resultado.get("tipoFormulario"),
        "versaoPipeline": resultado.get("versaoPipeline"),
        "camposComErro": resultado.get("camposComErro", []),
        "verificacoes": verificacoes,
    }


def resumir(validacoes):
    verificacoes = [
        item
        for documento in validacoes
        for item in documento["verificacoes"]
    ]
    total = len(verificacoes)
    aceitos = sum(item["aceito"] for item in verificacoes)
    falsos_automaticos = sum(
        item["falsoAutomatico"] for item in verificacoes
    )
    erros_execucao = sum(
        len(documento["camposComErro"])
        for documento in validacoes
    )
    por_campo = {}

    for item in verificacoes:
        resumo = por_campo.setdefault(
            item["campo"],
            {"total": 0, "aceitos": 0, "falsosAutomaticos": 0},
        )
        resumo["total"] += 1
        resumo["aceitos"] += int(item["aceito"])
        resumo["falsosAutomaticos"] += int(
            item["falsoAutomatico"]
        )

    for resumo in por_campo.values():
        resumo["taxaAcerto"] = round(
            resumo["aceitos"] / max(resumo["total"], 1),
            4,
        )

    taxa = round(aceitos / max(total, 1), 4)
    aprovado = (
        erros_execucao == 0
        and falsos_automaticos == 0
        and taxa >= 0.90
    )

    return {
        "totalVerificacoes": total,
        "aceitos": aceitos,
        "divergentes": total - aceitos,
        "taxaAcerto": taxa,
        "falsosAutomaticos": falsos_automaticos,
        "errosExecucao": erros_execucao,
        "porCampo": por_campo,
        "criteriosEncerramento": {
            "taxaMinima": 0.90,
            "maximoFalsosAutomaticos": 0,
            "maximoErrosExecucao": 0,
        },
        "blocoIAprovado": aprovado,
    }


def exibir_valor(valor):
    if valor is None:
        return "-"

    if isinstance(valor, dict):
        return "; ".join(
            f"{chave}={exibir_valor(conteudo)}"
            for chave, conteudo in valor.items()
        )

    return str(valor).replace("|", "\\|")


def gerar_markdown(relatorio):
    resumo = relatorio["resumo"]
    situacao = (
        "APROVADO"
        if resumo["blocoIAprovado"]
        else "NÃO APROVADO"
    )
    linhas = [
        "# Validação do Bloco I - Identificação",
        "",
        f"- Situação: **{situacao}**",
        f"- Pipeline: `{relatorio['versaoPipeline']}`",
        f"- Verificações aceitas: {resumo['aceitos']} de "
        f"{resumo['totalVerificacoes']}",
        f"- Taxa de acerto: {resumo['taxaAcerto'] * 100:.1f}%",
        f"- Falsos automáticos: {resumo['falsosAutomaticos']}",
        f"- Erros de execução: {resumo['errosExecucao']}",
        "",
        "Um falso automático ocorre quando o sistema entrega um valor "
        "incorreto sem solicitar revisão humana.",
        "",
        "## Resultado por campo",
        "",
        "| Campo | Acertos | Total | Taxa | Falsos automáticos |",
        "|---|---:|---:|---:|---:|",
    ]

    for campo, item in resumo["porCampo"].items():
        linhas.append(
            f"| {campo} | {item['aceitos']} | {item['total']} | "
            f"{item['taxaAcerto'] * 100:.1f}% | "
            f"{item['falsosAutomaticos']} |"
        )

    linhas.extend(
        [
            "",
            "## Comparação detalhada",
            "",
            "| Documento | Campo | Esperado | Observado | Status | Revisão |",
            "|---|---|---|---|---|---|",
        ]
    )

    for documento in relatorio["documentos"]:
        for item in documento["verificacoes"]:
            linhas.append(
                f"| {documento['id']} | {item['campo']} | "
                f"{exibir_valor(item['esperado'])} | "
                f"{exibir_valor(item['observado'])} | "
                f"{item['status']} | "
                f"{'sim' if item['revisaoInformada'] else 'não'} |"
            )

    return "\n".join(linhas) + "\n"


def criar_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Valida a extração do Bloco I nas três DOs de referência."
        )
    )
    parser.add_argument(
        "--diretorio-pdfs",
        type=Path,
        default=Path.home() / "Downloads",
    )
    parser.add_argument(
        "--manifesto",
        type=Path,
        default=(
            RAIZ_PROJETO
            / "data"
            / "validacao_bloco_i_esperado.json"
        ),
    )
    parser.add_argument(
        "--resultados-prontos",
        type=Path,
        help="Usa JSONs previamente extraídos e não executa o HTR.",
    )
    parser.add_argument(
        "--saida-json",
        type=Path,
        default=(
            RAIZ_PROJETO
            / "relatorios"
            / "validacao_bloco_i.json"
        ),
    )
    parser.add_argument(
        "--saida-md",
        type=Path,
        default=(
            RAIZ_PROJETO
            / "relatorios"
            / "validacao_bloco_i.md"
        ),
    )
    return parser


def main():
    argumentos = criar_parser().parse_args()
    manifesto = json.loads(
        argumentos.manifesto.read_text(encoding="utf-8")
    )
    validacoes = []

    for documento in manifesto["documentos"]:
        print(f"Validando {documento['arquivo']}...")
        resultado = carregar_resultado(
            documento,
            argumentos.diretorio_pdfs,
            argumentos.resultados_prontos,
        )
        validacoes.append(
            validar_documento(documento, resultado)
        )

    resumo = resumir(validacoes)
    relatorio = {
        "geradoEm": datetime.now().astimezone().isoformat(),
        "referencia": manifesto["versao"],
        "versaoPipeline": (
            validacoes[0].get("versaoPipeline")
            if validacoes
            else None
        ),
        "resumo": resumo,
        "documentos": validacoes,
    }
    argumentos.saida_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    argumentos.saida_md.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    argumentos.saida_json.write_text(
        json.dumps(
            relatorio,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    argumentos.saida_md.write_text(
        gerar_markdown(relatorio),
        encoding="utf-8",
    )
    print(
        f"Taxa de acerto: {resumo['taxaAcerto'] * 100:.1f}%"
    )
    print(
        "Bloco I: "
        + (
            "APROVADO"
            if resumo["blocoIAprovado"]
            else "NÃO APROVADO"
        )
    )
    print(f"Relatório JSON: {argumentos.saida_json}")
    print(f"Relatório Markdown: {argumentos.saida_md}")


if __name__ == "__main__":
    main()
