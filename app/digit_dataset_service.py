import json
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from app.alinhamento_service import alinhar_documento
from app.bloco_identificacao_service import (
    preprocessar_cartao_sus,
    preprocessar_data_obito,
    preprocessar_hora,
)
from app.bloco_i_pipeline_service import (
    _preprocessar_data_nascimento,
    _preprocessar_idade,
)
from app.digit_service import (
    normalizar_celula_mnist_imagem,
    recortar_celulas_fixas,
)
from app.layout_service import recortar_campo_imagem_alinhada


RAIZ_PROJETO = Path(__file__).resolve().parents[1]
PASTA_DATASET = RAIZ_PROJETO / "data" / "digitos_formulario"
PASTA_AMOSTRAS = PASTA_DATASET / "amostras"
ARQUIVO_MANIFESTO = PASTA_DATASET / "manifesto.jsonl"
ARQUIVO_VALIDACAO = (
    RAIZ_PROJETO / "data" / "validacao_bloco_i_esperado.json"
)

_lock_dataset = Lock()


def _somente_digitos(valor: str | None) -> str | None:
    if valor is None or not valor.strip():
        return None
    return "".join(caractere for caractere in valor if caractere.isdigit())


def _validar_rotulos(rotulos: dict[str, str | None]) -> dict[str, str]:
    limites = {
        "dataObito": {8},
        "horaObito": {2, 4},
        "cartaoSus": {15},
        "dataNascimento": {8},
        "idade": {1, 2, 3},
    }
    normalizados = {}

    for campo, valor in rotulos.items():
        digitos = _somente_digitos(valor)

        if digitos is None:
            continue

        if not digitos:
            exemplos = {
                "dataObito": "21082026",
                "horaObito": "1527",
                "cartaoSus": "700821385000000",
                "dataNascimento": "28021958",
                "idade": "68",
            }
            raise ValueError(
                f"O campo {campo} não contém números. Digite o valor "
                f"verdadeiro escrito na ficha; por exemplo: "
                f"{exemplos[campo]}. Se esse campo não foi preenchido "
                "na DO, deixe-o completamente vazio."
            )

        if len(digitos) not in limites[campo]:
            esperados = ", ".join(
                str(item) for item in sorted(limites[campo])
            )
            raise ValueError(
                f"O campo {campo} recebeu {len(digitos)} dígitos; "
                f"eram esperados: {esperados}."
            )

        normalizados[campo] = digitos

    if not normalizados:
        raise ValueError(
            "Informe ao menos um valor numérico para preparar o dataset."
        )

    return normalizados


def _interpretar_posicoes_ignoradas(
    valor: str | None,
) -> set[tuple[str, int]]:
    if valor is None or not valor.strip():
        return set()

    ignoradas = set()

    for item in valor.split(","):
        partes = item.strip().split(":")

        if len(partes) != 2 or not partes[1].isdigit():
            raise ValueError(
                "Posições ignoradas devem usar o formato "
                "campo:posição, por exemplo cartaoSus:7."
            )

        ignoradas.add((partes[0], int(partes[1])))

    return ignoradas


def _arquivos_reservados_validacao() -> set[str]:
    if not ARQUIVO_VALIDACAO.exists():
        return set()

    dados = json.loads(ARQUIVO_VALIDACAO.read_text(encoding="utf-8"))
    return {
        Path(documento["arquivo"]).name.casefold()
        for documento in dados.get("documentos", [])
    }


def _hashes_reservados_validacao() -> set[str]:
    if not ARQUIVO_VALIDACAO.exists():
        return set()

    dados = json.loads(ARQUIVO_VALIDACAO.read_text(encoding="utf-8"))
    return {
        documento["sha256"].casefold()
        for documento in dados.get("documentos", [])
        if documento.get("sha256")
    }


def _recortar_componentes(
    imagem: np.ndarray,
    quantidade_esperada: int,
) -> list[np.ndarray]:
    cinza = (
        cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
        if imagem.ndim == 3
        else imagem.copy()
    )
    binaria = cv2.threshold(
        cinza,
        200,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]
    quantidade, _, estatisticas, _ = cv2.connectedComponentsWithStats(
        binaria,
        connectivity=8,
    )
    altura, largura = cinza.shape[:2]
    componentes = []

    for indice in range(1, quantidade):
        x, y, w, h, area = (
            int(valor) for valor in estatisticas[indice]
        )

        if area >= 8 and h >= altura * 0.20:
            componentes.append((x, y, w, h, area, 1))

    if len(componentes) < quantidade_esperada:
        raise ValueError(
            f"Foram localizados {len(componentes)} dígitos; "
            f"eram esperados {quantidade_esperada}."
        )

    componentes.sort(key=lambda item: item[0])

    # Um mesmo algarismo pode formar mais de um componente desconectado.
    # É comum no 4 manuscrito, por exemplo. Em vez de descartar o pedaço
    # menor, une o par vizinho cuja largura final mais se aproxima da
    # largura normal de um dígito para este campo.
    while len(componentes) > quantidade_esperada:
        altura_mediana = float(
            np.median([item[3] for item in componentes])
        )
        largura_alvo = max(4.0, altura_mediana * 0.55)
        melhor_indice = 0
        melhor_pontuacao = float("inf")

        for indice in range(len(componentes) - 1):
            esquerdo = componentes[indice]
            direito = componentes[indice + 1]
            inicio = min(esquerdo[0], direito[0])
            fim = max(
                esquerdo[0] + esquerdo[2],
                direito[0] + direito[2],
            )
            largura_unida = fim - inicio
            intervalo = max(
                0,
                direito[0] - (esquerdo[0] + esquerdo[2]),
            )
            pontuacao = (
                abs(largura_unida - largura_alvo)
                + intervalo * 0.50
            )

            if pontuacao < melhor_pontuacao:
                melhor_pontuacao = pontuacao
                melhor_indice = indice

        esquerdo = componentes[melhor_indice]
        direito = componentes[melhor_indice + 1]
        x = min(esquerdo[0], direito[0])
        y = min(esquerdo[1], direito[1])
        x_fim = max(
            esquerdo[0] + esquerdo[2],
            direito[0] + direito[2],
        )
        y_fim = max(
            esquerdo[1] + esquerdo[3],
            direito[1] + direito[3],
        )
        unido = (
            x,
            y,
            x_fim - x,
            y_fim - y,
            esquerdo[4] + direito[4],
            esquerdo[5] + direito[5],
        )
        componentes[
            melhor_indice:melhor_indice + 2
        ] = [unido]

    celulas = []

    for x, y, w, h, _, quantidade_partes in componentes:
        margem_x = max(4, round(w * 0.20))
        margem_y = max(4, round(h * 0.10))
        celula = cinza[
            max(0, y - margem_y):min(altura, y + h + margem_y),
            max(0, x - margem_x):min(largura, x + w + margem_x),
        ]

        if quantidade_partes > 1:
            invertida = cv2.threshold(
                celula,
                200,
                255,
                cv2.THRESH_BINARY_INV,
            )[1]
            qtd, _, estatisticas_locais, _ = (
                cv2.connectedComponentsWithStats(
                    invertida,
                    connectivity=8,
                )
            )
            partes = sorted(
                [
                    tuple(int(valor) for valor in estatisticas_locais[i])
                    for i in range(1, qtd)
                    if estatisticas_locais[i, cv2.CC_STAT_AREA] >= 8
                ],
                key=lambda item: item[0],
            )

            for esquerda, direita in zip(partes, partes[1:]):
                y_inicio = max(esquerda[1], direita[1])
                y_fim = min(
                    esquerda[1] + esquerda[3],
                    direita[1] + direita[3],
                )
                y_ponte = (
                    (y_inicio + y_fim) // 2
                    if y_inicio < y_fim
                    else (
                        esquerda[1]
                        + esquerda[3] // 2
                        + direita[1]
                        + direita[3] // 2
                    ) // 2
                )
                cv2.line(
                    invertida,
                    (esquerda[0] + esquerda[2] - 1, y_ponte),
                    (direita[0], y_ponte),
                    255,
                    1,
                )

            celula = cv2.bitwise_not(invertida)

        celulas.append(celula)

    return celulas


def _recortar_celulas_grade_sobreposta(
    imagem: np.ndarray,
    quantidade: int,
    sobreposicao: float = 0.20,
) -> list[np.ndarray]:
    """Divide a grade sem cortar traços que invadem a célula vizinha."""
    _, largura = imagem.shape[:2]
    largura_celula = largura / quantidade
    margem = largura_celula * sobreposicao
    celulas = []

    for indice in range(quantidade):
        x1 = max(
            0,
            int(round(indice * largura_celula - margem)),
        )
        x2 = min(
            largura,
            int(round((indice + 1) * largura_celula + margem)),
        )
        celulas.append(imagem[:, x1:x2])

    return celulas


def _preparar_campo(
    campo: str,
    imagem: np.ndarray,
    quantidade: int,
) -> list[np.ndarray]:
    if campo == "dataObito":
        processada = preprocessar_data_obito(imagem, reforcar_tracos=False)
        return recortar_celulas_fixas(processada, quantidade)

    if campo == "dataNascimento":
        processada = _preprocessar_data_nascimento(imagem)
        return recortar_celulas_fixas(processada, quantidade)

    if campo == "cartaoSus":
        processada = preprocessar_cartao_sus(imagem, reforcar_tracos=False)
        return _recortar_celulas_grade_sobreposta(
            processada,
            quantidade,
            sobreposicao=0.22,
        )

    if campo == "horaObito":
        processada = preprocessar_hora(imagem, reforcar_tracos=False)
        return _recortar_componentes(processada, quantidade)

    if campo == "idade":
        processada = _preprocessar_idade(imagem)
        return _recortar_componentes(processada, quantidade)

    raise ValueError(f"Campo numérico não configurado: {campo}.")


def preparar_amostras_numericas(
    conteudo: bytes,
    tipo_arquivo: str,
    rotulos: dict[str, str | None],
    ignorar_posicoes: str | None = None,
) -> tuple[list[dict], dict]:
    rotulos_normalizados = _validar_rotulos(rotulos)
    posicoes_ignoradas = _interpretar_posicoes_ignoradas(
        ignorar_posicoes
    )
    documento, metadados = alinhar_documento(conteudo, tipo_arquivo)
    tipo_formulario = metadados["tipoFormulario"]
    amostras = []

    for campo, digitos in rotulos_normalizados.items():
        recorte, _ = recortar_campo_imagem_alinhada(
            documento,
            tipo_formulario,
            campo,
        )
        celulas = _preparar_campo(campo, recorte, len(digitos))

        if len(celulas) != len(digitos):
            raise ValueError(
                f"A segmentação de {campo} produziu {len(celulas)} "
                f"células para {len(digitos)} rótulos."
            )

        for posicao, (celula, digito) in enumerate(
            zip(celulas, digitos, strict=True),
            start=1,
        ):
            amostras.append(
                {
                    "campo": campo,
                    "posicao": posicao,
                    "rotulo": digito,
                    "imagem": normalizar_celula_mnist_imagem(celula),
                    "ignorada": (campo, posicao) in posicoes_ignoradas,
                }
            )

    return amostras, metadados


def gerar_montagem_amostras(amostras: list[dict]) -> bytes:
    colunas = min(8, max(1, len(amostras)))
    linhas = (len(amostras) + colunas - 1) // colunas
    largura_bloco = 104
    altura_bloco = 126
    montagem = np.full(
        (linhas * altura_bloco, colunas * largura_bloco, 3),
        255,
        dtype=np.uint8,
    )

    for indice, amostra in enumerate(amostras):
        linha = indice // colunas
        coluna = indice % colunas
        x = coluna * largura_bloco
        y = linha * altura_bloco
        ampliada = cv2.resize(
            amostra["imagem"],
            (84, 84),
            interpolation=cv2.INTER_NEAREST,
        )
        montagem[y + 27:y + 111, x + 10:x + 94] = cv2.cvtColor(
            ampliada,
            cv2.COLOR_GRAY2BGR,
        )
        cv2.putText(
            montagem,
            f"{amostra['campo']}:{amostra['posicao']}",
            (x + 5, y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.29,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        ignorada = bool(amostra.get("ignorada"))
        cv2.putText(
            montagem,
            (
                "IGNORAR"
                if ignorada
                else f"rotulo={amostra['rotulo']}"
            ),
            (x + 12, y + 123),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (120, 120, 120) if ignorada else (0, 150, 0),
            1,
            cv2.LINE_AA,
        )

    sucesso, codificada = cv2.imencode(
        ".jpg",
        montagem,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError("Não foi possível gerar a montagem do dataset.")

    return codificada.tobytes()


def adicionar_amostras_numericas(
    conteudo: bytes,
    tipo_arquivo: str,
    nome_arquivo: str | None,
    rotulos: dict[str, str | None],
    ignorar_posicoes: str | None = None,
) -> dict:
    nome_normalizado = Path(nome_arquivo or "").name.casefold()
    hash_documento = sha256(conteudo).hexdigest()

    if (
        nome_normalizado in _arquivos_reservados_validacao()
        or hash_documento in _hashes_reservados_validacao()
    ):
        raise ValueError(
            "Este arquivo pertence ao conjunto de validação e não pode "
            "ser usado no treinamento. Envie outra ficha preenchida."
        )

    amostras, metadados = preparar_amostras_numericas(
        conteudo,
        tipo_arquivo,
        rotulos,
        ignorar_posicoes,
    )
    origem = hash_documento[:16]
    adicionadas = 0
    duplicadas = 0

    with _lock_dataset:
        PASTA_AMOSTRAS.mkdir(parents=True, exist_ok=True)
        registros_novos = []

        for amostra in amostras:
            if amostra.get("ignorada"):
                continue

            identidade = (
                f"{origem}:{amostra['campo']}:"
                f"{amostra['posicao']}:{amostra['rotulo']}"
            )
            identificador = sha256(identidade.encode("utf-8")).hexdigest()[:24]
            pasta_rotulo = PASTA_AMOSTRAS / amostra["rotulo"]
            pasta_rotulo.mkdir(parents=True, exist_ok=True)
            caminho = pasta_rotulo / f"{identificador}.png"

            if caminho.exists():
                duplicadas += 1
                continue

            if not cv2.imwrite(str(caminho), amostra["imagem"]):
                raise ValueError(f"Não foi possível salvar a amostra {caminho}.")

            registros_novos.append(
                {
                    "id": identificador,
                    "origemDocumento": origem,
                    "tipoFormulario": metadados["tipoFormulario"],
                    "campo": amostra["campo"],
                    "posicao": amostra["posicao"],
                    "rotulo": int(amostra["rotulo"]),
                    "arquivo": str(caminho.relative_to(RAIZ_PROJETO)),
                    "criadoEm": datetime.now(timezone.utc).isoformat(),
                }
            )
            adicionadas += 1

        if registros_novos:
            with ARQUIVO_MANIFESTO.open("a", encoding="utf-8") as arquivo:
                for registro in registros_novos:
                    arquivo.write(
                        json.dumps(registro, ensure_ascii=False) + "\n"
                    )

    return {
        "origemDocumento": origem,
        "tipoFormulario": metadados["tipoFormulario"],
        "amostrasPreparadas": len(amostras),
        "amostrasAdicionadas": adicionadas,
        "amostrasDuplicadas": duplicadas,
        "amostrasIgnoradas": sum(
            bool(amostra.get("ignorada"))
            for amostra in amostras
        ),
        "dataset": resumir_dataset_numerico(),
    }


def resumir_dataset_numerico() -> dict:
    registros = []

    if ARQUIVO_MANIFESTO.exists():
        registros = [
            json.loads(linha)
            for linha in ARQUIVO_MANIFESTO.read_text(
                encoding="utf-8"
            ).splitlines()
            if linha.strip()
        ]

    por_digito = Counter(str(item["rotulo"]) for item in registros)
    origens = {item["origemDocumento"] for item in registros}
    return {
        "totalAmostras": len(registros),
        "quantidadeDocumentos": len(origens),
        "amostrasPorDigito": {
            str(digito): por_digito.get(str(digito), 0)
            for digito in range(10)
        },
        "prontoParaTreinoInicial": (
            len(origens) >= 3
            and all(por_digito.get(str(digito), 0) >= 5 for digito in range(10))
        ),
        "criterioTreinoInicial": (
            "Pelo menos 3 documentos e 5 exemplos de cada dígito."
        ),
    }
