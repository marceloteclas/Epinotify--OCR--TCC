"""Extração estruturada de Declarações de Óbito com IA multimodal.

O contrato deste módulo é independente do provedor. Gemini e OpenAI produzem
o mesmo modelo estruturado, e o pipeline tradicional permanece disponível.
"""

from __future__ import annotations

from datetime import datetime
import os
import re
from typing import Literal

import cv2
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, create_model

from app.alinhamento_service import alinhar_documento
from app.ia_providers import extrair_com_provedor
from app.layout_service import recortar_campo_imagem_alinhada


load_dotenv()


CAMPOS_POR_BLOCO: dict[str, tuple[str, ...]] = {
    "I": (
        "tipoObito", "dataObito", "horaObito", "cartaoSus",
        "naturalidade", "nomeFalecido", "nomePai", "nomeMae",
        "dataNascimento", "idade", "sexo", "racaCor",
        "situacaoConjugal", "escolaridade", "ocupacaoHabitual",
    ),
    "II": (
        "logradouroResidencia", "numeroResidencia",
        "complementoResidencia", "cepResidencia",
        "bairroDistritoResidencia", "codigoBairroDistritoResidencia",
        "municipioResidencia", "codigoMunicipioResidencia", "ufResidencia",
    ),
    "III": (
        "localOcorrenciaObito", "estabelecimentoOcorrencia", "codigoCnes",
        "enderecoOcorrencia", "numeroOcorrencia", "complementoOcorrencia",
        "cepOcorrencia", "bairroDistritoOcorrencia",
        "codigoBairroDistritoOcorrencia", "municipioOcorrencia",
        "codigoMunicipioOcorrencia", "ufOcorrencia",
    ),
    "IV": (
        "idadeMae", "escolaridadeMae", "ocupacaoHabitualMae", "codigoCboMae",
        "numeroFilhosNascidosVivos", "numeroPerdasFetaisAbortos",
        "semanasGestacao", "tipoGravidez", "tipoParto", "morteRelacaoParto",
        "pesoNascer", "numeroDeclaracaoNascidoVivo",
    ),
    "V": (
        "morteMulherIdadeFertil", "assistenciaMedica", "necropsia",
        "causaParteIa", "tempoParteIa", "cidParteIa", "causaParteIb",
        "tempoParteIb", "cidParteIb", "causaParteIc", "tempoParteIc",
        "cidParteIc", "causaParteId", "tempoParteId", "cidParteId",
        "outrasCondicoesParteII", "tempoParteII", "cidParteII",
    ),
    "VI": (
        "nomeMedico", "crm", "obitoAtestadoPorMedico", "municipioUfSvoIml",
        "meioContatoMedico", "dataAtestado",
    ),
    "VII": (
        "tipoMorteNaoNatural", "acidenteTrabalho", "fonteInformacao",
        "descricaoSumariaEvento", "tipoLocalAcidenteViolencia",
        "logradouroAcidenteViolencia", "numeroAcidenteViolencia",
        "bairroAcidenteViolencia", "municipioAcidenteViolencia",
        "ufAcidenteViolencia",
    ),
    "VIII": (
        "cartorioRegistroCivil", "codigoCartorio", "registroCartorio",
        "dataRegistroCartorio", "ufCartorio",
    ),
    "IX": (
        "declaranteLocalidadeSemMedico", "testemunhaA", "testemunhaB",
    ),
}


NOMES_BLOCOS = {
    "I": "Identificação",
    "II": "Residência",
    "III": "Ocorrência",
    "IV": "Fetal ou menor de 1 ano",
    "V": "Condições e causas do óbito",
    "VI": "Médico",
    "VII": "Causas externas",
    "VIII": "Cartório",
    "IX": "Localidade sem médico",
}


def _modelo_bloco(nome: str, campos: tuple[str, ...]) -> type[BaseModel]:
    return create_model(
        nome,
        __config__=ConfigDict(extra="forbid"),
        **{campo: (str | None, ...) for campo in campos},
    )


MODELOS_BLOCOS = {
    identificador: _modelo_bloco(f"Bloco{identificador}Multimodal", campos)
    for identificador, campos in CAMPOS_POR_BLOCO.items()
}


class BlocosMultimodais(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    bloco_i: MODELOS_BLOCOS["I"] = Field(alias="I")
    bloco_ii: MODELOS_BLOCOS["II"] = Field(alias="II")
    bloco_iii: MODELOS_BLOCOS["III"] = Field(alias="III")
    bloco_iv: MODELOS_BLOCOS["IV"] = Field(alias="IV")
    bloco_v: MODELOS_BLOCOS["V"] = Field(alias="V")
    bloco_vi: MODELOS_BLOCOS["VI"] = Field(alias="VI")
    bloco_vii: MODELOS_BLOCOS["VII"] = Field(alias="VII")
    bloco_viii: MODELOS_BLOCOS["VIII"] = Field(alias="VIII")
    bloco_ix: MODELOS_BLOCOS["IX"] = Field(alias="IX")


class DeclaracaoMultimodal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tipoFormulario: Literal["do-epidemiologica-a4", "do-oficial-01-14"]
    blocos: BlocosMultimodais


CAMPOS_REFINAMENTO_NUMERICO: dict[str, tuple[str, str]] = {
    "dataObito": ("I", "Data do obito"),
    "horaObito": ("I", "Hora do obito"),
    "cartaoSus": ("I", "Cartao SUS"),
    "dataNascimento": ("I", "Data de nascimento"),
    "idade": ("I", "Idade"),
    "numeroResidencia": ("II", "Numero residencia"),
    "cepResidencia": ("II", "CEP residencia"),
    "codigoCnes": ("III", "Codigo CNES"),
    "numeroOcorrencia": ("III", "Numero ocorrencia"),
    "cepOcorrencia": ("III", "CEP ocorrencia"),
    "crm": ("VI", "CRM"),
    "meioContatoMedico": ("VI", "Contato medico"),
    "dataAtestado": ("VI", "Data do atestado"),
    "codigoCartorio": ("VIII", "Codigo cartorio"),
    "registroCartorio": ("VIII", "Registro cartorio"),
    "dataRegistroCartorio": ("VIII", "Data do registro"),
}

# Campos em que uma leitura da página inteira costuma confundir texto impresso
# com marcação manuscrita. O recorte ampliado funciona como uma confirmação
# visual conservadora: sem marca visível, o valor deve permanecer vazio.
CAMPOS_REFINAMENTO_MARCACAO: dict[str, tuple[str, str]] = {
    "tipoObito": ("I", "Tipo de obito"),
    "racaCor": ("I", "Raca ou cor"),
    "escolaridade": ("I", "Escolaridade"),
    "localOcorrenciaObito": ("III", "Local da ocorrencia"),
    "morteMulherIdadeFertil": ("V", "Obito de mulher em idade fertil"),
    "assistenciaMedica": ("V", "Assistencia medica"),
    "necropsia": ("V", "Necropsia"),
    "obitoAtestadoPorMedico": ("VI", "Obito atestado por"),
}

# A leitura isolada destas linhas reduz a troca entre a linha D da Parte I e a
# caixa inferior da Parte II. O identificador fora do recorte informa apenas a
# posição física; o modelo não deve reorganizar causas por significado.
CAMPOS_REFINAMENTO_POSICIONAL: dict[str, tuple[str, str]] = {
    "causaParteId": ("V", "Causa Parte I linha D"),
    "cidParteId": ("V", "CID Parte I linha D"),
    "outrasCondicoesParteII": ("V", "Outras condicoes Parte II"),
    "cidParteII": ("V", "CID Parte II"),
}

CAMPOS_REFINAMENTO_CRITICO = {
    **CAMPOS_REFINAMENTO_NUMERICO,
    **CAMPOS_REFINAMENTO_MARCACAO,
    **CAMPOS_REFINAMENTO_POSICIONAL,
}


RefinamentoNumerico = create_model(
    "RefinamentoNumerico",
    __config__=ConfigDict(extra="forbid"),
    **{
        campo: (str | None, ...)
        for campo in CAMPOS_REFINAMENTO_CRITICO
    },
)


PROMPT_EXTRACAO = """
Você é um extrator documental especializado na Declaração de Óbito brasileira.
Leia visualmente todo o documento e transcreva somente o que está realmente
preenchido à mão, digitado, carimbado ou claramente marcado no campo correto.

Regras obrigatórias:
1. Texto impresso do formulário, exemplos, rótulos e números dos campos não são
   valores preenchidos.
2. Campo sem conteúdo deve ser null. Nunca complete, deduza ou invente dados.
3. Uma opção só está selecionada quando existe marca visível dentro da caixa.
4. Se duas opções estiverem ambíguas, retorne null em vez de escolher uma.
5. Preserve nomes e textos como aparecem, corrigindo apenas espaçamento óbvio.
6. Datas devem usar DD/MM/AAAA e horas HH:MM. Se algum dígito estiver ilegível,
   retorne null para o campo inteiro.
7. CNS, CEP, CNES, CRM, CBO, CID e demais códigos devem conter apenas os
   caracteres realmente visíveis; não complete dígitos ausentes.
8. Nos Blocos IV, VII, VIII e IX, retorne todos os campos como null quando o
   bloco não estiver preenchido ou não for aplicável.
9. Para marcações, use os textos do formulário, por exemplo: fetal, não fetal,
   masculino, feminino, hospital, domicílio, sim, não ou ignorado.
10. Faça uma segunda conferência visual antes de responder, com atenção especial
    a datas, nomes, códigos e falsos positivos em campos vazios.
11. Nunca escolha "ignorado", "não", "assistente" ou qualquer outra opção só
    porque o texto está impresso. É indispensável existir tinta ou marca dentro
    da caixa correspondente; sem essa evidência, retorne null.
12. Nas causas da morte, preserve rigorosamente a posição física: cada texto e
    CID das linhas A, B, C e D pertencem à própria linha. A Parte II é somente a
    caixa inferior separada; nunca mova uma causa da linha D para a Parte II.

Preencha exatamente o esquema estruturado fornecido. Todos os campos existem no
esquema; use null nos que não forem encontrados.
""".strip()


PROMPT_REFINAMENTO_NUMERICO = """
Esta imagem é um painel de recortes críticos ampliados de uma Declaração de Óbito.
Cada célula possui, fora do formulário, um identificador como I.dataObito.

Transcreva exclusivamente o conteúdo manuscrito ou digitado dentro do recorte
correspondente. Ignore o título externo da célula, rótulos impressos, números do
formulário, linhas e grades. Não use a leitura anterior e não deduza valores.

Regras:
- campo realmente vazio ou ilegível: null;
- datas: DD/MM/AAAA, conferindo individualmente os oito dígitos;
- hora: HH:MM;
- CNS, CEP, CNES, CRM, telefone, códigos e registros: preserve exatamente os
  dígitos visíveis, sem completar nem retirar zeros à esquerda;
- número de endereço: preserve também S/N quando estiver escrito;
- campos de opções: retorne a opção somente quando houver marca ou tinta
  visivelmente dentro da caixa; texto impresso sem marca significa null;
- "ignorado", "não" e "assistente" não são valores padrão e também exigem
  marca visível na respectiva caixa;
- nas causas, transcreva cada recorte na posição indicada. Linha D e Parte II
  são regiões diferentes; não mova conteúdo entre elas;
- faça uma segunda inspeção visual antes de responder.

Preencha todos os campos do esquema, usando null quando necessário.
""".strip()


def _booleano_ambiente(nome: str, padrao: bool) -> bool:
    valor = os.getenv(nome)
    if valor is None:
        return padrao
    return valor.strip().lower() in {"1", "true", "sim", "yes", "on"}


def _celula_recorte(
    recorte: np.ndarray,
    identificador: str,
    largura: int = 720,
    altura: int = 220,
) -> np.ndarray:
    celula = np.full((altura, largura, 3), 255, dtype=np.uint8)
    cv2.putText(
        celula,
        identificador,
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        celula,
        (8, 42),
        (largura - 8, altura - 8),
        (120, 120, 120),
        1,
    )

    limite_largura = largura - 28
    limite_altura = altura - 66
    h, w = recorte.shape[:2]
    escala = min(limite_largura / w, limite_altura / h)
    nova_largura = max(1, int(round(w * escala)))
    nova_altura = max(1, int(round(h * escala)))
    interpolacao = cv2.INTER_CUBIC if escala > 1 else cv2.INTER_AREA
    ampliado = cv2.resize(
        recorte,
        (nova_largura, nova_altura),
        interpolation=interpolacao,
    )
    x = (largura - nova_largura) // 2
    y = 50 + (limite_altura - nova_altura) // 2
    celula[y:y + nova_altura, x:x + nova_largura] = ampliado
    return celula


def _gerar_painel_refinamento(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    imagem, metadados = alinhar_documento(conteudo, tipo_arquivo)
    tipo_formulario = metadados["tipoFormulario"]
    celulas = []

    for campo, (bloco, _) in CAMPOS_REFINAMENTO_CRITICO.items():
        recorte, _ = recortar_campo_imagem_alinhada(
            imagem,
            tipo_formulario,
            campo,
        )
        if campo == "codigoCartorio":
            # A borda direita da caixa livre pode ser confundida com o
            # algarismo 1. Retira somente a espessura visual dessa divisória.
            corte = max(2, int(round(recorte.shape[1] * 0.03)))
            recorte = recorte[:, :-corte]
        celulas.append(_celula_recorte(recorte, f"{bloco}.{campo}"))

    if len(celulas) % 2:
        celulas.append(np.full_like(celulas[0], 255))
    linhas = [
        np.hstack(celulas[indice:indice + 2])
        for indice in range(0, len(celulas), 2)
    ]
    painel = np.vstack(linhas)
    sucesso, codificada = cv2.imencode(
        ".jpg",
        painel,
        [cv2.IMWRITE_JPEG_QUALITY, 98],
    )
    if not sucesso:
        raise ValueError(
            "Não foi possível preparar os recortes numéricos para a IA."
        )
    return codificada.tobytes(), metadados


def _mesclar_refinamento(
    declaracao: DeclaracaoMultimodal,
    refinamento: BaseModel,
) -> tuple[DeclaracaoMultimodal, set[str], dict[str, dict[str, str]]]:
    dados = declaracao.model_dump(by_alias=True)
    refinados: set[str] = set()
    divergencias: dict[str, dict[str, str]] = {}
    valores = refinamento.model_dump()

    campos_em_que_vazio_confirma_ausencia = {
        *CAMPOS_REFINAMENTO_MARCACAO,
        *CAMPOS_REFINAMENTO_POSICIONAL,
    }

    for campo, (bloco, _) in CAMPOS_REFINAMENTO_CRITICO.items():
        valor = _normalizar_valor(valores.get(campo))
        if valor is None:
            if campo in campos_em_que_vazio_confirma_ausencia:
                dados["blocos"][bloco][campo] = None
                refinados.add(f"{bloco}.{campo}")
            continue
        normalizado, aviso = _validar_campo(campo, valor)
        # Um recorte que ainda não obedece à estrutura esperada não deve
        # substituir a leitura global, pois pode ser um rótulo impresso.
        if aviso is not None:
            continue
        valor_global = _normalizar_valor(dados["blocos"][bloco][campo])
        global_normalizado, aviso_global = _validar_campo(
            campo,
            valor_global,
        )
        # Quando duas leituras válidas de um número ou data divergem, nenhuma
        # delas possui evidência suficiente para substituir silenciosamente a
        # outra. Preserva a leitura global e expõe a divergência para revisão.
        if (
            campo in CAMPOS_REFINAMENTO_NUMERICO
            and global_normalizado is not None
            and aviso_global is None
            and global_normalizado != normalizado
        ):
            divergencias[f"{bloco}.{campo}"] = {
                "leituraGlobal": global_normalizado,
                "leituraRecorte": normalizado,
            }
            continue
        dados["blocos"][bloco][campo] = normalizado
        refinados.add(f"{bloco}.{campo}")

    return (
        DeclaracaoMultimodal.model_validate(dados),
        refinados,
        divergencias,
    )


CAMPOS_DATA = {
    "dataObito",
    "dataNascimento",
    "dataAtestado",
    "dataRegistroCartorio",
}

CAMPOS_DIGITOS_EXATOS = {
    "cartaoSus": 15,
    "cepResidencia": 8,
    "cepOcorrencia": 8,
    "codigoCnes": 7,
    "codigoCboMae": 6,
    "numeroDeclaracaoNascidoVivo": 11,
    "codigoMunicipioResidencia": 7,
    "codigoMunicipioOcorrencia": 7,
}

CAMPOS_NUMERICOS_VARIAVEIS = {
    "idade",
    "idadeMae",
    "numeroFilhosNascidosVivos",
    "numeroPerdasFetaisAbortos",
    "semanasGestacao",
    "pesoNascer",
    "codigoBairroDistritoResidencia",
    "codigoBairroDistritoOcorrencia",
    "crm",
    "codigoCartorio",
    "registroCartorio",
}


def _somente_digitos(valor: str) -> str | None:
    if not re.fullmatch(r"[\d\s./-]+", valor):
        return None
    return re.sub(r"\D", "", valor)


def _validar_campo(
    campo: str,
    valor: str | None,
) -> tuple[str | None, str | None]:
    valor = _normalizar_valor(valor)
    if valor is None:
        return None, None

    if campo in CAMPOS_DATA:
        digitos = _somente_digitos(valor)
        if digitos is None or len(digitos) != 8:
            return valor, (
                "A IA retornou uma data fora do formato DD/MM/AAAA; "
                "confira todos os dígitos no documento."
            )
        normalizada = f"{digitos[:2]}/{digitos[2:4]}/{digitos[4:]}"
        try:
            datetime.strptime(normalizada, "%d/%m/%Y")
        except ValueError:
            return valor, (
                "A IA retornou uma data de calendário inválida; "
                "confira todos os dígitos no documento."
            )
        return normalizada, None

    if campo == "horaObito":
        correspondencia = re.fullmatch(
            r"\s*(\d{1,2})\s*[:hH]\s*(\d{2})\s*",
            valor,
        )
        if correspondencia is None:
            return valor, (
                "A IA retornou um horário fora do formato HH:MM; "
                "confira o campo no documento."
            )
        hora, minuto = map(int, correspondencia.groups())
        if hora > 23 or minuto > 59:
            return valor, (
                "A IA retornou um horário inválido; "
                "confira o campo no documento."
            )
        return f"{hora:02d}:{minuto:02d}", None

    quantidade = CAMPOS_DIGITOS_EXATOS.get(campo)
    if quantidade is not None:
        digitos = _somente_digitos(valor)
        if digitos is None or len(digitos) != quantidade:
            return valor, (
                f"O campo deve possuir exatamente {quantidade} dígitos; "
                "confira a leitura da IA no documento."
            )
        return digitos, None

    if campo in CAMPOS_NUMERICOS_VARIAVEIS:
        digitos = _somente_digitos(valor)
        if digitos is None or not digitos:
            return valor, (
                "O campo deveria conter somente números; "
                "confira a leitura da IA no documento."
            )
        if campo in {"idade", "idadeMae"} and int(digitos) > 130:
            return digitos, (
                "A idade está fora do intervalo esperado; "
                "confira a leitura da IA no documento."
            )
        return digitos, None

    return valor, None


def _avaliar_declaracao(
    declaracao: DeclaracaoMultimodal,
    avisos_iniciais: dict[str, str] | None = None,
) -> tuple[DeclaracaoMultimodal, dict[str, str]]:
    dados = declaracao.model_dump(by_alias=True)
    avisos: dict[str, str] = dict(avisos_iniciais or {})

    for identificador, campos in dados["blocos"].items():
        for campo, valor in campos.items():
            normalizado, aviso = _validar_campo(campo, valor)
            campos[campo] = normalizado
            if aviso:
                avisos[f"{identificador}.{campo}"] = aviso

    bloco_i = dados["blocos"]["I"]
    bloco_vi = dados["blocos"]["VI"]
    bloco_viii = dados["blocos"]["VIII"]
    data_obito = _data_validada(bloco_i.get("dataObito"))
    data_nascimento = _data_validada(bloco_i.get("dataNascimento"))
    data_atestado = _data_validada(bloco_vi.get("dataAtestado"))
    data_registro = _data_validada(bloco_viii.get("dataRegistroCartorio"))
    idade_texto = bloco_i.get("idade")
    if data_obito and data_nascimento:
        if data_nascimento > data_obito:
            mensagem = (
                "A data de nascimento ficou posterior à data do óbito; "
                "confira as duas datas no documento."
            )
            avisos["I.dataNascimento"] = mensagem
            avisos["I.dataObito"] = mensagem
        elif idade_texto and idade_texto.isdigit():
            idade_calculada = data_obito.year - data_nascimento.year - (
                (data_obito.month, data_obito.day)
                < (data_nascimento.month, data_nascimento.day)
            )
            if abs(idade_calculada - int(idade_texto)) > 1:
                mensagem = (
                    "A idade não corresponde às datas reconhecidas; "
                    "confira idade, nascimento e óbito no documento."
                )
                avisos["I.idade"] = mensagem
                avisos["I.dataNascimento"] = mensagem
                avisos["I.dataObito"] = mensagem

    if data_obito and data_atestado:
        diferenca_dias = abs((data_atestado - data_obito).days)
        if diferenca_dias > 1:
            mensagem = (
                "A data do atestado ficou distante da data do óbito; "
                "confira os dois campos no documento."
            )
            avisos["I.dataObito"] = mensagem
            avisos["VI.dataAtestado"] = mensagem

    if data_obito and data_registro and data_registro < data_obito:
        mensagem = (
            "A data do registro ficou anterior à data do óbito; "
            "confira os dois campos no documento."
        )
        avisos["I.dataObito"] = mensagem
        avisos["VIII.dataRegistroCartorio"] = mensagem

    return DeclaracaoMultimodal.model_validate(dados), avisos


def _data_validada(valor: str | None) -> datetime | None:
    if not valor:
        return None
    try:
        return datetime.strptime(valor, "%d/%m/%Y")
    except ValueError:
        return None


def _normalizar_valor(valor: str | None) -> str | None:
    if valor is None:
        return None
    texto = str(valor).strip()
    if not texto or texto.lower() in {"null", "none", "não preenchido"}:
        return None
    return texto


def _resultado_campo(
    valor: str | None,
    motivo_validacao: str | None = None,
    refinado: bool = False,
) -> dict:
    valor = _normalizar_valor(valor)
    preenchido = valor is not None
    return {
        "valor": None,
        "valorSugerido": valor,
        "campoVazio": not preenchido,
        "confianca": None,
        "revisaoNecessaria": preenchido,
        "motivoRevisao": (
            motivo_validacao
            or "Valor extraído por IA multimodal; confirme no documento."
            if preenchido else None
        ),
        "metodo": (
            "ia-multimodal-recorte-ampliado-com-revisao"
            if refinado
            else "ia-multimodal-validada-com-revisao"
        ),
    }


def construir_blocos_multimodais(
    declaracao: DeclaracaoMultimodal,
    avisos: dict[str, str] | None = None,
    refinados: set[str] | None = None,
) -> dict[str, dict]:
    avisos = avisos or {}
    refinados = refinados or set()
    dados = declaracao.blocos.model_dump(by_alias=True)
    return {
        identificador: {
            "identificador": identificador,
            "nome": NOMES_BLOCOS[identificador],
            "processado": True,
            "campos": {
                campo: _resultado_campo(
                    dados[identificador][campo],
                    avisos.get(f"{identificador}.{campo}"),
                    f"{identificador}.{campo}" in refinados,
                )
                for campo in CAMPOS_POR_BLOCO[identificador]
            },
        }
        for identificador in CAMPOS_POR_BLOCO
    }


def extrair_blocos_multimodais(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[dict[str, dict], dict, dict]:
    """Envia o documento ao provedor configurado e mantém o contrato atual."""
    resultado = extrair_com_provedor(
        conteudo=conteudo,
        tipo_arquivo=tipo_arquivo,
        prompt=PROMPT_EXTRACAO,
        modelo_resposta=DeclaracaoMultimodal,
    )
    declaracao = DeclaracaoMultimodal.model_validate(resultado.declaracao)
    refinados: set[str] = set()
    divergencias_refinamento: dict[str, dict[str, str]] = {}
    processamento_refinamento = None
    if _booleano_ambiente("EPINOTIFY_IA_REFINAR_NUMERICOS", True):
        try:
            painel, metadados_painel = _gerar_painel_refinamento(
                conteudo,
                tipo_arquivo,
            )
            resultado_refinamento = extrair_com_provedor(
                conteudo=painel,
                tipo_arquivo="image/jpeg",
                prompt=PROMPT_REFINAMENTO_NUMERICO,
                modelo_resposta=RefinamentoNumerico,
            )
            refinamento = RefinamentoNumerico.model_validate(
                resultado_refinamento.declaracao
            )
            declaracao, refinados, divergencias_refinamento = _mesclar_refinamento(
                declaracao,
                refinamento,
            )
            processamento_refinamento = {
                "executado": True,
                "provedor": resultado_refinamento.provedor,
                "modelo": resultado_refinamento.modelo,
                "idResposta": resultado_refinamento.id_resposta,
                "tokensEntrada": resultado_refinamento.tokens_entrada,
                "tokensSaida": resultado_refinamento.tokens_saida,
                "camposSubstituidos": sorted(refinados),
                "camposDivergentes": divergencias_refinamento,
                "metodoAlinhamento": metadados_painel.get(
                    "metodoAlinhamento"
                ),
            }
        except Exception as exception:
            # A leitura global permanece útil. Uma falha no refinamento não
            # deve derrubar toda a extração nem acionar o OCR local.
            processamento_refinamento = {
                "executado": False,
                "erro": str(exception),
            }
    avisos_divergencia = {
        campo: (
            "A leitura do documento inteiro divergiu do recorte ampliado "
            f"({valores['leituraGlobal']} × {valores['leituraRecorte']}); "
            "confira cuidadosamente todos os caracteres."
        )
        for campo, valores in divergencias_refinamento.items()
    }
    declaracao, avisos = _avaliar_declaracao(
        declaracao,
        avisos_divergencia,
    )

    metadados = {
        "metodoAlinhamento": "documento-completo-ia-multimodal",
        "perspectivaCorrigida": False,
        "pontuacaoQuadrilatero": None,
        "tipoFormulario": declaracao.tipoFormulario,
        "larguraOriginal": None,
        "alturaOriginal": None,
        "larguraCanonica": None,
        "alturaCanonica": None,
    }
    processamento = {
        "metodoExtracao": "ia-multimodal",
        "provedor": resultado.provedor,
        "modelo": resultado.modelo,
        "idResposta": resultado.id_resposta,
        "tokensEntrada": resultado.tokens_entrada,
        "tokensSaida": resultado.tokens_saida,
        "resolucaoMedia": (
            os.getenv("GEMINI_MEDIA_RESOLUTION", "high")
            if resultado.provedor == "gemini" else "original"
        ),
        "quantidadeAvisosValidacao": len(avisos),
        "refinamentoNumerico": processamento_refinamento,
    }
    return (
        construir_blocos_multimodais(
            declaracao,
            avisos,
            refinados,
        ),
        metadados,
        processamento,
    )
