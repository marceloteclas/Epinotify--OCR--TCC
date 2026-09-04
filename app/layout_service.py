import cv2
import numpy as np

from app.alinhamento_service import alinhar_documento


PERFIL_BLOCO_I_DO = {
    "blocoI": (0.075, 0.055, 0.970, 0.242),
    "campos": {
        "tipoObito": (0.095, 0.073, 0.192, 0.113),
        "dataObito": (0.192, 0.073, 0.413, 0.113),
        # Pequena sobreposição à esquerda preserva dígitos
        # escritos sobre a divisória entre Data e Hora.
        "horaObito": (0.405, 0.073, 0.457, 0.113),
        "cartaoSus": (0.457, 0.073, 0.713, 0.113),
        "naturalidade": (0.713, 0.073, 0.956, 0.113),
        "nomeFalecido": (0.095, 0.113, 0.956, 0.145),
        "nomePai": (0.095, 0.145, 0.550, 0.180),
        "nomeMae": (0.550, 0.145, 0.956, 0.180),
        "dataNascimento": (0.095, 0.180, 0.315, 0.216),
        "idade": (0.315, 0.180, 0.550, 0.216),
        # Estes três campos começam acima da faixa usada por
        # dataNascimento/idade. As coordenadas anteriores iniciavam em
        # 0.180 e, por isso, cortavam a primeira opção de cada grupo.
        "sexo": (0.580, 0.154, 0.662, 0.197),
        "racaCor": (0.662, 0.154, 0.780, 0.197),
        "situacaoConjugal": (0.780, 0.154, 0.956, 0.197),
        "escolaridade": (0.095, 0.202, 0.505, 0.243),
        "ocupacaoHabitual": (0.505, 0.216, 0.956, 0.242),
    },
    "blocoII": (0.075, 0.242, 0.970, 0.303),
    "camposBlocoII": {
        "logradouroResidencia": {
            "coordenadas": (0.095, 0.242, 0.583, 0.273),
            "rotuloMapa": "logradouro",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "numeroResidencia": {
            "coordenadas": (0.583, 0.242, 0.669, 0.273),
            "margemSuperiorExtracao": 0.004,
            "rotuloMapa": "numero",
            "tipoConteudo": "alfanumerico",
            "metodoPlanejado": "htr-com-revisao",
        },
        "complementoResidencia": {
            "coordenadas": (0.669, 0.242, 0.772, 0.273),
            "rotuloMapa": "complemento",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cepResidencia": {
            "coordenadas": (0.772, 0.242, 0.959, 0.273),
            "margemSuperiorExtracao": 0.015,
            "rotuloMapa": "cep",
            "tipoConteudo": "numerico-8",
            "metodoPlanejado": "cnn-com-validacao-cep",
        },
        "bairroDistritoResidencia": {
            "coordenadas": (0.095, 0.273, 0.360, 0.302),
            "rotuloMapa": "bairro",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "codigoBairroDistritoResidencia": {
            "coordenadas": (0.360, 0.273, 0.433, 0.302),
            "rotuloMapa": "codBairro",
            "tipoConteudo": "codigo-numerico",
            "metodoPlanejado": "cnn-com-revisao",
        },
        "municipioResidencia": {
            "coordenadas": (0.433, 0.273, 0.741, 0.302),
            "rotuloMapa": "municipio",
            "tipoConteudo": "municipio",
            "metodoPlanejado": "htr-com-lista-ibge",
        },
        "codigoMunicipioResidencia": {
            "coordenadas": (0.741, 0.273, 0.915, 0.302),
            "rotuloMapa": "codMunicipio",
            "tipoConteudo": "codigo-ibge-7",
            "metodoPlanejado": "cnn-com-validacao-ibge",
        },
        "ufResidencia": {
            "coordenadas": (0.915, 0.273, 0.959, 0.302),
            "rotuloMapa": "uf",
            "tipoConteudo": "uf",
            "metodoPlanejado": "htr-com-lista-uf",
        },
    },
    "blocoIII": (0.075, 0.303, 0.970, 0.394),
    "camposBlocoIII": {
        "localOcorrenciaObito": {
            "coordenadas": (0.095, 0.303, 0.397, 0.340),
            "rotuloMapa": "localOcorrencia",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "estabelecimentoOcorrencia": {
            "coordenadas": (0.397, 0.303, 0.797, 0.340),
            "rotuloMapa": "estabelecimento",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "codigoCnes": {
            "coordenadas": (0.797, 0.303, 0.959, 0.340),
            "margemSuperiorExtracao": 0.008,
            "rotuloMapa": "codigoCnes",
            "tipoConteudo": "codigo-numerico-7",
            "metodoPlanejado": "cnn-com-validacao-cnes",
        },
        "enderecoOcorrencia": {
            "coordenadas": (0.095, 0.340, 0.580, 0.369),
            "rotuloMapa": "endereco",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "numeroOcorrencia": {
            "coordenadas": (0.580, 0.340, 0.671, 0.369),
            "margemSuperiorExtracao": 0.012,
            "rotuloMapa": "numero",
            "tipoConteudo": "alfanumerico",
            "metodoPlanejado": "htr-com-revisao",
        },
        "complementoOcorrencia": {
            "coordenadas": (0.671, 0.340, 0.771, 0.369),
            "rotuloMapa": "complemento",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cepOcorrencia": {
            "coordenadas": (0.771, 0.340, 0.959, 0.369),
            "margemSuperiorExtracao": 0.012,
            "rotuloMapa": "cep",
            "tipoConteudo": "numerico-8",
            "metodoPlanejado": "cnn-com-validacao-cep",
        },
        "bairroDistritoOcorrencia": {
            "coordenadas": (0.095, 0.369, 0.360, 0.394),
            "rotuloMapa": "bairro",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "codigoBairroDistritoOcorrencia": {
            "coordenadas": (0.360, 0.369, 0.434, 0.394),
            "rotuloMapa": "codBairro",
            "tipoConteudo": "codigo-numerico",
            "metodoPlanejado": "cnn-com-revisao",
        },
        "municipioOcorrencia": {
            "coordenadas": (0.434, 0.369, 0.736, 0.394),
            "rotuloMapa": "municipio",
            "tipoConteudo": "municipio",
            "metodoPlanejado": "htr-com-lista-ibge",
        },
        "codigoMunicipioOcorrencia": {
            "coordenadas": (0.736, 0.369, 0.906, 0.394),
            "rotuloMapa": "codMunicipio",
            "tipoConteudo": "codigo-ibge-7",
            "metodoPlanejado": "cnn-com-validacao-ibge",
        },
        "ufOcorrencia": {
            "coordenadas": (0.906, 0.369, 0.959, 0.394),
            "rotuloMapa": "uf",
            "tipoConteudo": "uf",
            "metodoPlanejado": "htr-com-lista-uf",
        },
    },
    "blocoIV": (0.075, 0.392, 0.970, 0.515),
    "camposBlocoIV": {
        "idadeMae": {
            "coordenadas": (0.095, 0.400, 0.160, 0.464),
            "rotuloMapa": "idadeMae",
            "tipoConteudo": "numerico",
            "metodoPlanejado": "numerico-com-revisao",
        },
        "escolaridadeMae": {
            "coordenadas": (0.160, 0.400, 0.580, 0.464),
            "rotuloMapa": "escolaridadeMae",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "ocupacaoHabitualMae": {
            "coordenadas": (0.580, 0.400, 0.840, 0.464),
            "rotuloMapa": "ocupacaoMae",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "codigoCboMae": {
            "coordenadas": (0.840, 0.400, 0.959, 0.464),
            "rotuloMapa": "codigoCboMae",
            "tipoConteudo": "codigo-cbo-6",
            "metodoPlanejado": "cnn-com-validacao-cbo",
        },
        "numeroFilhosNascidosVivos": {
            "coordenadas": (0.095, 0.464, 0.175, 0.514),
            "rotuloMapa": "filhosVivos",
            "tipoConteudo": "numerico",
            "metodoPlanejado": "numerico-com-revisao",
        },
        "numeroPerdasFetaisAbortos": {
            "coordenadas": (0.175, 0.464, 0.255, 0.514),
            "rotuloMapa": "perdasFetais",
            "tipoConteudo": "numerico",
            "metodoPlanejado": "numerico-com-revisao",
        },
        "semanasGestacao": {
            "coordenadas": (0.255, 0.464, 0.354, 0.514),
            "rotuloMapa": "semanasGestacao",
            "tipoConteudo": "numerico",
            "metodoPlanejado": "numerico-com-revisao",
        },
        "tipoGravidez": {
            "coordenadas": (0.354, 0.464, 0.453, 0.514),
            "rotuloMapa": "tipoGravidez",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "tipoParto": {
            "coordenadas": (0.453, 0.464, 0.555, 0.514),
            "rotuloMapa": "tipoParto",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "morteRelacaoParto": {
            "coordenadas": (0.555, 0.464, 0.959, 0.486),
            "rotuloMapa": "morteRelacaoParto",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "pesoNascer": {
            "coordenadas": (0.555, 0.486, 0.695, 0.514),
            "rotuloMapa": "pesoNascer",
            "tipoConteudo": "numerico-4",
            "metodoPlanejado": "cnn-com-revisao",
        },
        "numeroDeclaracaoNascidoVivo": {
            "coordenadas": (0.695, 0.486, 0.959, 0.514),
            "rotuloMapa": "numeroDNV",
            "tipoConteudo": "numerico-11",
            "metodoPlanejado": "cnn-com-revisao",
        },
    },
    "blocoV": (0.075, 0.515, 0.970, 0.728),
    "camposBlocoV": {
        "morteMulherIdadeFertil": {
            "coordenadas": (0.095, 0.515, 0.600, 0.578),
            "rotuloMapa": "morteMulherFertil",
            "tipoConteudo": "marcacao-opcao-condicional",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "assistenciaMedica": {
            "coordenadas": (0.600, 0.515, 0.800, 0.578),
            "rotuloMapa": "assistenciaMedica",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "necropsia": {
            "coordenadas": (0.800, 0.515, 0.959, 0.578),
            "rotuloMapa": "necropsia",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "causaParteIa": {
            "coordenadas": (0.337, 0.578, 0.803, 0.612),
            "rotuloMapa": "causaIa",
            "tipoConteudo": "diagnostico-manuscrito",
            "metodoPlanejado": "htr-com-revisao",
        },
        "tempoParteIa": {
            "coordenadas": (0.803, 0.578, 0.895, 0.612),
            "rotuloMapa": "tempoIa",
            "tipoConteudo": "tempo-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cidParteIa": {
            "coordenadas": (0.895, 0.578, 0.959, 0.612),
            "rotuloMapa": "cidIa",
            "tipoConteudo": "codigo-cid",
            "metodoPlanejado": "htr-com-revisao",
        },
        "causaParteIb": {
            "coordenadas": (0.337, 0.619, 0.803, 0.635),
            "rotuloMapa": "causaIb",
            "tipoConteudo": "diagnostico-manuscrito",
            "metodoPlanejado": "htr-com-revisao",
        },
        "tempoParteIb": {
            "coordenadas": (0.803, 0.612, 0.895, 0.642),
            "rotuloMapa": "tempoIb",
            "tipoConteudo": "tempo-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cidParteIb": {
            "coordenadas": (0.895, 0.612, 0.959, 0.642),
            "rotuloMapa": "cidIb",
            "tipoConteudo": "codigo-cid",
            "metodoPlanejado": "htr-com-revisao",
        },
        "causaParteIc": {
            "coordenadas": (0.337, 0.649, 0.803, 0.665),
            "rotuloMapa": "causaIc",
            "tipoConteudo": "diagnostico-manuscrito",
            "metodoPlanejado": "htr-com-revisao",
        },
        "tempoParteIc": {
            "coordenadas": (0.803, 0.642, 0.895, 0.672),
            "rotuloMapa": "tempoIc",
            "tipoConteudo": "tempo-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cidParteIc": {
            "coordenadas": (0.895, 0.642, 0.959, 0.672),
            "rotuloMapa": "cidIc",
            "tipoConteudo": "codigo-cid",
            "metodoPlanejado": "htr-com-revisao",
        },
        "causaParteId": {
            "coordenadas": (0.337, 0.679, 0.803, 0.695),
            "rotuloMapa": "causaId",
            "tipoConteudo": "diagnostico-manuscrito",
            "metodoPlanejado": "htr-com-revisao",
        },
        "tempoParteId": {
            "coordenadas": (0.803, 0.672, 0.895, 0.702),
            "rotuloMapa": "tempoId",
            "tipoConteudo": "tempo-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cidParteId": {
            "coordenadas": (0.895, 0.672, 0.959, 0.702),
            "rotuloMapa": "cidId",
            "tipoConteudo": "codigo-cid",
            "metodoPlanejado": "htr-com-revisao",
        },
        "outrasCondicoesParteII": {
            "coordenadas": (0.337, 0.702, 0.803, 0.721),
            "rotuloMapa": "outrasCondicoesII",
            "tipoConteudo": "diagnostico-manuscrito",
            "metodoPlanejado": "htr-com-revisao",
        },
        "tempoParteII": {
            "coordenadas": (0.803, 0.702, 0.895, 0.721),
            "rotuloMapa": "tempoII",
            "tipoConteudo": "tempo-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "cidParteII": {
            "coordenadas": (0.895, 0.702, 0.959, 0.721),
            "rotuloMapa": "cidII",
            "tipoConteudo": "codigo-cid",
            "metodoPlanejado": "htr-com-revisao",
        },
    },
    "blocoVI": (0.075, 0.728, 0.970, 0.788),
    "camposBlocoVI": {
        "nomeMedico": {
            "coordenadas": (0.075, 0.728, 0.470, 0.768),
            "rotuloMapa": "nomeMedico",
            "tipoConteudo": "nome-manuscrito",
            "metodoPlanejado": "htr-com-revisao",
        },
        "crm": {
            "coordenadas": (0.470, 0.728, 0.575, 0.768),
            "rotuloMapa": "crm",
            "tipoConteudo": "codigo-numerico",
            "metodoPlanejado": "ocr-numerico-com-revisao",
        },
        "obitoAtestadoPorMedico": {
            "coordenadas": (0.575, 0.728, 0.725, 0.768),
            "rotuloMapa": "tipoMedico",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "municipioUfSvoIml": {
            "coordenadas": (0.725, 0.728, 0.959, 0.768),
            "rotuloMapa": "municipioUfSvoIml",
            "tipoConteudo": "texto-condicional",
            "metodoPlanejado": "htr-com-revisao",
        },
        "meioContatoMedico": {
            "coordenadas": (0.075, 0.768, 0.345, 0.788),
            "rotuloMapa": "meioContato",
            "tipoConteudo": "texto-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "dataAtestado": {
            "coordenadas": (0.345, 0.768, 0.540, 0.788),
            "rotuloMapa": "dataAtestado",
            "tipoConteudo": "data-8-digitos",
            "metodoPlanejado": "cnn-com-validacao-data",
        },
        "assinaturaMedico": {
            "coordenadas": (0.540, 0.768, 0.959, 0.788),
            "rotuloMapa": "assinatura",
            "tipoConteudo": "presenca-assinatura",
            "metodoPlanejado": "deteccao-presenca-tinta",
        },
    },
    "blocoVII": (0.075, 0.788, 0.970, 0.884),
    "camposBlocoVII": {
        "tipoMorteNaoNatural": {
            "coordenadas": (0.095, 0.799, 0.495, 0.836),
            "rotuloMapa": "tipoMorteNaoNatural",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "acidenteTrabalho": {
            "coordenadas": (0.495, 0.799, 0.665, 0.836),
            "rotuloMapa": "acidenteTrabalho",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "fonteInformacao": {
            "coordenadas": (0.665, 0.799, 0.959, 0.836),
            "rotuloMapa": "fonteInformacao",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "descricaoSumariaEvento": {
            "coordenadas": (0.095, 0.836, 0.690, 0.869),
            "rotuloMapa": "descricaoEvento",
            "tipoConteudo": "texto-livre",
            "metodoPlanejado": "htr-com-revisao",
        },
        "tipoLocalAcidenteViolencia": {
            "coordenadas": (0.690, 0.831, 0.959, 0.869),
            "rotuloMapa": "tipoLocal",
            "tipoConteudo": "marcacao-opcao",
            "metodoPlanejado": "deteccao-marcacao-caixa",
        },
        "logradouroAcidenteViolencia": {
            "coordenadas": (0.095, 0.869, 0.522, 0.884),
            "rotuloMapa": "logradouro",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "numeroAcidenteViolencia": {
            "coordenadas": (0.522, 0.869, 0.607, 0.884),
            "rotuloMapa": "numero",
            "tipoConteudo": "alfanumerico",
            "metodoPlanejado": "htr-com-revisao",
        },
        "bairroAcidenteViolencia": {
            "coordenadas": (0.607, 0.869, 0.744, 0.884),
            "rotuloMapa": "bairro",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "municipioAcidenteViolencia": {
            "coordenadas": (0.744, 0.869, 0.920, 0.884),
            "rotuloMapa": "municipio",
            "tipoConteudo": "municipio",
            "metodoPlanejado": "htr-com-lista-ibge",
        },
        "ufAcidenteViolencia": {
            "coordenadas": (0.920, 0.869, 0.959, 0.884),
            "rotuloMapa": "uf",
            "tipoConteudo": "uf",
            "metodoPlanejado": "htr-com-lista-uf",
        },
    },
    "blocoVIII": (0.075, 0.895, 0.959, 0.944),
    "camposBlocoVIII": {
        "cartorioRegistroCivil": {
            "coordenadas": (0.095, 0.895, 0.510, 0.913),
            "rotuloMapa": "cartorio",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "codigoCartorio": {
            "coordenadas": (0.510, 0.895, 0.612, 0.913),
            "rotuloMapa": "codigoCartorio",
            "tipoConteudo": "codigo-numerico",
            "metodoPlanejado": "tesseract-com-revisao",
        },
        "registroCartorio": {
            "coordenadas": (0.612, 0.895, 0.759, 0.913),
            "rotuloMapa": "registro",
            "tipoConteudo": "alfanumerico",
            "metodoPlanejado": "htr-com-revisao",
        },
        "dataRegistroCartorio": {
            "coordenadas": (0.759, 0.895, 0.959, 0.913),
            "rotuloMapa": "dataRegistro",
            "tipoConteudo": "data-8-digitos",
            "metodoPlanejado": "cnn-com-validacao-data",
        },
        "ufCartorio": {
            "coordenadas": (0.908, 0.913, 0.959, 0.944),
            "rotuloMapa": "ufCartorio",
            "tipoConteudo": "uf",
            "metodoPlanejado": "htr-com-lista-uf-e-revisao",
        },
    },
    "blocoIX": (0.075, 0.913, 0.959, 0.977),
    "camposBlocoIX": {
        "declaranteLocalidadeSemMedico": {
            "coordenadas": (0.095, 0.913, 0.503, 0.977),
            "rotuloMapa": "declarante",
            "tipoConteudo": "presenca-identificacao-ou-assinatura",
            "metodoPlanejado": "deteccao-presenca-com-revisao",
        },
        "testemunhaA": {
            "coordenadas": (0.503, 0.913, 0.908, 0.944),
            "rotuloMapa": "testemunhaA",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
        "testemunhaB": {
            "coordenadas": (0.503, 0.944, 0.959, 0.977),
            "rotuloMapa": "testemunhaB",
            "tipoConteudo": "texto-curto",
            "metodoPlanejado": "htr-com-revisao",
        },
    },
}


CONFIGURACAO_BLOCOS = {
    "I": {
        "chaveArea": "blocoI",
        "chaveCampos": "campos",
    },
    "II": {
        "chaveArea": "blocoII",
        "chaveCampos": "camposBlocoII",
    },
    "III": {
        "chaveArea": "blocoIII",
        "chaveCampos": "camposBlocoIII",
    },
    "IV": {
        "chaveArea": "blocoIV",
        "chaveCampos": "camposBlocoIV",
    },
    "V": {
        "chaveArea": "blocoV",
        "chaveCampos": "camposBlocoV",
    },
    "VI": {
        "chaveArea": "blocoVI",
        "chaveCampos": "camposBlocoVI",
    },
    "VII": {
        "chaveArea": "blocoVII",
        "chaveCampos": "camposBlocoVII",
    },
    "VIII": {
        "chaveArea": "blocoVIII",
        "chaveCampos": "camposBlocoVIII",
    },
    "IX": {
        "chaveArea": "blocoIX",
        "chaveCampos": "camposBlocoIX",
    },
}


# As variações oficial e verde possuem a mesma grade interna.
# Somente a identificação visual e o código do cabeçalho mudam.
PERFIS_FORMULARIO = {
    "do-oficial-01-14": PERFIL_BLOCO_I_DO,
    "do-epidemiologica-a4": PERFIL_BLOCO_I_DO,
}


def _coordenadas_absolutas(
    imagem: np.ndarray,
    coordenadas: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    altura, largura = imagem.shape[:2]
    x1, y1, x2, y2 = coordenadas

    return (
        max(0, int(round(x1 * largura))),
        max(0, int(round(y1 * altura))),
        min(largura, int(round(x2 * largura))),
        min(altura, int(round(y2 * altura))),
    )


def obter_perfil_formulario(
    tipo_formulario: str,
) -> dict:
    perfil = PERFIS_FORMULARIO.get(tipo_formulario)

    if perfil is None:
        raise ValueError(
            "Ainda não existe um mapa de campos "
            "para o formulário identificado como "
            f"'{tipo_formulario}'."
        )

    return perfil


def obter_configuracao_bloco(
    tipo_formulario: str,
    bloco: str,
) -> tuple[dict, dict]:
    perfil = obter_perfil_formulario(tipo_formulario)
    configuracao = CONFIGURACAO_BLOCOS.get(
        bloco.upper()
    )

    if configuracao is None:
        disponiveis = ", ".join(CONFIGURACAO_BLOCOS)
        raise ValueError(
            f"Bloco '{bloco}' não configurado. "
            f"Blocos disponíveis: {disponiveis}."
        )

    return perfil, configuracao


def _coordenadas_configuracao_campo(
    configuracao_campo,
) -> tuple[float, float, float, float]:
    if isinstance(configuracao_campo, dict):
        return configuracao_campo["coordenadas"]

    return configuracao_campo


def recortar_campo_imagem_alinhada(
    imagem: np.ndarray,
    tipo_formulario: str,
    campo: str,
) -> tuple[np.ndarray, dict]:
    perfil = obter_perfil_formulario(
        tipo_formulario
    )
    configuracao_campo = None
    bloco_campo = None

    for bloco, configuracao_bloco in CONFIGURACAO_BLOCOS.items():
        campos_bloco = perfil.get(
            configuracao_bloco["chaveCampos"],
            {},
        )

        if campo in campos_bloco:
            configuracao_campo = campos_bloco[campo]
            bloco_campo = bloco
            break

    if configuracao_campo is None:
        campos = ", ".join(
            sorted(
                campo_disponivel
                for configuracao_bloco
                in CONFIGURACAO_BLOCOS.values()
                for campo_disponivel in perfil.get(
                    configuracao_bloco["chaveCampos"],
                    {},
                )
            )
        )
        raise ValueError(
            f"Campo '{campo}' não configurado. "
            f"Campos disponíveis: {campos}."
        )

    coordenadas = _coordenadas_configuracao_campo(
        configuracao_campo
    )
    x1, y1, x2, y2 = _coordenadas_absolutas(
        imagem,
        coordenadas,
    )
    if isinstance(configuracao_campo, dict):
        margem_superior = float(
            configuracao_campo.get(
                "margemSuperiorExtracao",
                0.0,
            )
        )
        y1 = max(
            0,
            y1 - int(round(imagem.shape[0] * margem_superior)),
        )
    recorte = imagem[y1:y2, x1:x2]

    if recorte.size == 0:
        raise ValueError(
            f"O recorte do campo '{campo}' ficou vazio."
        )

    return (
        recorte,
        {
            "campo": campo,
            "bloco": bloco_campo,
            "coordenadas": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            },
            **(
                {
                    chave: valor
                    for chave, valor in configuracao_campo.items()
                    if chave != "coordenadas"
                }
                if isinstance(configuracao_campo, dict)
                else {}
            ),
        },
    )


def recortar_campo_bloco_i(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[np.ndarray, dict]:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    recorte, dados_recorte = (
        recortar_campo_imagem_alinhada(
            imagem,
            metadados["tipoFormulario"],
            campo,
        )
    )

    return (
        recorte,
        {
            **metadados,
            **dados_recorte,
        },
    )


def listar_campos_bloco_i(
    tipo_formulario: str,
) -> list[str]:
    return listar_campos_bloco(
        tipo_formulario,
        "I",
    )


def listar_campos_bloco(
    tipo_formulario: str,
    bloco: str,
) -> list[str]:
    perfil, configuracao = obter_configuracao_bloco(
        tipo_formulario,
        bloco,
    )

    return list(
        perfil[configuracao["chaveCampos"]]
    )


def listar_campos_bloco_ii(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "II",
    )


def listar_catalogo_campos_bloco(
    tipo_formulario: str,
    bloco: str,
) -> list[dict]:
    perfil, configuracao = obter_configuracao_bloco(
        tipo_formulario,
        bloco,
    )
    campos = perfil[configuracao["chaveCampos"]]

    return [
        {
            "campo": campo,
            **{
                chave: valor
                for chave, valor in dados.items()
                if chave not in {
                    "coordenadas",
                    "rotuloMapa",
                }
            },
        }
        for campo, dados in campos.items()
    ]


def listar_campos_bloco_iii(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "III",
    )


def listar_campos_bloco_iv(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "IV",
    )


def listar_campos_bloco_v(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "V",
    )


def listar_campos_bloco_vi(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "VI",
    )


def listar_campos_bloco_vii(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "VII",
    )


def listar_campos_bloco_viii(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "VIII",
    )


def listar_campos_bloco_ix(
    tipo_formulario: str,
) -> list[dict]:
    return listar_catalogo_campos_bloco(
        tipo_formulario,
        "IX",
    )


def gerar_previsualizacao_campo(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    recorte, metadados = recortar_campo_bloco_i(
        conteudo,
        tipo_arquivo,
        campo,
    )
    sucesso, codificada = cv2.imencode(
        ".jpg",
        recorte,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            f"Não foi possível gerar a imagem do campo '{campo}'."
        )

    return (
        codificada.tobytes(),
        metadados,
    )


def gerar_previsualizacao_campo_bloco_i(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_ii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "II",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco II. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_iii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "III",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco III. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_iv(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "IV",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco IV. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_v(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "V",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco V. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_vi(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "VI",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco VI. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_vii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "VII",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco VII. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_viii(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "VIII",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco VIII. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_campo_bloco_ix(
    conteudo: bytes,
    tipo_arquivo: str,
    campo: str,
) -> tuple[bytes, dict]:
    campos = listar_campos_bloco(
        "do-oficial-01-14",
        "IX",
    )

    if campo not in campos:
        raise ValueError(
            f"Campo '{campo}' não pertence ao Bloco IX. "
            f"Campos disponíveis: {', '.join(campos)}."
        )

    return gerar_previsualizacao_campo(
        conteudo,
        tipo_arquivo,
        campo,
    )


def gerar_previsualizacao_mapa_bloco(
    conteudo: bytes,
    tipo_arquivo: str,
    bloco: str,
) -> tuple[bytes, dict]:
    imagem, metadados = alinhar_documento(
        conteudo,
        tipo_arquivo,
    )
    perfil, configuracao = obter_configuracao_bloco(
        metadados["tipoFormulario"],
        bloco,
    )
    campos = perfil[configuracao["chaveCampos"]]
    visualizacao = imagem.copy()

    for indice, (campo, configuracao_campo) in enumerate(
        campos.items(),
        start=1,
    ):
        coordenadas = _coordenadas_configuracao_campo(
            configuracao_campo
        )
        x1, y1, x2, y2 = _coordenadas_absolutas(
            visualizacao,
            coordenadas,
        )
        cor = (255, 0, 180)
        cv2.rectangle(
            visualizacao,
            (x1, y1),
            (x2, y2),
            cor,
            3,
        )
        nome_mapa = (
            configuracao_campo.get(
                "rotuloMapa",
                campo,
            )
            if isinstance(configuracao_campo, dict)
            else campo
        )
        rotulo = f"{indice} {nome_mapa}"
        tamanho, _ = cv2.getTextSize(
            rotulo,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            1,
        )
        topo = max(0, y1 - tamanho[1] - 8)
        cv2.rectangle(
            visualizacao,
            (x1, topo),
            (
                min(
                    visualizacao.shape[1] - 1,
                    x1 + tamanho[0] + 8,
                ),
                y1,
            ),
            cor,
            -1,
        )
        cv2.putText(
            visualizacao,
            rotulo,
            (x1 + 4, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    bx1, by1, bx2, by2 = _coordenadas_absolutas(
        visualizacao,
        perfil[configuracao["chaveArea"]],
    )
    margem = 12
    imagem_bloco = visualizacao[
        max(0, by1 - margem):min(
            visualizacao.shape[0],
            by2 + margem,
        ),
        max(0, bx1 - margem):min(
            visualizacao.shape[1],
            bx2 + margem,
        ),
    ]

    sucesso, codificada = cv2.imencode(
        ".jpg",
        imagem_bloco,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not sucesso:
        raise ValueError(
            "Não foi possível gerar a pré-visualização "
            f"do mapa do Bloco {bloco.upper()}."
        )

    return (
        codificada.tobytes(),
        {
            **metadados,
            "bloco": bloco.upper(),
            "quantidadeCampos": len(campos),
        },
    )


def gerar_previsualizacao_mapa_bloco_i(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "I",
    )


def gerar_previsualizacao_mapa_bloco_ii(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "II",
    )


def gerar_previsualizacao_mapa_bloco_iii(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "III",
    )


def gerar_previsualizacao_mapa_bloco_iv(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "IV",
    )


def gerar_previsualizacao_mapa_bloco_v(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "V",
    )


def gerar_previsualizacao_mapa_bloco_vi(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "VI",
    )


def gerar_previsualizacao_mapa_bloco_vii(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "VII",
    )


def gerar_previsualizacao_mapa_bloco_viii(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "VIII",
    )


def gerar_previsualizacao_mapa_bloco_ix(
    conteudo: bytes,
    tipo_arquivo: str,
) -> tuple[bytes, dict]:
    return gerar_previsualizacao_mapa_bloco(
        conteudo,
        tipo_arquivo,
        "IX",
    )
