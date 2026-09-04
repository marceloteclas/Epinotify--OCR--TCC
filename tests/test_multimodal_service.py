import unittest

from app.multimodal_service import (
    CAMPOS_POR_BLOCO,
    DeclaracaoMultimodal,
    RefinamentoNumerico,
    _avaliar_declaracao,
    _mesclar_refinamento,
    construir_blocos_multimodais,
)


def _declaracao_vazia():
    return {
        "tipoFormulario": "do-epidemiologica-a4",
        "blocos": {
            bloco: {campo: None for campo in campos}
            for bloco, campos in CAMPOS_POR_BLOCO.items()
        },
    }


class MultimodalServiceTest(unittest.TestCase):
    def test_modelo_exige_todos_os_nove_blocos(self):
        declaracao = DeclaracaoMultimodal.model_validate(
            _declaracao_vazia()
        )
        self.assertEqual(len(declaracao.blocos.__class__.model_fields), 9)

    def test_valor_da_ia_vira_sugestao_editavel(self):
        dados = _declaracao_vazia()
        dados["blocos"]["I"]["nomeFalecido"] = "Maria da Silva"
        declaracao = DeclaracaoMultimodal.model_validate(dados)

        blocos = construir_blocos_multimodais(declaracao)
        nome = blocos["I"]["campos"]["nomeFalecido"]
        pai = blocos["I"]["campos"]["nomePai"]

        self.assertIsNone(nome["valor"])
        self.assertEqual(nome["valorSugerido"], "Maria da Silva")
        self.assertTrue(nome["revisaoNecessaria"])
        self.assertFalse(nome["campoVazio"])
        self.assertIsNone(pai["valorSugerido"])
        self.assertTrue(pai["campoVazio"])

    def test_texto_null_nao_cria_falso_positivo(self):
        dados = _declaracao_vazia()
        dados["blocos"]["V"]["cidParteIa"] = "null"
        declaracao = DeclaracaoMultimodal.model_validate(dados)

        campo = construir_blocos_multimodais(declaracao)["V"]["campos"][
            "cidParteIa"
        ]
        self.assertTrue(campo["campoVazio"])
        self.assertIsNone(campo["valorSugerido"])

    def test_normaliza_data_hora_e_codigo_validos(self):
        dados = _declaracao_vazia()
        dados["blocos"]["I"]["dataObito"] = "15-08-2026"
        dados["blocos"]["I"]["horaObito"] = "14h35"
        dados["blocos"]["III"]["codigoCnes"] = "2.363.070"
        declaracao = DeclaracaoMultimodal.model_validate(dados)

        validada, avisos = _avaliar_declaracao(declaracao)
        campos_i = validada.blocos.model_dump(by_alias=True)["I"]
        campos_iii = validada.blocos.model_dump(by_alias=True)["III"]

        self.assertEqual(campos_i["dataObito"], "15/08/2026")
        self.assertEqual(campos_i["horaObito"], "14:35")
        self.assertEqual(campos_iii["codigoCnes"], "2363070")
        self.assertEqual(avisos, {})

    def test_codigo_com_quantidade_errada_recebe_aviso(self):
        dados = _declaracao_vazia()
        dados["blocos"]["I"]["cartaoSus"] = "1234"
        declaracao = DeclaracaoMultimodal.model_validate(dados)

        validada, avisos = _avaliar_declaracao(declaracao)
        blocos = construir_blocos_multimodais(validada, avisos)
        campo = blocos["I"]["campos"]["cartaoSus"]

        self.assertEqual(campo["valorSugerido"], "1234")
        self.assertIn("15 dígitos", campo["motivoRevisao"])

    def test_idade_incompativel_com_datas_recebe_aviso(self):
        dados = _declaracao_vazia()
        dados["blocos"]["I"]["dataNascimento"] = "10/03/1951"
        dados["blocos"]["I"]["dataObito"] = "15/08/2026"
        dados["blocos"]["I"]["idade"] = "45"
        declaracao = DeclaracaoMultimodal.model_validate(dados)

        _, avisos = _avaliar_declaracao(declaracao)

        self.assertIn("I.idade", avisos)
        self.assertIn("não corresponde", avisos["I.idade"])

    def test_recorte_numerico_substitui_leitura_global_invalida(self):
        dados = _declaracao_vazia()
        dados["blocos"]["I"]["dataObito"] = "15/08/16"
        declaracao = DeclaracaoMultimodal.model_validate(dados)
        refinamento = RefinamentoNumerico.model_validate({
            campo: (
                "15/08/2026" if campo == "dataObito" else None
            )
            for campo in RefinamentoNumerico.model_fields
        })

        mesclada, refinados, divergencias = _mesclar_refinamento(
            declaracao,
            refinamento,
        )
        campos = mesclada.blocos.model_dump(by_alias=True)["I"]

        self.assertEqual(campos["dataObito"], "15/08/2026")
        self.assertIn("I.dataObito", refinados)
        self.assertEqual(divergencias, {})

    def test_recorte_invalido_nao_substitui_leitura_global(self):
        dados = _declaracao_vazia()
        dados["blocos"]["III"]["codigoCnes"] = "2363070"
        declaracao = DeclaracaoMultimodal.model_validate(dados)
        refinamento = RefinamentoNumerico.model_validate({
            campo: ("123" if campo == "codigoCnes" else None)
            for campo in RefinamentoNumerico.model_fields
        })

        mesclada, refinados, divergencias = _mesclar_refinamento(
            declaracao,
            refinamento,
        )
        campos = mesclada.blocos.model_dump(by_alias=True)["III"]

        self.assertEqual(campos["codigoCnes"], "2363070")
        self.assertNotIn("III.codigoCnes", refinados)
        self.assertEqual(divergencias, {})

    def test_duas_datas_validas_divergentes_exigem_revisao(self):
        dados = _declaracao_vazia()
        dados["blocos"]["I"]["dataObito"] = "26/08/2026"
        declaracao = DeclaracaoMultimodal.model_validate(dados)
        refinamento = RefinamentoNumerico.model_validate({
            campo: (
                "25/08/2025" if campo == "dataObito" else None
            )
            for campo in RefinamentoNumerico.model_fields
        })

        mesclada, refinados, divergencias = _mesclar_refinamento(
            declaracao,
            refinamento,
        )
        campos = mesclada.blocos.model_dump(by_alias=True)["I"]

        self.assertEqual(campos["dataObito"], "26/08/2026")
        self.assertNotIn("I.dataObito", refinados)
        self.assertEqual(
            divergencias["I.dataObito"]["leituraRecorte"],
            "25/08/2025",
        )

    def test_recorte_vazio_remove_falso_positivo_de_marcacao(self):
        dados = _declaracao_vazia()
        dados["blocos"]["V"]["necropsia"] = "não"
        declaracao = DeclaracaoMultimodal.model_validate(dados)
        refinamento = RefinamentoNumerico.model_validate({
            campo: None for campo in RefinamentoNumerico.model_fields
        })

        mesclada, refinados, _ = _mesclar_refinamento(
            declaracao,
            refinamento,
        )
        campos = mesclada.blocos.model_dump(by_alias=True)["V"]

        self.assertIsNone(campos["necropsia"])
        self.assertIn("V.necropsia", refinados)

    def test_recortes_preservam_posicao_entre_linha_d_e_parte_ii(self):
        dados = _declaracao_vazia()
        dados["blocos"]["V"]["outrasCondicoesParteII"] = "Câncer de mama"
        dados["blocos"]["V"]["cidParteII"] = "C50"
        declaracao = DeclaracaoMultimodal.model_validate(dados)
        refinamento = RefinamentoNumerico.model_validate({
            campo: (
                "Câncer de mama" if campo == "causaParteId"
                else "C50" if campo == "cidParteId"
                else None
            )
            for campo in RefinamentoNumerico.model_fields
        })

        mesclada, _, _ = _mesclar_refinamento(declaracao, refinamento)
        campos = mesclada.blocos.model_dump(by_alias=True)["V"]

        self.assertEqual(campos["causaParteId"], "Câncer de mama")
        self.assertEqual(campos["cidParteId"], "C50")
        self.assertIsNone(campos["outrasCondicoesParteII"])
        self.assertIsNone(campos["cidParteII"])


if __name__ == "__main__":
    unittest.main()
