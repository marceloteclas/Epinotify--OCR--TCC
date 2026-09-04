import unittest

from app.bloco_vii_pipeline_service import (
    _resolver_fonte_indeterminada,
)


def _resultado_marcado(valor: str) -> dict:
    return {
        "valor": valor,
        "valorSugerido": valor,
        "campoVazio": False,
        "revisaoNecessaria": False,
    }


def _resultado_vazio() -> dict:
    return {
        "valor": None,
        "valorSugerido": None,
        "campoVazio": True,
        "revisaoNecessaria": False,
    }


class BlocoViiMarcacoesTest(unittest.TestCase):
    def test_fonte_isolada_em_bloco_vazio_e_descartada(self):
        resultados = {
            "tipoMorteNaoNatural": _resultado_vazio(),
            "acidenteTrabalho": _resultado_vazio(),
            "fonteInformacao": _resultado_marcado("hospital"),
            "tipoLocalAcidenteViolencia": _resultado_vazio(),
        }

        _resolver_fonte_indeterminada(resultados)

        fonte = resultados["fonteInformacao"]
        self.assertTrue(fonte["campoVazio"])
        self.assertIsNone(fonte["valor"])
        self.assertIsNone(fonte["valorSugerido"])

    def test_fonte_confirmada_e_preservada_quando_bloco_tem_marcacao(self):
        resultados = {
            "tipoMorteNaoNatural": _resultado_marcado("acidente"),
            "acidenteTrabalho": _resultado_vazio(),
            "fonteInformacao": _resultado_marcado("hospital"),
            "tipoLocalAcidenteViolencia": _resultado_vazio(),
        }

        _resolver_fonte_indeterminada(resultados)

        self.assertEqual(
            resultados["fonteInformacao"]["valor"],
            "hospital",
        )
        self.assertFalse(
            resultados["fonteInformacao"]["campoVazio"]
        )


if __name__ == "__main__":
    unittest.main()
