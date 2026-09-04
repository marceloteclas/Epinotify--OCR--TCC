import unittest
from unittest.mock import patch

import numpy as np

from app import declaracao_obito_pipeline_service as service


def _resultado_bloco(valor=None, revisao=False):
    return {
        "tipoFormulario": "do-epidemiologica-a4",
        "alinhamento": {"duplicado": True},
        "campos": {
            "campoTeste": {
                "valor": valor,
                "valorSugerido": None,
                "campoVazio": valor is None,
                "revisaoNecessaria": revisao,
            }
        },
    }


class DeclaracaoObitoPipelineTest(unittest.TestCase):
    def test_alinha_uma_unica_vez_para_todos_os_blocos(self):
        imagem = np.zeros((20, 20, 3), dtype=np.uint8)
        metadados = {
            "tipoFormulario": "do-epidemiologica-a4",
            "metodoAlinhamento": "teste",
        }
        processadores = tuple(
            (
                str(indice),
                f"Bloco {indice}",
                lambda imagem, metadados: _resultado_bloco("ok"),
            )
            for indice in range(1, 10)
        )

        with (
            patch.object(
                service,
                "alinhar_documento",
                return_value=(imagem, metadados),
            ) as alinhar,
            patch.object(service, "PROCESSADORES_BLOCOS", processadores),
        ):
            resultado = service.extrair_declaracao_obito(
                b"documento",
                "application/pdf",
            )

        alinhar.assert_called_once()
        self.assertEqual(resultado["resumo"]["blocosProcessados"], 9)
        self.assertNotIn("alinhamento", resultado["blocos"]["1"])

    def test_erro_em_um_bloco_nao_interrompe_os_demais(self):
        imagem = np.zeros((20, 20, 3), dtype=np.uint8)
        metadados = {
            "tipoFormulario": "do-epidemiologica-a4",
            "metodoAlinhamento": "teste",
        }

        def falhar(imagem, metadados):
            raise RuntimeError("falha controlada")

        processadores = (
            ("I", "Primeiro", lambda imagem, metadados: _resultado_bloco()),
            ("II", "Segundo", falhar),
            ("III", "Terceiro", lambda imagem, metadados: _resultado_bloco()),
        )

        with (
            patch.object(
                service,
                "alinhar_documento",
                return_value=(imagem, metadados),
            ),
            patch.object(service, "PROCESSADORES_BLOCOS", processadores),
        ):
            resultado = service.extrair_declaracao_obito(
                b"documento",
                "application/pdf",
            )

        self.assertEqual(resultado["status"], "processado_com_erros")
        self.assertEqual(resultado["resumo"]["blocosProcessados"], 2)
        self.assertEqual(resultado["resumo"]["blocosComErro"], ["II"])
        self.assertTrue(resultado["blocos"]["III"]["processado"])


if __name__ == "__main__":
    unittest.main()
