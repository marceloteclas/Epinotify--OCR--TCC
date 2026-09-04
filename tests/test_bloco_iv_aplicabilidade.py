import unittest
from unittest.mock import patch

import numpy as np

from app import bloco_iv_pipeline_service as service
from app.bloco_i_pipeline_service import (
    _validar_tipo_obito_com_idade,
    reconhecer_tipo_obito,
)


class BlocoIvAplicabilidadeTest(unittest.TestCase):
    def setUp(self):
        self.imagem = np.zeros((20, 20, 3), dtype=np.uint8)
        self.recortes = {
            "tipoGravidez": self.imagem.copy(),
        }

    def _avaliar(self, tipo_obito, idade, tem_tinta=False):
        with (
            patch.object(
                service,
                "recortar_campo_imagem_alinhada",
                return_value=(self.imagem, {}),
            ),
            patch.object(
                service,
                "reconhecer_tipo_obito",
                return_value={
                    "valor": tipo_obito,
                    "confianca": 0.95,
                    "revisaoNecessaria": False,
                },
            ),
            patch.object(
                service,
                "reconhecer_idade",
                return_value={"valor": idade},
            ),
            patch.object(
                service,
                "reconhecer_data_obito",
                return_value={"valor": None},
            ),
            patch.object(
                service,
                "reconhecer_data_nascimento",
                return_value={"valor": None},
            ),
            patch.object(
                service,
                "tem_tinta_colorida",
                return_value=tem_tinta,
            ),
        ):
            return service._avaliar_aplicabilidade(
                self.imagem,
                "do-epidemiologica-a4",
                self.recortes,
            )

    def test_fetal_em_adulto_sem_bloco_preenchido_exige_revisao(self):
        resultado = self._avaliar("fetal", 75)

        self.assertIsNone(resultado["aplicavel"])
        self.assertTrue(resultado["conflitoTipoObitoIdade"])
        self.assertTrue(resultado["revisaoNecessaria"])
        self.assertEqual(
            resultado["camposComEvidenciaDePreenchimento"],
            [],
        )

    def test_fetal_sem_conflito_continua_aplicavel(self):
        resultado = self._avaliar("fetal", None)

        self.assertTrue(resultado["aplicavel"])
        self.assertFalse(resultado["conflitoTipoObitoIdade"])

    def test_bloco_preenchido_e_processado_mesmo_com_conflito(self):
        resultado = self._avaliar("fetal", 75, tem_tinta=True)

        self.assertTrue(resultado["aplicavel"])
        self.assertTrue(resultado["conflitoTipoObitoIdade"])
        self.assertTrue(resultado["revisaoNecessaria"])


class TipoObitoTest(unittest.TestCase):
    def _campo(self, opcao):
        campo = np.full((104, 175, 3), 255, dtype=np.uint8)

        if opcao == "fetal":
            campo[56:67, 53:69] = 0
        elif opcao == "não fetal":
            campo[83:96, 54:69] = 0

        return campo

    def test_le_caixa_fetal(self):
        resultado = reconhecer_tipo_obito(
            self._campo("fetal")
        )

        self.assertEqual(resultado["valor"], "fetal")

    def test_le_caixa_nao_fetal(self):
        resultado = reconhecer_tipo_obito(
            self._campo("não fetal")
        )

        self.assertEqual(resultado["valor"], "não fetal")

    def test_fetal_com_idade_adulta_nao_e_confirmado(self):
        campos = {
            "tipoObito": {
                "valor": "fetal",
                "revisaoNecessaria": False,
            },
            "idade": {
                "valor": None,
                "valorSugerido": 75,
            },
        }

        _validar_tipo_obito_com_idade(campos)

        self.assertIsNone(campos["tipoObito"]["valor"])
        self.assertEqual(
            campos["tipoObito"]["valorSugerido"],
            "fetal",
        )
        self.assertTrue(
            campos["tipoObito"]["conflitoComIdade"]
        )
        self.assertTrue(
            campos["tipoObito"]["revisaoNecessaria"]
        )


if __name__ == "__main__":
    unittest.main()
