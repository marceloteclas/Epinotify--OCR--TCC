import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.bloco_i_pipeline_service import (
    _reconhecer_hora,
    _validar_idade_com_datas,
)
from app.bloco_identificacao_service import (
    reconhecer_data_obito_cnn,
    selecionar_hora_plausivel,
)
from app.bloco_ii_pipeline_service import (
    _quantidade_componentes_numericos,
    _reconhecer_grade_numerica,
)
from app.digit_service import (
    classificar_digitos_por_componentes,
)


def _predicoes(digitos: str, confianca: float) -> list[dict]:
    return [
        {
            "posicao": indice,
            "digito": digito,
            "confianca": confianca,
            "alternativas": [
                {
                    "digito": digito,
                    "confianca": confianca,
                }
            ],
        }
        for indice, digito in enumerate(digitos, start=1)
    ]


class CamposNumericosTest(unittest.TestCase):
    def test_data_escolhe_segmentacao_mais_confiavel(self):
        fixas = _predicoes("26092011", 0.40)
        componentes = _predicoes("26082026", 0.90)

        with (
            patch(
                "app.bloco_identificacao_service.classificar_oito_digitos",
                return_value=fixas,
            ),
            patch(
                "app.bloco_identificacao_service."
                "classificar_digitos_por_componentes",
                return_value=componentes,
            ),
        ):
            resultado, _ = reconhecer_data_obito_cnn(
                campo_processado=np.full((40, 160), 255, dtype=np.uint8)
            )

        self.assertEqual(resultado["dataFormatada"], "26/08/2026")
        self.assertEqual(resultado["estrategiaSegmentacao"], "componentes")

    def test_hora_com_dois_digitos_usa_formato_iso(self):
        resultado = selecionar_hora_plausivel(
            _predicoes("08", 0.95)
        )

        self.assertEqual(resultado["horaFormatada"], "08:00")

    def test_hora_vazia_nao_vira_falso_positivo(self):
        campo = np.full((100, 100, 3), 255, dtype=np.uint8)
        cv2.line(campo, (90, 0), (90, 99), (0, 0, 0), 3)

        resultado = _reconhecer_hora(campo)

        self.assertTrue(resultado["campoVazio"])
        self.assertIsNone(resultado["valorSugerido"])
        self.assertFalse(resultado["revisaoNecessaria"])

    def test_algarismos_encostados_sao_separados(self):
        imagem = np.full((65, 92), 255, dtype=np.uint8)
        cv2.rectangle(imagem, (6, 20), (16, 52), 0, -1)
        cv2.rectangle(imagem, (25, 20), (37, 52), 0, -1)
        cv2.rectangle(imagem, (51, 20), (64, 52), 0, -1)
        cv2.rectangle(imagem, (70, 20), (88, 52), 0, -1)
        cv2.line(imagem, (64, 36), (70, 36), 0, 1)

        with patch(
            "app.digit_service.classificar_celula_top_k",
            return_value=[{"digito": "0", "confianca": 0.9}],
        ):
            resultado = classificar_digitos_por_componentes(imagem, 4)

        self.assertEqual(len(resultado), 4)

    def test_idade_pode_ser_recalculada_pelas_datas_sugeridas(self):
        campos = {
            "dataNascimento": {
                "valor": None,
                "valorSugerido": "10/04/1999",
            },
            "dataObito": {
                "valor": None,
                "valorSugerido": "26/08/2026",
            },
            "idade": {
                "valor": 24,
                "valorSugerido": 24,
            },
        }

        _validar_idade_com_datas(campos)

        self.assertEqual(campos["idade"]["idadeSugeridaOriginal"], 24)
        self.assertEqual(campos["idade"]["valorSugerido"], 27)
        self.assertTrue(campos["idade"]["revisaoNecessaria"])

    def test_grade_numerica_vazia_nao_gera_codigo(self):
        campo = np.full((100, 300, 3), 255, dtype=np.uint8)

        resultado = _reconhecer_grade_numerica(
            campo,
            quantidade=8,
            metodo="teste-numerico",
            confianca_minima=0.90,
        )

        self.assertTrue(resultado["campoVazio"])
        self.assertIsNone(resultado["valorSugerido"])

    def test_grade_completa_de_baixa_confianca_vira_sugestao(self):
        campo = np.full((100, 300, 3), 255, dtype=np.uint8)
        cv2.line(campo, (20, 40), (260, 40), (180, 30, 20), 4)

        with patch(
            "app.bloco_ii_pipeline_service."
            "classificar_digitos_celulas_fixas",
            return_value=_predicoes("40000000", 0.50),
        ):
            resultado = _reconhecer_grade_numerica(
                campo,
                quantidade=8,
                metodo="teste-numerico",
                confianca_minima=0.90,
            )

        self.assertEqual(resultado["valorSugerido"], "40000000")
        self.assertTrue(resultado["revisaoNecessaria"])

    def test_divisoria_lateral_nao_vira_digito(self):
        imagem = np.full((45, 154), 255, dtype=np.uint8)
        cv2.rectangle(imagem, (30, 10), (35, 40), 0, -1)
        cv2.rectangle(imagem, (50, 10), (68, 40), 0, 2)
        cv2.rectangle(imagem, (85, 10), (103, 40), 0, 2)
        cv2.rectangle(imagem, (148, 15), (149, 28), 0, -1)

        quantidade = _quantidade_componentes_numericos(imagem)

        self.assertEqual(quantidade, 3)


if __name__ == "__main__":
    unittest.main()
