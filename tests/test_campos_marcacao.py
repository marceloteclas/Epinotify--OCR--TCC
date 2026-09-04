import unittest

import cv2
import numpy as np

from app.bloco_i_pipeline_service import (
    CONFIGURACOES_CAIXAS,
    reconhecer_grupo_caixas,
)


class CamposMarcacaoTest(unittest.TestCase):
    """Regressão das opções impressas como caixas na Declaração de Óbito."""

    @staticmethod
    def _imagem_caixas_dinamicas(
        configuracao: dict,
        alvo: tuple[int, int] | None,
    ) -> np.ndarray:
        altura = 150
        largura = 700
        imagem = np.full(
            (altura, largura, 3),
            255,
            dtype=np.uint8,
        )

        for indice_coluna, coluna in enumerate(
            configuracao["colunas"]
        ):
            centro_relativo = coluna.get(
                "centroX",
                sum(coluna["faixaX"]) / 2,
            )
            centro_x = int(round(centro_relativo * largura))

            for indice_linha, _ in enumerate(coluna["opcoes"]):
                centro_y = 22 + indice_linha * 31
                cv2.rectangle(
                    imagem,
                    (centro_x - 11, centro_y - 11),
                    (centro_x + 11, centro_y + 11),
                    (0, 0, 0),
                    2,
                )

                if alvo == (indice_coluna, indice_linha):
                    # A tinta azul imita as três DOs usadas na validação.
                    cor_tinta = (180, 30, 20)
                    cv2.line(
                        imagem,
                        (centro_x - 8, centro_y - 8),
                        (centro_x + 8, centro_y + 8),
                        cor_tinta,
                        4,
                    )
                    cv2.line(
                        imagem,
                        (centro_x + 8, centro_y - 8),
                        (centro_x - 8, centro_y + 8),
                        cor_tinta,
                        4,
                    )

        return imagem

    @staticmethod
    def _imagem_caixa_fixa(
        configuracao: dict,
        indice_alvo: int | None,
    ) -> np.ndarray:
        altura = 240
        largura = 800
        imagem = np.full(
            (altura, largura, 3),
            255,
            dtype=np.uint8,
        )

        if indice_alvo is None:
            return imagem

        _, _, (x1, y1, x2, y2) = configuracao[
            "caixasFixas"
        ][indice_alvo]
        inicio_x = int(round(x1 * largura)) + 2
        inicio_y = int(round(y1 * altura)) + 2
        fim_x = int(round(x2 * largura)) - 2
        fim_y = int(round(y2 * altura)) - 2
        cv2.rectangle(
            imagem,
            (inicio_x, inicio_y),
            (fim_x, fim_y),
            (180, 30, 20),
            -1,
        )
        return imagem

    def test_reconhece_todas_as_opcoes_configuradas(self):
        quantidade_testada = 0

        for campo, configuracao in CONFIGURACOES_CAIXAS.items():
            caixas_fixas = configuracao.get("caixasFixas")

            if caixas_fixas:
                for indice, (valor, codigo, _) in enumerate(
                    caixas_fixas
                ):
                    with self.subTest(campo=campo, valor=valor):
                        resultado = reconhecer_grupo_caixas(
                            self._imagem_caixa_fixa(
                                configuracao,
                                indice,
                            ),
                            campo,
                        )
                        reconhecido = (
                            resultado.get("valor")
                            or resultado.get("valorSugerido")
                        )
                        self.assertEqual(reconhecido, valor)
                        self.assertEqual(
                            resultado.get("codigo")
                            or resultado.get("codigoSugerido"),
                            codigo,
                        )
                        quantidade_testada += 1
                continue

            for indice_coluna, coluna in enumerate(
                configuracao["colunas"]
            ):
                for indice_linha, (valor, codigo) in enumerate(
                    coluna["opcoes"]
                ):
                    with self.subTest(campo=campo, valor=valor):
                        resultado = reconhecer_grupo_caixas(
                            self._imagem_caixas_dinamicas(
                                configuracao,
                                (indice_coluna, indice_linha),
                            ),
                            campo,
                        )
                        reconhecido = (
                            resultado.get("valor")
                            or resultado.get("valorSugerido")
                        )
                        self.assertEqual(reconhecido, valor)
                        self.assertEqual(
                            resultado.get("codigo")
                            or resultado.get("codigoSugerido"),
                            codigo,
                        )
                        quantidade_testada += 1

        # Protege a abrangência contra remoções acidentais de opções.
        self.assertEqual(quantidade_testada, 83)

    def test_caixas_impressas_sem_marcacao_ficam_vazias(self):
        for campo, configuracao in CONFIGURACOES_CAIXAS.items():
            with self.subTest(campo=campo):
                if configuracao.get("caixasFixas"):
                    imagem = self._imagem_caixa_fixa(
                        configuracao,
                        None,
                    )
                else:
                    imagem = self._imagem_caixas_dinamicas(
                        configuracao,
                        None,
                    )

                resultado = reconhecer_grupo_caixas(imagem, campo)
                self.assertIsNone(resultado.get("valor"))
                self.assertIsNone(resultado.get("valorSugerido"))
                self.assertTrue(resultado.get("campoVazio"))


if __name__ == "__main__":
    unittest.main()
