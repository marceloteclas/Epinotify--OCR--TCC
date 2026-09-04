import os
import unittest
from unittest.mock import patch

from pydantic import BaseModel

from app import ia_providers


class RespostaTeste(BaseModel):
    valor: str | None


class IaProvidersTest(unittest.TestCase):
    def test_gemini_e_o_provedor_padrao(self):
        esperado = ia_providers.ResultadoProvedorIa(
            declaracao=RespostaTeste(valor="ok"),
            provedor="gemini",
            modelo="modelo-teste",
        )
        ambiente = dict(os.environ)
        ambiente.pop("EPINOTIFY_IA_PROVIDER", None)
        with (
            patch.dict(os.environ, ambiente, clear=True),
            patch.object(
                ia_providers,
                "_extrair_gemini",
                return_value=esperado,
            ) as extrair,
            patch.dict(
                ia_providers.PROVEDORES,
                {"gemini": ia_providers._extrair_gemini},
                clear=True,
            ),
        ):
            resultado = ia_providers.extrair_com_provedor(
                b"pdf", "application/pdf", "prompt", RespostaTeste
            )

        extrair.assert_called_once()
        self.assertEqual(resultado.provedor, "gemini")

    def test_openai_pode_ser_selecionada_por_configuracao(self):
        esperado = ia_providers.ResultadoProvedorIa(
            declaracao=RespostaTeste(valor="ok"),
            provedor="openai",
            modelo="modelo-teste",
        )
        with (
            patch.dict(
                os.environ,
                {"EPINOTIFY_IA_PROVIDER": "openai"},
            ),
            patch.object(
                ia_providers,
                "_extrair_openai",
                return_value=esperado,
            ) as extrair,
            patch.dict(
                ia_providers.PROVEDORES,
                {"openai": ia_providers._extrair_openai},
                clear=True,
            ),
        ):
            resultado = ia_providers.extrair_com_provedor(
                b"pdf", "application/pdf", "prompt", RespostaTeste
            )

        extrair.assert_called_once()
        self.assertEqual(resultado.provedor, "openai")

    def test_provedor_invalido_exibe_opcoes(self):
        with patch.dict(
            os.environ,
            {"EPINOTIFY_IA_PROVIDER": "inexistente"},
        ):
            with self.assertRaisesRegex(ValueError, "gemini, openai"):
                ia_providers.extrair_com_provedor(
                    b"pdf", "application/pdf", "prompt", RespostaTeste
                )

    def test_gemini_exige_chave_antes_de_importar_sdk(self):
        ambiente = dict(os.environ)
        ambiente.pop("GEMINI_API_KEY", None)
        with patch.dict(os.environ, ambiente, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                ia_providers._extrair_gemini(
                    b"pdf", "application/pdf", "prompt", RespostaTeste
                )

    def test_esquema_pydantic_e_compativel_com_json_schema_gemini(self):
        from google.genai import types

        esquema = RespostaTeste.model_json_schema()
        configuracao = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=esquema,
            temperature=0,
        )

        self.assertEqual(configuracao.response_json_schema, esquema)
        self.assertIsNone(configuracao.response_schema)

    def test_resolucao_alta_existe_no_sdk_gemini(self):
        from google.genai import types

        configuracao = types.GenerateContentConfig(
            media_resolution=(
                types.MediaResolution.MEDIA_RESOLUTION_HIGH
            )
        )

        self.assertEqual(
            configuracao.media_resolution,
            types.MediaResolution.MEDIA_RESOLUTION_HIGH,
        )


if __name__ == "__main__":
    unittest.main()
