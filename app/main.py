import pytesseract
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from app.alinhamento_service import (
    gerar_previsualizacao_documento_alinhado,
)
from app.layout_service import (
    gerar_previsualizacao_campo_bloco_i,
    gerar_previsualizacao_campo_bloco_ii,
    gerar_previsualizacao_campo_bloco_iii,
    gerar_previsualizacao_campo_bloco_iv,
    gerar_previsualizacao_campo_bloco_v,
    gerar_previsualizacao_campo_bloco_vi,
    gerar_previsualizacao_campo_bloco_vii,
    gerar_previsualizacao_campo_bloco_viii,
    gerar_previsualizacao_campo_bloco_ix,
    gerar_previsualizacao_mapa_bloco_i,
    gerar_previsualizacao_mapa_bloco_ii,
    gerar_previsualizacao_mapa_bloco_iii,
    gerar_previsualizacao_mapa_bloco_iv,
    gerar_previsualizacao_mapa_bloco_v,
    gerar_previsualizacao_mapa_bloco_vi,
    gerar_previsualizacao_mapa_bloco_vii,
    gerar_previsualizacao_mapa_bloco_viii,
    gerar_previsualizacao_mapa_bloco_ix,
    listar_campos_bloco_i,
    listar_campos_bloco_ii,
    listar_campos_bloco_iii,
    listar_campos_bloco_iv,
    listar_campos_bloco_v,
    listar_campos_bloco_vi,
    listar_campos_bloco_vii,
    listar_campos_bloco_viii,
    listar_campos_bloco_ix,
)
from app.bloco_i_pipeline_service import (
    extrair_bloco_i,
    extrair_resultado_campo_bloco_i,
    gerar_previsualizacao_entrada_campo,
)
from app.bloco_ii_pipeline_service import (
    extrair_bloco_ii,
    extrair_resultado_campo_bloco_ii,
)
from app.bloco_iii_pipeline_service import (
    extrair_bloco_iii,
    extrair_resultado_campo_bloco_iii,
)
from app.bloco_iv_pipeline_service import (
    extrair_bloco_iv,
    extrair_resultado_campo_bloco_iv,
)
from app.bloco_v_pipeline_service import (
    extrair_bloco_v,
    extrair_resultado_campo_bloco_v,
)
from app.bloco_vi_pipeline_service import (
    extrair_bloco_vi,
    extrair_resultado_campo_bloco_vi,
)
from app.bloco_vii_pipeline_service import (
    extrair_bloco_vii,
    extrair_resultado_campo_bloco_vii,
)
from app.bloco_viii_pipeline_service import (
    extrair_bloco_viii,
    extrair_resultado_campo_bloco_viii,
)
from app.bloco_ix_pipeline_service import (
    extrair_bloco_ix,
    extrair_resultado_campo_bloco_ix,
)
from app.declaracao_obito_pipeline_service import (
    extrair_declaracao_obito,
)
from app.htr_service import (
    gerar_previsualizacao_entrada_htr,
    reconhecer_nome_manuscrito,
    gerar_previsualizacao_primeiro_nome_htr,
    reconhecer_primeiro_nome_manuscrito,
    reconhecer_naturalidade_manuscrita,
    reconhecer_candidatos_naturalidade,
)

from app.bloco_identificacao_service import (
    gerar_previsualizacao_bloco_i,
    gerar_previsualizacao_campo_nome,
    gerar_previsualizacao_nome_preprocessado,
    reconhecer_nome_falecido,
    gerar_previsualizacao_data_obito,
    gerar_previsualizacao_data_obito_preprocessada,
    reconhecer_data_obito,
    gerar_previsualizacao_segmentacao_data_obito,
    reconhecer_data_obito_cnn,
    gerar_previsualizacao_celulas_mnist,
    gerar_previsualizacao_hora,
    gerar_previsualizacao_hora_preprocessada,
    reconhecer_hora_cnn,
    gerar_previsualizacao_cartao_sus,
    gerar_previsualizacao_cartao_sus_preprocessado,
    gerar_previsualizacao_celulas_cartao_sus,
    reconhecer_cartao_sus_cnn,
    gerar_previsualizacao_naturalidade,
    gerar_previsualizacao_naturalidade_preprocessada,
)
from app.ocr_service import processar_documento
from app.digit_dataset_service import (
    adicionar_amostras_numericas,
    gerar_montagem_amostras,
    preparar_amostras_numericas,
    resumir_dataset_numerico,
)
from app.digit_service import obter_informacoes_modelo_digitos


app = FastAPI(title="EpiNotify OCR", version="0.2.0")

TIPOS_PERMITIDOS = {"image/jpeg", "image/png", "application/pdf"}
TAMANHO_MAXIMO = 10 * 1024 * 1024


async def validar_upload(arquivo: UploadFile) -> bytes:
    if arquivo.content_type not in TIPOS_PERMITIDOS:
        raise HTTPException(
            status_code=400,
            detail="Formato não permitido. Envie JPG, JPEG, PNG ou PDF.",
        )

    conteudo = await arquivo.read()
    if not conteudo:
        raise HTTPException(status_code=400, detail="O arquivo enviado está vazio.")
    if len(conteudo) > TAMANHO_MAXIMO:
        raise HTTPException(
            status_code=413, detail="O arquivo excede o limite de 10 MB."
        )
    return conteudo


@app.get("/health")
def health():
    try:
        versao = str(pytesseract.get_tesseract_version())
        idiomas = pytesseract.get_languages(config="")
        return {
            "status": "ok",
            "tesseract": versao,
            "portuguesDisponivel": "por" in idiomas,
        }
    except Exception as exception:
        return {
            "status": "erro",
            "tesseract": str(exception),
            "portuguesDisponivel": False,
        }


@app.post(
    "/teste/documento/alinhado",
    response_class=Response,
    responses={
        200: {
            "content": {
                "image/jpeg": {}
            },
            "description": (
                "Pré-visualização da página "
                "alinhada ao tamanho canônico"
            ),
        }
    },
)
async def testar_documento_alinhado(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, metadados = (
            gerar_previsualizacao_documento_alinhado(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    "inline; filename="
                    '"documento-alinhado.jpg"'
                ),
                "X-Alinhamento-Metodo": (
                    metadados[
                        "metodoAlinhamento"
                    ]
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        metadados[
                            "perspectivaCorrigida"
                        ]
                    ).lower()
                ),
                "X-Formulario-Tipo": (
                    metadados[
                        "tipoFormulario"
                    ]
                ),
                "X-Tamanho-Canonico": (
                    str(
                        metadados[
                            "larguraCanonica"
                        ]
                    )
                    + "x"
                    + str(
                        metadados[
                            "alturaCanonica"
                        ]
                    )
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao alinhar o documento: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/bloco-i/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização do mapa "
                "centralizado do Bloco I"
            ),
        }
    },
)
async def testar_mapa_bloco_i(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_mapa_bloco_i(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    "inline; filename="
                    '"mapa-bloco-i.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao mapear o Bloco I: "
                + str(exception)
            ),
        )


@app.get("/configuracao/bloco-i/campos")
def consultar_campos_bloco_i():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]

    return {
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_i(
            tipos_formulario[0]
        ),
    }


@app.post(
    "/teste/bloco-i/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização genérica "
                "de um campo do Bloco I"
            ),
        }
    },
)
async def testar_campo_mapeado_bloco_i(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_campo_bloco_i(
                conteudo,
                arquivo.content_type,
                campo,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    "inline; filename="
                    f'"campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Campo": campo,
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-ii/campos")
def consultar_campos_bloco_ii():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]

    return {
        "bloco": "II - Residência",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_ii(
            tipos_formulario[0]
        ),
    }


@app.post(
    "/teste/bloco-ii/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos nove campos "
                "mapeados do Bloco II - Residência"
            ),
        }
    },
)
async def testar_mapa_bloco_ii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_mapa_bloco_ii(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-ii.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao mapear o Bloco II: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/bloco-ii/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização de um campo "
                "mapeado do Bloco II"
            ),
        }
    },
)
async def testar_campo_mapeado_bloco_ii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_campo_bloco_ii(
                conteudo,
                arquivo.content_type,
                campo,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Bloco": "II",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco II "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-ii")
async def extrair_dados_bloco_ii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_bloco_ii(
            conteudo,
            arquivo.content_type,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o Bloco II: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/extracao/bloco-ii/{campo}/resultado",
)
async def testar_resultado_campo_bloco_ii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_resultado_campo_bloco_ii(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco II "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-iii/campos")
def consultar_campos_bloco_iii():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]

    return {
        "bloco": "III - Ocorrência",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_iii(
            tipos_formulario[0]
        ),
    }


@app.post(
    "/teste/bloco-iii/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos doze campos "
                "mapeados do Bloco III - Ocorrência"
            ),
        }
    },
)
async def testar_mapa_bloco_iii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_mapa_bloco_iii(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-iii.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao mapear o Bloco III: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/bloco-iii/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização de um campo "
                "mapeado do Bloco III"
            ),
        }
    },
)
async def testar_campo_mapeado_bloco_iii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_campo_bloco_iii(
                conteudo,
                arquivo.content_type,
                campo,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Bloco": "III",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco III "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-iii")
async def extrair_dados_bloco_iii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_bloco_iii(
            conteudo,
            arquivo.content_type,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o Bloco III: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/extracao/bloco-iii/{campo}/resultado",
)
async def testar_resultado_campo_bloco_iii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_resultado_campo_bloco_iii(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco III "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-iv/campos")
def consultar_campos_bloco_iv():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]

    return {
        "bloco": "IV - Fetal ou menor de 1 ano",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "processamentoCondicional": True,
        "campos": listar_campos_bloco_iv(
            tipos_formulario[0]
        ),
    }


@app.post(
    "/teste/bloco-iv/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos doze campos mapeados do "
                "Bloco IV - Fetal ou menor de 1 ano"
            ),
        }
    },
)
async def testar_mapa_bloco_iv(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_mapa_bloco_iv(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-iv.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao mapear o Bloco IV: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/bloco-iv/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização de um campo mapeado do Bloco IV"
            ),
        }
    },
)
async def testar_campo_mapeado_bloco_iv(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_campo_bloco_iv(
                conteudo,
                arquivo.content_type,
                campo,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Bloco": "IV",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco IV "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-iv")
async def extrair_dados_bloco_iv(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_bloco_iv(
            conteudo,
            arquivo.content_type,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o Bloco IV: "
                + str(exception)
            ),
        )


@app.post(
    "/teste/extracao/bloco-iv/{campo}/resultado",
)
async def testar_resultado_campo_bloco_iv(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_resultado_campo_bloco_iv(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco IV "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-v/campos")
def consultar_campos_bloco_v():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]

    return {
        "bloco": "V - Condições e causas do óbito",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_v(
            tipos_formulario[0]
        ),
    }


@app.post(
    "/teste/bloco-v/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos dezoito resultados mapeados "
                "do Bloco V - Condições e causas do óbito"
            ),
        }
    },
)
async def testar_mapa_bloco_v(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = gerar_previsualizacao_mapa_bloco_v(
            conteudo,
            arquivo.content_type,
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-v.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao mapear o Bloco V: " + str(exception),
        )


@app.post(
    "/teste/bloco-v/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização de um campo mapeado do Bloco V"
            ),
        }
    },
)
async def testar_campo_mapeado_bloco_v(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = gerar_previsualizacao_campo_bloco_v(
            conteudo,
            arquivo.content_type,
            campo,
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Bloco": "V",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco V "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-v")
async def extrair_dados_bloco_v(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_bloco_v(
            conteudo,
            arquivo.content_type,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao extrair o Bloco V: " + str(exception),
        )


@app.post(
    "/teste/extracao/bloco-v/{campo}/resultado",
)
async def testar_resultado_campo_bloco_v(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_resultado_campo_bloco_v(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco V "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-vi/campos")
def consultar_campos_bloco_vi():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]
    return {
        "bloco": "VI - Médico",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_vi(tipos_formulario[0]),
    }


@app.post(
    "/teste/bloco-vi/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "Pré-visualização dos sete campos do Bloco VI",
        }
    },
)
async def testar_mapa_bloco_vi(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_mapa_bloco_vi(
            conteudo,
            arquivo.content_type,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-vi.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao mapear o Bloco VI: " + str(exception),
        )


@app.post(
    "/teste/bloco-vi/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "Pré-visualização de um campo do Bloco VI",
        }
    },
)
async def testar_campo_mapeado_bloco_vi(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_campo_bloco_vi(
            conteudo,
            arquivo.content_type,
            campo,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Bloco": "VI",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco VI "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-vi")
async def extrair_dados_bloco_vi(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_bloco_vi(conteudo, arquivo.content_type)
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao extrair o Bloco VI: " + str(exception),
        )


@app.post("/teste/extracao/bloco-vi/{campo}/resultado")
async def testar_resultado_campo_bloco_vi(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_resultado_campo_bloco_vi(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco VI "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-vii/campos")
def consultar_campos_bloco_vii():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]
    return {
        "bloco": "VII - Causas externas",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_vii(tipos_formulario[0]),
    }


@app.post(
    "/teste/bloco-vii/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos dez campos do Bloco VII"
            ),
        }
    },
)
async def testar_mapa_bloco_vii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_mapa_bloco_vii(
            conteudo,
            arquivo.content_type,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-vii.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao mapear o Bloco VII: " + str(exception),
        )


@app.post(
    "/teste/bloco-vii/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "Pré-visualização de um campo do Bloco VII",
        }
    },
)
async def testar_campo_mapeado_bloco_vii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_campo_bloco_vii(
            conteudo,
            arquivo.content_type,
            campo,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Bloco": "VII",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco VII "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-vii")
async def extrair_dados_bloco_vii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_bloco_vii(conteudo, arquivo.content_type)
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao extrair o Bloco VII: " + str(exception),
        )


@app.post("/teste/extracao/bloco-vii/{campo}/resultado")
async def testar_resultado_campo_bloco_vii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_resultado_campo_bloco_vii(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco VII "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-viii/campos")
def consultar_campos_bloco_viii():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]
    return {
        "bloco": "VIII - Cartório",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "responsavelPreenchimento": "Oficial do Registro Civil",
        "campos": listar_campos_bloco_viii(tipos_formulario[0]),
    }


@app.post(
    "/teste/bloco-viii/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos cinco campos do Bloco VIII"
            ),
        }
    },
)
async def testar_mapa_bloco_viii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_mapa_bloco_viii(
            conteudo,
            arquivo.content_type,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-viii.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao mapear o Bloco VIII: " + str(exception),
        )


@app.post(
    "/teste/bloco-viii/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "Pré-visualização de um campo do Bloco VIII",
        }
    },
)
async def testar_campo_mapeado_bloco_viii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_campo_bloco_viii(
            conteudo,
            arquivo.content_type,
            campo,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Bloco": "VIII",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco VIII "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-viii")
async def extrair_dados_bloco_viii(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_bloco_viii(conteudo, arquivo.content_type)
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao extrair o Bloco VIII: " + str(exception),
        )


@app.post("/teste/extracao/bloco-viii/{campo}/resultado")
async def testar_resultado_campo_bloco_viii(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_resultado_campo_bloco_viii(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco VIII "
                f"'{campo}': {exception}"
            ),
        )


@app.get("/configuracao/bloco-ix/campos")
def consultar_campos_bloco_ix():
    tipos_formulario = [
        "do-oficial-01-14",
        "do-epidemiologica-a4",
    ]
    return {
        "bloco": "IX - Localidade sem médico",
        "tiposFormulario": tipos_formulario,
        "gradeInternaCompartilhada": True,
        "campos": listar_campos_bloco_ix(tipos_formulario[0]),
    }


@app.post(
    "/teste/bloco-ix/mapeado",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização dos três campos do Bloco IX"
            ),
        }
    },
)
async def testar_mapa_bloco_ix(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_mapa_bloco_ix(
            conteudo,
            arquivo.content_type,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="mapa-bloco-ix.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Quantidade-Campos": str(
                    metadados["quantidadeCampos"]
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao mapear o Bloco IX: " + str(exception),
        )


@app.post(
    "/teste/bloco-ix/campo/{campo}",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "Pré-visualização de um campo do Bloco IX",
        }
    },
)
async def testar_campo_mapeado_bloco_ix(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        imagem, metadados = gerar_previsualizacao_campo_bloco_ix(
            conteudo,
            arquivo.content_type,
            campo,
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    f'inline; filename="campo-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Bloco": "IX",
                "X-Campo": campo,
                "X-Tipo-Conteudo": metadados.get(
                    "tipoConteudo",
                    "não-informado",
                ),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo do Bloco IX "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/extrair/bloco-ix")
async def extrair_dados_bloco_ix(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_bloco_ix(conteudo, arquivo.content_type)
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao extrair o Bloco IX: " + str(exception),
        )


@app.post("/teste/extracao/bloco-ix/{campo}/resultado")
async def testar_resultado_campo_bloco_ix(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)
    try:
        return extrair_resultado_campo_bloco_ix(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o campo do Bloco IX "
                f"'{campo}': {exception}"
            ),
        )


@app.post("/processar")
async def processar(arquivo: UploadFile = File(...)):
    conteudo = await validar_upload(arquivo)

    try:
        texto = processar_documento(conteudo, arquivo.content_type)
        return {
            "arquivo": arquivo.filename,
            "tipoArquivo": arquivo.content_type,
            "textoBruto": texto,
        }
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=503, detail="Tesseract OCR não foi encontrado."
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro durante o processamento OCR: "
                + str(exception)
            ),
        )


@app.post("/extrair/declaracao-obito")
async def extrair_dados_declaracao_obito(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return await run_in_threadpool(
            extrair_declaracao_obito,
            conteudo,
            arquivo.content_type,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair a Declaração de Óbito: "
                + str(exception)
            ),
        )


@app.post("/extrair/bloco-i")
async def extrair_dados_bloco_i(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_bloco_i(
            conteudo,
            arquivo.content_type,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao extrair o Bloco I: "
                + str(exception)
            ),
        )


def _montar_rotulos_dataset(
    data_obito: str | None,
    hora_obito: str | None,
    cartao_sus: str | None,
    data_nascimento: str | None,
    idade: str | None,
) -> dict[str, str | None]:
    return {
        "dataObito": data_obito,
        "horaObito": hora_obito,
        "cartaoSus": cartao_sus,
        "dataNascimento": data_nascimento,
        "idade": idade,
    }


@app.post(
    "/teste/dataset/digitos",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": (
                "Pré-visualização das células e dos rótulos antes "
                "de adicionar amostras ao dataset"
            ),
        }
    },
)
async def testar_dataset_digitos(
    arquivo: UploadFile = File(...),
    data_obito: str = Form(
        "",
        description="Gabarito escrito na ficha: 8 dígitos (DDMMAAAA).",
    ),
    hora_obito: str = Form(
        "",
        description="Gabarito escrito na ficha: 2 ou 4 dígitos.",
    ),
    cartao_sus: str = Form(
        "",
        description="Gabarito escrito na ficha: 15 dígitos.",
    ),
    data_nascimento: str = Form(
        "",
        description="Gabarito escrito na ficha: 8 dígitos (DDMMAAAA).",
    ),
    idade: str = Form(
        "",
        description="Gabarito escrito na ficha: 1, 2 ou 3 dígitos.",
    ),
    ignorar_posicoes: str = Form(
        "",
        description="Opcional. Exemplo: cartaoSus:7,cartaoSus:9.",
    ),
):
    conteudo = await validar_upload(arquivo)
    rotulos = _montar_rotulos_dataset(
        data_obito,
        hora_obito,
        cartao_sus,
        data_nascimento,
        idade,
    )

    try:
        amostras, metadados = preparar_amostras_numericas(
            conteudo,
            arquivo.content_type,
            rotulos,
            ignorar_posicoes,
        )
        montagem = gerar_montagem_amostras(amostras)
        return Response(
            content=montagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="dataset-digitos.jpg"'
                ),
                "X-Formulario-Tipo": metadados["tipoFormulario"],
                "X-Quantidade-Amostras": str(len(amostras)),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao preparar o dataset: " + str(exception),
        )


@app.post("/dataset/digitos/adicionar")
async def adicionar_dataset_digitos(
    arquivo: UploadFile = File(...),
    data_obito: str = Form(
        "",
        description="Gabarito escrito na ficha: 8 dígitos (DDMMAAAA).",
    ),
    hora_obito: str = Form(
        "",
        description="Gabarito escrito na ficha: 2 ou 4 dígitos.",
    ),
    cartao_sus: str = Form(
        "",
        description="Gabarito escrito na ficha: 15 dígitos.",
    ),
    data_nascimento: str = Form(
        "",
        description="Gabarito escrito na ficha: 8 dígitos (DDMMAAAA).",
    ),
    idade: str = Form(
        "",
        description="Gabarito escrito na ficha: 1, 2 ou 3 dígitos.",
    ),
    ignorar_posicoes: str = Form(
        "",
        description="Opcional. Exemplo: cartaoSus:7,cartaoSus:9.",
    ),
):
    conteudo = await validar_upload(arquivo)
    rotulos = _montar_rotulos_dataset(
        data_obito,
        hora_obito,
        cartao_sus,
        data_nascimento,
        idade,
    )

    try:
        return adicionar_amostras_numericas(
            conteudo,
            arquivo.content_type,
            arquivo.filename,
            rotulos,
            ignorar_posicoes,
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao adicionar amostras: " + str(exception),
        )


@app.get("/dataset/digitos/resumo")
def consultar_dataset_digitos():
    return {
        "dataset": resumir_dataset_numerico(),
        "classificador": obter_informacoes_modelo_digitos(),
    }


@app.post(
    "/teste/extracao/bloco-i/{campo}/entrada",
    response_class=Response,
)
async def testar_entrada_extracao_bloco_i(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, metadados = (
            gerar_previsualizacao_entrada_campo(
                conteudo,
                arquivo.content_type,
                campo,
            )
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    "inline; filename="
                    f'"entrada-{campo}.jpg"'
                ),
                "X-Formulario-Tipo": (
                    metadados["tipoFormulario"]
                ),
                "X-Campo": campo,
            },
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao preparar a entrada "
                f"do campo '{campo}': {exception}"
            ),
        )


@app.post(
    "/teste/extracao/bloco-i/{campo}/resultado",
)
async def testar_resultado_campo_bloco_i(
    campo: str,
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(arquivo)

    try:
        return extrair_resultado_campo_bloco_i(
            conteudo,
            arquivo.content_type,
            campo,
        )
    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao testar o resultado "
                f"do campo '{campo}': {exception}"
            ),
        )


@app.post(
    "/teste/bloco-i",
    response_class=Response,
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "Pré-visualização do recorte do Bloco I",
        }
    },
)
async def testar_recorte_bloco_i(arquivo: UploadFile = File(...)):
    conteudo = await validar_upload(arquivo)

    try:
        imagem, perspectiva_corrigida = gerar_previsualizacao_bloco_i(
            conteudo, arquivo.content_type
        )
        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": 'inline; filename="bloco-i.jpg"',
                "X-Perspectiva-Corrigida": str(perspectiva_corrigida).lower(),
            },
        )
    except ValueError as exception:
        raise HTTPException(status_code=400, detail=str(exception))
    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Erro ao recortar o Bloco I: " + str(exception),
        )
@app.post(
    "/teste/bloco-i/nome",
    response_class=Response,
    responses={
        200: {
            "content": {
                "image/jpeg": {}
            },
            "description": (
                "Pré-visualização do campo Nome do falecido"
            ),
        }
    },
)
async def testar_recorte_campo_nome(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_campo_nome(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="campo-nome.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo Nome: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/nome/preprocessado",
    response_class=Response,
    responses={
        200: {
            "content": {
                "image/jpeg": {}
            },
            "description": (
                "Pré-visualização do campo Nome "
                "após o pré-processamento"
            ),
        }
    },
)
async def testar_nome_preprocessado(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_nome_preprocessado(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"campo-nome-processado.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao pré-processar o campo Nome: "
                + str(exception)
            ),
        )

@app.post("/ocr/bloco-i/nome")
async def executar_ocr_nome(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        texto, perspectiva_corrigida = (
            reconhecer_nome_falecido(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "nomeFalecido",
            "textoReconhecido": texto,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": "tesseract",
        }

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=503,
            detail=(
                "Tesseract OCR não foi encontrado."
            ),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro no OCR do campo Nome: "
                + str(exception)
            ),
        )  

@app.post("/htr/bloco-i/nome")
async def executar_htr_nome(
        arquivo: UploadFile = File(...),
    ):
        conteudo = await validar_upload(
            arquivo
        )

        try:
            texto, perspectiva_corrigida = (
                reconhecer_nome_manuscrito(
                    conteudo,
                    arquivo.content_type,
                )
            )

            return {
                "campo": "nomeFalecido",
                "textoReconhecido": texto,
                "perspectivaCorrigida": (
                    perspectiva_corrigida
                ),
                "metodo": (
                    "microsoft/"
                    "trocr-base-handwritten"
                ),
            }

        except ValueError as exception:
            raise HTTPException(
                status_code=400,
                detail=str(exception),
            )

        except Exception as exception:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Erro no reconhecimento "
                    "manuscrito do campo Nome: "
                    + str(exception)
                ),
            )


@app.post(
    "/teste/htr/bloco-i/nome",
    response_class=Response,
)
async def testar_entrada_htr_nome(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_entrada_htr(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"entrada-htr-nome.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao gerar a entrada HTR: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/htr/bloco-i/primeiro-nome",
    response_class=Response,
)
async def testar_primeiro_nome_htr(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_primeiro_nome_htr(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"primeiro-nome-htr.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o primeiro nome: "
                + str(exception)
            ),
        )

@app.post("/htr/bloco-i/primeiro-nome")
async def executar_htr_primeiro_nome(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        texto, perspectiva_corrigida = (
            reconhecer_primeiro_nome_manuscrito(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "primeiroNomeFalecido",
            "textoReconhecido": texto,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": (
                "microsoft/"
                "trocr-base-handwritten"
            ),
        }

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro no reconhecimento "
                "do primeiro nome: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/data-obito",
    response_class=Response,
)
async def testar_recorte_data_obito(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_data_obito(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"campo-data-obito.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar a Data "
                "do óbito: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/data-obito/preprocessada",
    response_class=Response,
)
async def testar_data_obito_preprocessada(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_data_obito_preprocessada(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"data-obito-processada.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao pré-processar "
                "a Data do óbito: "
                + str(exception)
            ),
        )

@app.post("/ocr/bloco-i/data-obito")
async def executar_ocr_data_obito(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        resultado, perspectiva_corrigida = (
            reconhecer_data_obito(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "dataObito",
            **resultado,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": "tesseract-numerico",
        }

    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=503,
            detail=(
                "Tesseract OCR não foi encontrado."
            ),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro no OCR da Data do óbito: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/data-obito/segmentacao",
    response_class=Response,
)
async def testar_segmentacao_data_obito(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_segmentacao_data_obito(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"segmentacao-data-obito.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao segmentar a Data "
                "do óbito: "
                + str(exception)
            ),
        )

@app.post("/cnn/bloco-i/data-obito")
async def executar_cnn_data_obito(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        resultado, perspectiva_corrigida = (
            reconhecer_data_obito_cnn(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "dataObito",
            **resultado,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": "cnn-mnist-local",
        }

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro na classificação CNN "
                "da Data do óbito: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/data-obito/mnist",
    response_class=Response,
)
async def testar_celulas_mnist(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_celulas_mnist(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"celulas-mnist.jpg"'
                ),
                "X-Perspectiva-Corrigida": str(
                    perspectiva_corrigida
                ).lower(),
            },
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao visualizar "
                "as células MNIST: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/hora",
    response_class=Response,
)
async def testar_recorte_campo_hora(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_hora(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename="campo-hora.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar o campo Hora: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/hora/preprocessada",
    response_class=Response,
)
async def testar_hora_preprocessada(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_hora_preprocessada(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"hora-preprocessada.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao pré-processar "
                "a Hora do óbito: "
                + str(exception)
            ),
        )

@app.post("/cnn/bloco-i/hora")
async def executar_cnn_hora(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        resultado, perspectiva_corrigida = (
            reconhecer_hora_cnn(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "horaObito",
            **resultado,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": "cnn-mnist-local",
        }

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro na classificação CNN "
                "da Hora do óbito: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/cartao-sus",
    response_class=Response,
)
async def testar_recorte_cartao_sus(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_cartao_sus(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"campo-cartao-sus.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar "
                "o campo Cartão SUS: "
                + str(exception)
            ),
        )   

@app.post(
    "/teste/bloco-i/cartao-sus/preprocessado",
    response_class=Response,
)
async def testar_cartao_sus_preprocessado(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_cartao_sus_preprocessado(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"cartao-sus-processado.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao pré-processar "
                "o Cartão SUS: "
                + str(exception)
            ),
        )    

@app.post(
    "/teste/bloco-i/cartao-sus/celulas",
    response_class=Response,
)
async def testar_celulas_cartao_sus(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_celulas_cartao_sus(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"celulas-cartao-sus.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao segmentar "
                "o Cartão SUS: "
                + str(exception)
            ),
        )

@app.post("/cnn/bloco-i/cartao-sus")
async def executar_cnn_cartao_sus(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        resultado, perspectiva_corrigida = (
            reconhecer_cartao_sus_cnn(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "cartaoSus",
            **resultado,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": "cnn-mnist-local",
        }

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro na classificação CNN "
                "do Cartão SUS: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/naturalidade",
    response_class=Response,
)
async def testar_recorte_naturalidade(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_naturalidade(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"campo-naturalidade.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao recortar "
                "o campo Naturalidade: "
                + str(exception)
            ),
        )

@app.post(
    "/teste/bloco-i/naturalidade/preprocessada",
    response_class=Response,
)
async def testar_naturalidade_preprocessada(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        imagem, perspectiva_corrigida = (
            gerar_previsualizacao_naturalidade_preprocessada(
                conteudo,
                arquivo.content_type,
            )
        )

        return Response(
            content=imagem,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": (
                    'inline; filename='
                    '"naturalidade-processada.jpg"'
                ),
                "X-Perspectiva-Corrigida": (
                    str(
                        perspectiva_corrigida
                    ).lower()
                ),
            },
        )

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao pré-processar "
                "a Naturalidade: "
                + str(exception)
            ),
        )

@app.post("/htr/bloco-i/naturalidade")
async def executar_htr_naturalidade(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        texto, perspectiva_corrigida = (
            reconhecer_naturalidade_manuscrita(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "naturalidade",
            "textoReconhecido": texto,
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": (
                "microsoft/"
                "trocr-base-handwritten"
            ),
            "revisaoNecessaria": True,
        }

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro no reconhecimento "
                "da Naturalidade: "
                + str(exception)
            ),
        )


@app.post(
    "/htr/bloco-i/naturalidade/candidatos"
)
async def executar_candidatos_naturalidade(
    arquivo: UploadFile = File(...),
):
    conteudo = await validar_upload(
        arquivo
    )

    try:
        candidatos, perspectiva_corrigida = (
            reconhecer_candidatos_naturalidade(
                conteudo,
                arquivo.content_type,
            )
        )

        return {
            "campo": "naturalidade",
            "candidatos": candidatos,
            "quantidadeCandidatos": len(
                candidatos
            ),
            "perspectivaCorrigida": (
                perspectiva_corrigida
            ),
            "metodo": (
                "microsoft/"
                "trocr-base-handwritten"
            ),
        }

    except ValueError as exception:
        raise HTTPException(
            status_code=400,
            detail=str(exception),
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "Erro ao gerar candidatos "
                "para Naturalidade: "
                + str(exception)
            ),
        )
