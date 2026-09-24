# EpiNotify — Serviço OCR e IA

Serviço de processamento de documentos do protótipo **EpiNotify**, desenvolvido como Trabalho de Conclusão de Curso de Análise e Desenvolvimento de Sistema, realizado pelo aluno Marcelo de Jesus. A API recebe uma Declaração de Óbito (DO) em PDF, JPEG ou PNG e devolve uma estrutura com os Blocos I a IX, valores sugeridos, campos vazios, alertas e informações para revisão humana.

> **Importante:** este é um protótipo acadêmico. Utilize somente documentos com dados fictícios. O envio de documentos reais a serviços externos deve respeitar autorização institucional, base legal, contratos, segurança da informação e LGPD.

## Papel deste repositório

O projeto oferece duas formas de extração sem alterar o contrato utilizado pelo backend:

- **OCR local:** utiliza processamento de imagem, Tesseract, modelos de escrita manuscrita e regras específicas para os campos da DO;
- **IA multimodal:** envia o documento ao provedor configurado, interpreta os Blocos I a IX e aplica validações e refinamentos.

Fluxo completo:

```text
Frontend React (porta 5173)
        |
        v
Backend Spring Boot (porta 8080)
        |
        v
API OCR/IA FastAPI (este projeto, porta 8001)
        |
        +--> OCR local
        |
        +--> Gemini ou OpenAI, conforme configuração
```

Se o modo multimodal falhar e a contingência estiver habilitada, o pipeline local pode ser acionado automaticamente.

## Funcionalidades implementadas

- recebimento de PDF, JPEG e PNG de até 10 MB;
- conversão da primeira página do PDF para imagem;
- detecção e correção de perspectiva do formulário;
- identificação do modelo de DO epidemiológica A4;
- mapeamento dos Blocos I a IX;
- recortes de campos para diagnóstico visual;
- leitura local com Tesseract, OpenCV, CNN e modelo HTR;
- extração multimodal com Gemini;
- adaptador alternativo para OpenAI;
- validações de datas, códigos, marcações e aplicabilidade;
- refinamento adicional de campos numéricos;
- retorno de valores, sugestões e motivos de revisão;
- fallback para outro modelo Gemini e para OCR local;
- documentação interativa pelo Swagger;
- testes automatizados e scripts de avaliação.

A API não grava o resultado definitivo. Ela produz sugestões para que o backend e a interface realizem a conferência humana.

## Tecnologias

- Python;
- FastAPI e Uvicorn;
- OpenCV;
- Tesseract OCR e Pytesseract;
- PyMuPDF;
- NumPy e Pillow;
- PyTorch e Torchvision;
- Transformers e SentencePiece;
- modelo TrOCR para escrita manuscrita;
- Google Gen AI SDK;
- OpenAI SDK;
- Pydantic.

## Organização principal

```text
app/
├── main.py                              # Rotas FastAPI
├── declaracao_obito_pipeline_service.py # Seleção do modo de extração
├── multimodal_service.py                # Extração e refinamento multimodal
├── ia_providers.py                      # Adaptadores Gemini e OpenAI
├── alinhamento_service.py               # Correção do documento
├── layout_service.py                    # Coordenadas dos campos
├── ocr_service.py                       # Tesseract e conversão de arquivos
└── bloco_*_pipeline_service.py           # Regras dos Blocos I a IX

tests/       # Testes automatizados
scripts/     # Avaliação e treinamento
docs/        # Contrato e plano de validação
data/        # Bases auxiliares sem dados pessoais reais
models/      # Modelos locais
```

## Pré-requisitos

Instale antes de começar:

- [Git](https://git-scm.com/downloads);
- Python — o ambiente atual foi validado com Python 3.14;
- [Tesseract OCR para Windows](https://github.com/UB-Mannheim/tesseract/wiki), incluindo o idioma português;
- uma chave do Gemini ou da OpenAI apenas se utilizar o modo multimodal.

O código local procura o Tesseract neste caminho:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

Se o programa estiver em outro local, ajuste `tesseract_cmd` em `app/ocr_service.py`.

Confirme as instalações:

```powershell
python --version
tesseract --version
```

## Instalação passo a passo

### 1. Baixar o projeto

```powershell
git clone https://github.com/marceloteclas/Epinotify--OCR--TCC.git
cd Epinotify--OCR--TCC
```

### 2. Criar o ambiente virtual

```powershell
python -m venv .venv
```

### 3. Ativar o ambiente

No PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Quando o ambiente estiver ativo, o terminal mostrará `(.venv)` antes do caminho.

### 4. Instalar as dependências

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

O download inicial pode demorar porque PyTorch e Transformers são dependências maiores.

### 5. Instalar e verificar o idioma português do Tesseract

Depois da instalação do Tesseract, confirme:

```powershell
tesseract --list-langs
```

A lista deve apresentar `por`. O endpoint `/health` também informa se o idioma está disponível.

## Escolher o modo de extração

Crie um arquivo chamado `.env` na raiz do projeto. Esse arquivo é ignorado pelo Git e nunca deve ser publicado.

### Opção A — Gemini

```env
EPINOTIFY_EXTRACAO_MODE=ia
EPINOTIFY_IA_PROVIDER=gemini
GEMINI_API_KEY=COLOQUE_SUA_CHAVE_AQUI
GEMINI_MULTIMODAL_MODEL=gemini-3.6-flash
GEMINI_FALLBACK_MODELS=gemini-3.5-flash
GEMINI_TIMEOUT_SECONDS=240
GEMINI_MEDIA_RESOLUTION=high
EPINOTIFY_IA_REFINAR_NUMERICOS=true
EPINOTIFY_IA_FALLBACK_LOCAL=true
```

Use somente modelos disponíveis em sua conta do Google AI Studio. Cotas, disponibilidade e cobrança são determinadas pelo provedor.

### Opção B — OpenAI

```env
EPINOTIFY_EXTRACAO_MODE=ia
EPINOTIFY_IA_PROVIDER=openai
OPENAI_API_KEY=COLOQUE_SUA_CHAVE_AQUI
OPENAI_MULTIMODAL_MODEL=gpt-5.6
OPENAI_REASONING_EFFORT=medium
OPENAI_TIMEOUT_SECONDS=240
EPINOTIFY_IA_FALLBACK_LOCAL=true
```

Use um modelo multimodal disponível em sua conta. A API da OpenAI possui cobrança independente da assinatura do ChatGPT.

### Opção C — processamento somente local

```env
EPINOTIFY_EXTRACAO_MODE=local
```

Nesse modo nenhuma API externa é acionada. A qualidade dependerá dos modelos locais, das regras implementadas e da qualidade da imagem.

## Iniciar a API

Com o ambiente virtual ativo:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Aguarde:

```text
Application startup complete.
```

Endereços úteis:

- verificação: [http://127.0.0.1:8001/health](http://127.0.0.1:8001/health);
- documentação Swagger: [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs);
- especificação OpenAPI: [http://127.0.0.1:8001/openapi.json](http://127.0.0.1:8001/openapi.json).

No Windows, recomenda-se iniciar sem `--reload` durante testes e apresentações. O recarregamento cria outro processo e pode aumentar o tempo de inicialização.

## Primeiro teste pelo Swagger

1. abra `http://127.0.0.1:8001/docs`;
2. localize `POST /extrair/declaracao-obito`;
3. selecione **Try it out**;
4. anexe uma DO com dados fictícios;
5. selecione **Execute**;
6. aguarde a resposta;
7. procure no JSON a seção `processamento`.

No modo multimodal, `processamento.provedor` e `processamento.modelo` indicam qual serviço realizou a leitura. Se aparecer `fallbackIaMultimodal`, a API externa falhou e o OCR local foi utilizado como contingência.

## Rota principal

```http
POST /extrair/declaracao-obito
Content-Type: multipart/form-data
Campo do arquivo: arquivo
```

A resposta consolidada contém:

- `tipoFormulario`: modelo reconhecido;
- `versaoPipeline`: versão do fluxo utilizado;
- `status`: resultado geral;
- `alinhamento`: dados da correção do documento;
- `blocos`: campos dos Blocos I a IX;
- `validacoesCruzadas`: verificações de coerência;
- `resumo`: contadores de preenchimento e revisão;
- `processamento`: duração, provedor e modelo.

Cada campo pode retornar:

- `valor`: leitura considerada mais segura;
- `valorSugerido`: leitura que exige confirmação;
- `campoVazio`: indicação de ausência de conteúdo;
- `revisaoNecessaria`: necessidade de avaliação humana;
- `motivoRevisao`: justificativa;
- `confianca`: confiança quando disponível;
- `metodo`: técnica usada na leitura.

O contrato completo está em [`docs/CONTRATO_INTEGRACAO.md`](docs/CONTRATO_INTEGRACAO.md).

## Rotas de apoio

Além da rota principal, o projeto oferece:

- `POST /extrair/bloco-i` até `POST /extrair/bloco-ix`;
- `GET /configuracao/bloco-*/campos`;
- mapas e recortes em rotas iniciadas por `/teste`;
- rotas de preparação do conjunto de dígitos;
- rotas específicas de OCR, HTR e CNN para diagnóstico.

Consulte o Swagger para a lista completa e os parâmetros exigidos.

## Testes automatizados

Execute:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

Os testes cobrem, entre outros pontos:

- seleção do provedor multimodal;
- campos numéricos;
- marcações;
- aplicabilidade dos blocos;
- estrutura do pipeline completo.

## Scripts de avaliação e treinamento

### Validação do Bloco I

```powershell
python scripts\validar_bloco_i.py --diretorio-pdfs "C:\caminho\das\fichas"
```

Os resultados são gravados na pasta `relatorios`.

### Treinamento do classificador de dígitos

```powershell
python scripts\treinar_digitos_formulario.py
```

Os arquivos de amostras e o manifesto são dados experimentais locais e não são enviados ao Git. As fichas reservadas à validação não devem ser utilizadas no treinamento.

Mais informações estão em:

- [`docs/PLANO_VALIDACAO_TCC.md`](docs/PLANO_VALIDACAO_TCC.md);
- [`docs/STATUS_E_PROXIMOS_PASSOS.md`](docs/STATUS_E_PROXIMOS_PASSOS.md).

## Ordem para executar o sistema completo

Abra três terminais e inicie:

1. este serviço OCR na porta `8001`;
2. o backend na porta `8080`;
3. o frontend na porta informada pelo Vite, normalmente `5173`.

## Problemas comuns

### `ModuleNotFoundError`

O ambiente virtual pode não estar ativo ou as dependências podem estar incompletas:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### O processo mostra `KeyboardInterrupt`

Isso normalmente significa que `Ctrl + C` foi pressionado durante o carregamento. Inicie novamente sem `--reload` e aguarde a mensagem `Application startup complete`.

### O endpoint `/health` informa erro no Tesseract

Confirme se o executável está em `C:\Program Files\Tesseract-OCR\tesseract.exe` e se o idioma `por` foi instalado.

### O Gemini retorna erro 503

O provedor está temporariamente indisponível. A aplicação tenta os modelos configurados em `GEMINI_FALLBACK_MODELS`; se todos falharem e `EPINOTIFY_IA_FALLBACK_LOCAL=true`, utiliza o OCR local. O documento pode ser reprocessado posteriormente.

### O resultado parece ter vindo do OCR antigo

Confira `processamento.provedor` na resposta. Verifique também se o `.env` contém `EPINOTIFY_EXTRACAO_MODE=ia` e reinicie a API após alterar o arquivo.

### A primeira execução demora

O carregamento inicial dos modelos locais e das bibliotecas de aprendizado de máquina pode levar algum tempo. O processamento completo também varia conforme CPU, conexão e provedor.

### O backend não consegue acessar a API

Abra `http://127.0.0.1:8001/health`. Se funcionar, confirme que o backend usa `OCR_BASE_URL=http://127.0.0.1:8001`.

## Privacidade, custos e limitações

- não versione o arquivo `.env`;
- não inclua chaves de API em código, prints, commits ou relatórios;
- utilize somente fichas fictícias no protótipo;
- Gemini e OpenAI são serviços externos, sujeitos a termos, cotas, disponibilidade e possível cobrança;
- o modo multimodal foi utilizado para tornar o protótipo funcional, mas não substitui os controles necessários para uma implantação institucional;
- a proposta de evolução inclui treinamento do OCR local com base autorizada e governança adequada;
- nenhuma leitura deve ser considerada definitiva sem conferência humana;
- para produção são necessários autenticação, autorização, criptografia, auditoria, retenção e descarte seguro.

## Repositórios relacionados

- [EpiNotify — Backend](https://github.com/marceloteclas/Epinotify--Beckend--TCC)
- [EpiNotify — Frontend](https://github.com/marceloteclas/Epinotify--Frontend--TCC)

## Contexto acadêmico

Este serviço demonstra e compara abordagens de OCR local e inteligência artificial multimodal na extração de informações de uma Declaração de Óbito. Os resultados da avaliação são experimentais e não podem ser generalizados para todos os formulários ou estilos de escrita.
