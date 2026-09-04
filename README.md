# Epinotify--OCR--TCC

## Extração completa da Declaração de Óbito

### Modo multimodal

O endpoint completo também pode usar uma IA multimodal para interpretar o PDF
e devolver os mesmos Blocos I a IX. Os resultados são sempre sugestões para
conferência humana; campos sem evidência devem permanecer vazios. O pipeline
local continua disponível e pode ser usado automaticamente como contingência.

1. Instale as dependências com `pip install -r requirements-multimodal.txt`.
2. Copie `.env.example` para `.env`.
3. Para usar gratuitamente o Gemini, mantenha
   `EPINOTIFY_IA_PROVIDER=gemini` e preencha `GEMINI_API_KEY`.
4. Para trocar para a OpenAI, use `EPINOTIFY_IA_PROVIDER=openai` e preencha
   `OPENAI_API_KEY`. Nenhum código, endpoint ou contrato precisa ser alterado.
5. Mantenha o `.env` fora do Git, use `EPINOTIFY_EXTRACAO_MODE=ia` e reinicie
   a API.

Para retornar ao OCR tradicional, use `EPINOTIFY_EXTRACAO_MODE=local`. Para
impedir o fallback quando a API externa falhar, defina
`EPINOTIFY_IA_FALLBACK_LOCAL=false`.

Gemini é o provedor padrão. A OpenAI nunca é acionada automaticamente quando
`EPINOTIFY_IA_PROVIDER=gemini`, evitando cobrança acidental. O resultado inclui
`processamento.provedor` e `processamento.modelo` para registrar no relatório
qual serviço realizou cada extração.

Para melhorar datas, códigos manuscritos pequenos, marcações e o posicionamento
das causas, o modo multimodal utiliza resolução visual alta
(`GEMINI_MEDIA_RESOLUTION=high`) e, por padrão, uma segunda leitura de recortes ampliados
(`EPINOTIFY_IA_REFINAR_NUMERICOS=true`). Essa leitura especializada abrange
datas, hora, CNS, CEP, CNES, CRM, números, contato médico e dados numéricos do
cartório, além de caixas de seleção críticas e das regiões da linha D e Parte II.
Uma caixa sem marca confirmada pelo recorte permanece vazia. Duas leituras
numéricas válidas e divergentes são mantidas para revisão, sem substituição
silenciosa. Os valores passam por validação de formato e coerência antes de
substituírem a leitura da página inteira. Se o refinamento falhar, a extração global é preservada e a falha aparece em
`processamento.refinamentoNumerico`, sem interromper o documento.

Quando o modelo principal estiver temporariamente indisponível, a lista
`GEMINI_FALLBACK_MODELS` permite tentar outro modelo Gemini. Esse mecanismo não
troca para OpenAI e, portanto, não cria cobrança em outro provedor.

A rota principal do protótipo é:

`POST /extrair/declaracao-obito`

Ela alinha o documento uma única vez, executa os Blocos I a IX e devolve um
JSON consolidado com resultados, sugestões, campos vazios, alertas de revisão,
validações cruzadas e resumo global. Uma falha isolada fica registrada no bloco
correspondente sem interromper a extração dos demais.

As rotas `POST /extrair/bloco-i` até `POST /extrair/bloco-ix` continuam
disponíveis para diagnóstico. O contrato de integração está em
`docs/CONTRATO_INTEGRACAO.md`, e o procedimento de avaliação do TCC está em
`docs/PLANO_VALIDACAO_TCC.md`.

# Validação de regressão do Bloco I

As três fichas sintéticas de referência podem ser comparadas com o resultado
da extração completa por meio do comando:

```powershell
python scripts\validar_bloco_i.py
```

Por padrão, o validador procura `DO- Teste 1.pdf`, `DO- Teste 2.pdf` e
`DO- Teste 3.pdf` na pasta `Downloads`. Outro diretório pode ser informado:

```powershell
python scripts\validar_bloco_i.py --diretorio-pdfs "C:\caminho\das\fichas"
```

Os resultados são gravados em `relatorios\validacao_bloco_i.json` e
`relatorios\validacao_bloco_i.md`. O Bloco I somente é aprovado quando não
há erros de execução, não há valores incorretos aceitos automaticamente e a
taxa total de acerto é de pelo menos 90%.

## Adaptação do classificador de dígitos

As três fichas `DO- Teste 1/2/3` são reservadas exclusivamente para validação
e a API impede que elas sejam adicionadas ao treinamento.

Para cada nova ficha preenchida por outra pessoa:

1. Abra `POST /teste/dataset/digitos`, informe os valores verdadeiros dos
   campos preenchidos e confira visualmente cada célula e seu rótulo.
   Se alguma célula estiver cortada, informe-a em `ignorar_posicoes` usando,
   por exemplo, `cartaoSus:7,cartaoSus:9` e gere a prévia novamente.
2. Se a separação estiver correta, repita os mesmos dados em
   `POST /dataset/digitos/adicionar`, inclusive as posições ignoradas.
3. Consulte `GET /dataset/digitos/resumo`. O treino inicial é liberado com
   pelo menos três documentos e cinco exemplos de cada algarismo.

Quando o dataset estiver pronto, execute:

```powershell
python scripts\treinar_digitos_formulario.py
```

O treino separa documentos inteiros para o teste. O modelo adaptado somente
é ativado se atingir a acurácia mínima nesse documento não visto. Depois,
reinicie a API e execute novamente `python scripts\validar_bloco_i.py`.

## Bloco II - Residência

O Bloco II usa a mesma página alinhada e a mesma grade interna nas versões
oficial e epidemiológica da DO. Ele possui nove campos mapeados.

Rotas de conferência:

- `GET /configuracao/bloco-ii/campos`: catálogo, tipo de conteúdo e método.
- `POST /teste/bloco-ii/mapeado`: mapa visual completo do Bloco II.
- `POST /teste/bloco-ii/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-ii/{campo}/resultado`: sugestão de um campo.
- `POST /extrair/bloco-ii`: extração inicial dos nove campos.

Na versão `bloco-ii-v2`, somente leituras que passam pelas proteções do campo
podem aparecer como sugestão. Textos livres permanecem como leitura bruta,
municípios exigem similaridade mínima de 0,75 e códigos municipais precisam
ter confiança mínima e existir na base do IBGE. Nenhum resultado preenchido
é armazenado automaticamente antes da revisão humana.

## Bloco III - Ocorrência

O Bloco III compartilha a mesma grade interna entre as versões oficial e
epidemiológica da DO. Nesta etapa inicial, seus doze campos estão catalogados
e disponíveis para conferência visual antes da implementação dos leitores.

- `GET /configuracao/bloco-iii/campos`: catálogo, conteúdo e método planejado.
- `POST /teste/bloco-iii/mapeado`: mapa visual completo do Bloco III.
- `POST /teste/bloco-iii/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-iii/{campo}/resultado`: resultado protegido de
  um campo.
- `POST /extrair/bloco-iii`: extração integrada dos doze campos.

Na versão `bloco-iii-v2`, marcações com confiança suficiente podem ser
confirmadas automaticamente. Textos livres permanecem como leitura bruta;
CEP, CNES e código IBGE usam limites de confiança; campos vazios não são
enviados para reconhecimento. Município e UF também são conferidos em
conjunto usando a base do IBGE.

## Bloco IV - Fetal ou menor de 1 ano

O Bloco IV possui doze dados mapeados, correspondentes aos campos 27 a 36
da DO. Como esse bloco só deve ser preenchido em óbitos fetais ou de menores
de 1 ano, a extração começa por uma verificação de aplicabilidade.

- `GET /configuracao/bloco-iv/campos`: catálogo e métodos planejados.
- `POST /teste/bloco-iv/mapeado`: mapa visual completo do Bloco IV.
- `POST /teste/bloco-iv/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-iv/{campo}/resultado`: resultado protegido de
  um campo.
- `POST /extrair/bloco-iv`: verificação condicional e extração integrada.

Na versão `bloco-iv-v1`, um óbito fetal ativa o bloco diretamente. Para
óbitos não fetais, idade, datas e evidência real de preenchimento são
cruzadas para contemplar menores de 1 ano. Quando a pessoa é adulta e o
bloco está vazio, os doze campos retornam `naoAplicavel: true`, sem executar
OCR e sem criar revisões ou sugestões falsas. Enquanto não houver fichas de
teste específicas para esse bloco, toda leitura de um campo aplicável fica
protegida por revisão humana.

## Bloco V - Condições e causas do óbito

O Bloco V possui dezoito recortes: três grupos de marcação, as quatro linhas
de causas da Parte I, a linha da Parte II e os respectivos campos de tempo e
CID. A grade é compartilhada pelas versões oficial e epidemiológica da DO.

- `GET /configuracao/bloco-v/campos`: catálogo e métodos planejados.
- `POST /teste/bloco-v/mapeado`: mapa visual completo do Bloco V.
- `POST /teste/bloco-v/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-v/{campo}/resultado`: resultado protegido de
  um campo.
- `POST /extrair/bloco-v`: extração integrada e causas estruturadas.

Na versão `bloco-v-v1`, os campos vazios são filtrados antes do HTR e nenhuma
causa, duração ou CID é confirmada automaticamente. Leituras existentes são
devolvidas apenas como sugestão para revisão humana. O campo sobre óbito de
mulher em idade fértil é marcado como não aplicável quando o sexo masculino
foi identificado no Bloco I; nos demais casos, a aplicabilidade permanece
explícita no resultado para conferência.

## Bloco VI - Médico

O Bloco VI possui sete campos mapeados: nome do médico, CRM, categoria do
médico atestante, município/UF do SVO ou IML, meio de contato, data do
atestado e assinatura.

- `GET /configuracao/bloco-vi/campos`: catálogo e métodos planejados.
- `POST /teste/bloco-vi/mapeado`: mapa visual completo do Bloco VI.
- `POST /teste/bloco-vi/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-vi/{campo}/resultado`: resultado protegido de
  um campo.
- `POST /extrair/bloco-vi`: extração integrada dos sete campos.

Na versão `bloco-vi-v1`, textos, CRM e data permanecem sob revisão humana.
O campo 43 informa presença de marcação sem confirmar automaticamente a
categoria quando a qualidade do escaneamento não permite separá-la com
segurança. A assinatura é tratada somente como presença de tinta: sua
autenticidade e a identidade do assinante não são verificadas pelo sistema.

## Bloco VII - Causas externas

O Bloco VII possui dez saídas estruturadas: quatro grupos de marcação,
descrição sumária do evento e cinco partes do endereço do acidente ou da
violência. A grade é compartilhada pelas versões oficial e epidemiológica.

- `GET /configuracao/bloco-vii/campos`: catálogo e métodos planejados.
- `POST /teste/bloco-vii/mapeado`: mapa visual completo do Bloco VII.
- `POST /teste/bloco-vii/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-vii/{campo}/resultado`: resultado protegido de
  um campo.
- `POST /extrair/bloco-vii`: aplicabilidade e extração integrada.

Na versão `bloco-vii-v1`, caixas só são confirmadas automaticamente quando
há tinta no centro de uma opção e separação suficiente em relação às demais.
Grades incompletas ou ambíguas ficam para revisão. Textos e componentes do
endereço nunca são confirmados automaticamente, e uma ficha sem evidência
de preenchimento retorna o bloco como não aplicável, sem criar dados falsos.

## Bloco VIII - Cartório

O Bloco VIII possui cinco saídas estruturadas: nome e código do cartório,
número do registro, data do registro e UF. Esse bloco é de preenchimento do
Oficial do Registro Civil e pode estar vazio nas vias ainda não registradas.

- `GET /configuracao/bloco-viii/campos`: catálogo e métodos planejados.
- `POST /teste/bloco-viii/mapeado`: mapa visual completo do Bloco VIII.
- `POST /teste/bloco-viii/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-viii/{campo}/resultado`: resultado protegido
  de um campo.
- `POST /extrair/bloco-viii`: aplicabilidade e extração integrada.

Na versão `bloco-viii-v1`, nenhum conteúdo é confirmado automaticamente.
Textos, códigos, data e UF podem gerar apenas sugestões para revisão. Quando
não há evidência de tinta nos cinco campos, a API retorna o bloco como não
preenchido sem criar dados falsos.

## Bloco IX - Localidade sem médico

O Bloco IX possui três saídas: Declarante, Testemunha A e Testemunha B. Ele
é utilizado quando o óbito ocorre em localidade sem médico e o preenchimento
fica a cargo do Cartório de Registro Civil com duas testemunhas.

- `GET /configuracao/bloco-ix/campos`: catálogo e métodos planejados.
- `POST /teste/bloco-ix/mapeado`: mapa visual completo do Bloco IX.
- `POST /teste/bloco-ix/campo/{campo}`: recorte visual individual.
- `POST /teste/extracao/bloco-ix/{campo}/resultado`: resultado protegido de
  um campo.
- `POST /extrair/bloco-ix`: aplicabilidade, completude e extração integrada.

Na versão `bloco-ix-v1`, o Declarante é tratado apenas como presença de
identificação ou assinatura. Os nomes das testemunhas recebem leitura HTR
auxiliar, sempre com revisão. Se algum dos três campos estiver preenchido,
mas os demais estiverem ausentes, a API sinaliza o bloco como incompleto.
