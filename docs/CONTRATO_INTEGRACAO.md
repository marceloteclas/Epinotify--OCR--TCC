# Contrato de integração do EpiNotify OCR

## Objetivo

A API de OCR não grava diretamente os dados epidemiológicos definitivos. Ela
produz valores automáticos, sugestões e alertas. O backend da aplicação deve
armazenar o resultado bruto e somente promover uma sugestão a dado definitivo
depois da confirmação de uma pessoa responsável.

## Rota principal

`POST /extrair/declaracao-obito`

A requisição usa `multipart/form-data`, com o PDF ou a imagem no parâmetro
`arquivo`. A resposta possui cinco partes principais:

- `status`: `concluido_automaticamente`, `aguardando_revisao` ou
  `processado_com_erros`;
- `alinhamento`: qualidade, tipo da DO e tamanho canônico;
- `blocos`: resultados dos Blocos I a IX;
- `validacoesCruzadas`: incoerências encontradas entre campos e blocos;
- `resumo`: contadores usados pelo backend e pela interface de revisão.

Cada campo pode conter:

- `valor`: resultado suficientemente seguro para aceitação automática;
- `valorSugerido`: leitura auxiliar que precisa ser confirmada;
- `campoVazio`: ausência provável de preenchimento;
- `revisaoNecessaria` e `motivoRevisao`: decisão e justificativa;
- `confianca` e `metodo`: rastreabilidade da leitura.

## Fluxo recomendado no backend

1. Receber o documento e criar um identificador de processamento.
2. Guardar o arquivo em área protegida e registrar seu hash.
3. Chamar a rota de extração em uma tarefa de segundo plano.
4. Guardar o JSON bruto sem substituir seu conteúdo.
5. Criar uma cópia editável para revisão humana.
6. Registrar usuário, data e valores alterados na confirmação.
7. Somente então enviar os dados confirmados ao restante do EpiNotify.

Na máquina atual, sem GPU, a extração completa pode levar cerca de um a três
minutos; a execução observada desta ficha durou 135,661 segundos. Por isso, a
integração deve apresentar o estado `processando` e não
manter a tela bloqueada esperando uma resposta visual imediata.

## Fluxo recomendado no frontend

O frontend deve apresentar cada campo com um dos estados:

- verde: valor automático;
- amarelo: sugestão a confirmar;
- cinza: vazio ou não aplicável;
- vermelho: erro ou inconsistência.

Também deve exibir o recorte original ao lado do valor, permitir correção e
exigir confirmação dos alertas de `validacoesCruzadas`. O usuário nunca deve
interpretar `valorSugerido` como informação já validada.

## Segurança e privacidade

Uma DO contém dados pessoais e dados de saúde. O ambiente definitivo deve ter
autenticação, autorização por perfil, criptografia, trilha de auditoria,
retenção definida e descarte seguro. Documentos reais usados no TCC devem ser
anonimizados e autorizados conforme as regras institucionais e a LGPD.
