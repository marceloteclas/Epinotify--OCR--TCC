# Plano de validação para o TCC

## Questão avaliada

O protótipo consegue alinhar diferentes digitalizações da Declaração de Óbito,
segmentar seus nove blocos e auxiliar a transcrição, indicando com segurança os
campos que exigem revisão humana?

O objetivo não é demonstrar 100% de leitura manuscrita. O resultado defensável
é um sistema híbrido, rastreável e com revisão humana, capaz de reduzir o
trabalho de digitação sem aceitar silenciosamente uma leitura insegura.

## Conjunto de documentos

Separar os documentos por pessoa que escreveu, e não apenas por imagem. Uma
mesma caligrafia não deve aparecer simultaneamente no ajuste e na avaliação
final. Para uma avaliação mínima:

- usar pelo menos 15 a 30 fichas preenchidas;
- incluir de 5 a 10 caligrafias diferentes;
- variar caneta azul/preta, scanner e enquadramento;
- incluir campos vazios, blocos não aplicáveis e marcações em caixas;
- manter as DOs 1, 2 e 3 atuais como regressão, sem usá-las no treinamento.

Se não houver autorização para usar documentos reais, usar formulários
sintéticos preenchidos por voluntários e declarar essa limitação no trabalho.

## Métricas

Medir separadamente por tipo de campo:

- alinhamento: percentual de páginas alinhadas e campos inteiros no recorte;
- caixas: acurácia, falsos positivos e falsos negativos;
- números: acurácia por dígito e por campo completo;
- texto: taxa de erro por caractere e por palavra;
- municípios/UF/códigos: acerto após validação com listas oficiais;
- segurança: quantos erros foram aceitos automaticamente;
- revisão: proporção de campos enviados para conferência;
- desempenho: tempo total por documento em CPU e memória utilizada.

A métrica prioritária é `falsos automáticos`: um valor errado não deve ser
classificado como seguro. É aceitável encaminhar mais campos à revisão durante
o protótipo.

## Procedimento

1. Criar um gabarito manual para cada ficha.
2. Congelar a versão do código e do modelo antes do teste final.
3. Processar as fichas sem alterar coordenadas durante a avaliação.
4. Comparar valor, sugestão, vazio e necessidade de revisão com o gabarito.
5. Gerar tabelas por bloco e por tipo de campo.
6. Registrar exemplos de acerto, erro e limitação no capítulo de resultados.
7. Executar novamente a regressão sempre que houver mudança no pipeline.

O avaliador reproduzível pode ser executado assim:

```powershell
python scripts\avaliar_pipeline_completo.py `
  --gabarito data\gabarito_avaliacao.json
```

Use `data/gabarito_avaliacao.exemplo.json` como estrutura inicial. Os
relatórios JSON e Markdown serão gravados em `relatorios`.

## Critério de conclusão do protótipo

O protótipo está suficiente para defesa quando:

- os nove blocos são localizados nas versões suportadas da DO;
- nenhuma ficha de avaliação provoca falha total da API;
- os campos incertos são marcados para revisão;
- não há erro conhecido aceito automaticamente no conjunto final;
- backend e frontend conseguem consumir o contrato único;
- resultados, limitações e ambiente de teste estão documentados.

Esses critérios demonstram viabilidade técnica. Eles não caracterizam o
sistema como dispositivo validado para uso em produção epidemiológica.
