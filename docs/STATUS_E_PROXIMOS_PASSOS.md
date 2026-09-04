# Estado do projeto e próximos passos

## Concluído

- conversão de PDF/imagem e alinhamento para tamanho canônico;
- suporte estrutural às versões oficial e epidemiológica testadas;
- mapeamento visual dos Blocos I a IX;
- leitores protegidos por tipo de campo;
- regras de campo vazio, não aplicável, sugestão e revisão;
- extração individual de cada bloco;
- rota única `POST /extrair/declaracao-obito` com um único alinhamento;
- isolamento de falhas: um bloco com erro não interrompe os demais;
- resumo global e primeiras validações cruzadas;
- teste integral nas DOs 1, 2 e 3, com 9 blocos e 91 campos processados.

## Ordem de execução restante

1. Integrar a rota única ao backend com processamento em segundo plano.
2. Criar a tela de revisão no frontend com recorte, sugestão e confirmação.
3. Montar o conjunto de avaliação independente e seus gabaritos.
4. Executar métricas por campo, bloco e tipo de conteúdo.
5. Corrigir somente erros reproduzíveis que afetem o conjunto de avaliação.
6. Congelar a versão demonstrada no TCC.
7. Escrever metodologia, resultados, discussão, limitações e conclusão.
8. Preparar demonstração com uma ficha conhecida e uma ficha não vista.

## Escopo recomendado para a defesa

Apresentar o sistema como protótipo de apoio à digitalização com revisão
humana. O diferencial demonstrado é a combinação de alinhamento, segmentação,
reconhecedores específicos, validação de domínio e rastreabilidade, e não a
substituição integral do profissional responsável pela conferência.
