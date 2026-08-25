# Validação do Bloco I - Identificação

- Situação: **NÃO APROVADO**
- Pipeline: `bloco-i-v6`
- Verificações aceitas: 23 de 45
- Taxa de acerto: 51.1%
- Falsos automáticos: 0
- Erros de execução: 0

Um falso automático ocorre quando o sistema entrega um valor incorreto sem solicitar revisão humana.

## Resultado por campo

| Campo | Acertos | Total | Taxa | Falsos automáticos |
|---|---:|---:|---:|---:|
| tipoObito | 3 | 3 | 100.0% | 0 |
| dataObito | 3 | 3 | 100.0% | 0 |
| horaObito | 2 | 3 | 66.7% | 0 |
| cartaoSus | 0 | 3 | 0.0% | 0 |
| naturalidade | 0 | 3 | 0.0% | 0 |
| nomeFalecido | 0 | 3 | 0.0% | 0 |
| nomePai | 1 | 3 | 33.3% | 0 |
| nomeMae | 0 | 3 | 0.0% | 0 |
| dataNascimento | 0 | 3 | 0.0% | 0 |
| idade | 1 | 3 | 33.3% | 0 |
| sexo | 3 | 3 | 100.0% | 0 |
| racaCor | 3 | 3 | 100.0% | 0 |
| situacaoConjugal | 3 | 3 | 100.0% | 0 |
| escolaridade | 3 | 3 | 100.0% | 0 |
| ocupacaoHabitual | 1 | 3 | 33.3% | 0 |

## Comparação detalhada

| Documento | Campo | Esperado | Observado | Status | Revisão |
|---|---|---|---|---|---|
| do_teste_1 | tipoObito | não fetal | não fetal | correto | não |
| do_teste_1 | dataObito | 21/08/2026 | 21/08/2026 | correto | não |
| do_teste_1 | horaObito | 15:27 | 15:27 | correto | sim |
| do_teste_1 | cartaoSus | 700821385000000 | 700821585020000 | divergente | sim |
| do_teste_1 | naturalidade | Varzedo Bahia | Longdon , Edwin | divergente | sim |
| do_teste_1 | nomeFalecido | Laurentino Feliciano Cerqueira | return television (000-cards | divergente | sim |
| do_teste_1 | nomePai | Jederson Cerqueira Lopes | JEDERSON CORQUERA LOPES | aproximado | sim |
| do_teste_1 | nomeMae | Pancrácia Feliciana Lopes Santos | Pancrack ( TEU.CINNA-UPED DANIOS | divergente | sim |
| do_teste_1 | dataNascimento | 28/02/1958 | - | não reconhecido | sim |
| do_teste_1 | idade | 68 | 68 | correto | sim |
| do_teste_1 | sexo | masculino | masculino | correto | não |
| do_teste_1 | racaCor | parda | parda | correto | não |
| do_teste_1 | situacaoConjugal | casado | casado | correto | não |
| do_teste_1 | escolaridade | sem escolaridade | sem escolaridade | correto | não |
| do_teste_1 | ocupacaoHabitual | texto=Lavrador; codigoCboPreenchido=227021 | texto=Lavrador; codigoCboPreenchido=227021 | correto | sim |
| do_teste_2 | tipoObito | não fetal | não fetal | correto | sim |
| do_teste_2 | dataObito | 23/08/2013 | 23/08/2013 | correto | não |
| do_teste_2 | horaObito | 15:00 | 23:00 | divergente | sim |
| do_teste_2 | cartaoSus | 790021120311102 | 780023270313102 | divergente | sim |
| do_teste_2 | naturalidade | Várzea | 2006 07 | divergente | sim |
| do_teste_2 | nomeFalecido | Maria Joana Santos | Annihilate Secretary - - 2000 | divergente | sim |
| do_teste_2 | nomePai | Sebastião José Santos | systemantists from America | divergente | sim |
| do_teste_2 | nomeMae | Maria Lúcia Santos | "I.S RES. " RECREECOR - The Rue-to Bruzel | divergente | sim |
| do_teste_2 | dataNascimento | 20/05/1983 | 30/05/1963 | divergente | sim |
| do_teste_2 | idade | 43 | 73 | divergente | sim |
| do_teste_2 | sexo | feminino | feminino | correto | não |
| do_teste_2 | racaCor | branca | branca | correto | não |
| do_teste_2 | situacaoConjugal | solteiro | solteiro | correto | não |
| do_teste_2 | escolaridade | superior incompleto | superior incompleto | correto | não |
| do_teste_2 | ocupacaoHabitual | texto=Desempregada; codigoCboPreenchido=- | texto=Alfeloeiro; codigoCboPreenchido=- | divergente | sim |
| do_teste_3 | tipoObito | não fetal | não fetal | correto | não |
| do_teste_3 | dataObito | 04/02/2019 | 04/02/2019 | correto | não |
| do_teste_3 | horaObito | 17h | 17h | correto | não |
| do_teste_3 | cartaoSus | 112017744221001 | 112017744221004 | divergente | sim |
| do_teste_3 | naturalidade | Valença BA | # it . It's | divergente | sim |
| do_teste_3 | nomeFalecido | Antônio José da Silva | a member of the British Parliament of Australia | divergente | sim |
| do_teste_3 | nomePai | Fernando J | to transformative COVID 19 | divergente | sim |
| do_teste_3 | nomeMae | Maria Aparecida Silva | A BOXO # I'll Right Out - ... , " SECRET- " The Greensons are more | divergente | sim |
| do_teste_3 | dataNascimento | 03/01/1983 | - | não reconhecido | sim |
| do_teste_3 | idade | 43 | 17 | divergente | sim |
| do_teste_3 | sexo | masculino | masculino | correto | não |
| do_teste_3 | racaCor | preta | preta | correto | não |
| do_teste_3 | situacaoConjugal | solteiro | solteiro | correto | não |
| do_teste_3 | escolaridade | - | - | vazio-correto | sim |
| do_teste_3 | ocupacaoHabitual | texto=Lavrador; codigoCboPreenchido=- | texto=Curtidor de couro; codigoCboPreenchido=- | divergente | sim |
