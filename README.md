# Engenharia de Prompt para a Geração Automatizada de Questões Assistida por LLMs

Repositório do Trabalho de Conclusão de Curso. Reúne os códigos, os prompts, as questões geradas, as avaliações dos especialistas e as análises usadas para produzir os resultados do trabalho.

| | |
|---|---|
| **Autor** | `Felipe Bertulino da Silva` |
| **Orientador(a)** | `Anderson Pinheiro Cavalcanti` |
| **Curso / Instituição** | `Engenharia da Computação - UFRPE` |
| **Ano** | 2026 | 

## Sobre o trabalho

O TCC investiga como diferentes estratégias de engenharia de prompt influenciam a qualidade de questões avaliativas de programação geradas por grandes modelos de linguagem (LLMs). As questões são geradas com *Retrieval-Augmented Generation* (RAG), usando como única fonte de evidência o material didático da disciplina de Programação 2 (Java). Depois, especialistas avaliam a qualidade das questões.

Foram comparados três LLMs:

| Modelo | Execução |
|---|---|
| LLaMA 3.1 8B | local, via Ollama |
| Gemini 2.5 Pro | API Google GenAI |
| GPT-4o | API OpenAI |

Todos usaram temperatura 0,1 e os mesmos prompts. As diferenças entre os resultados vêm, portanto, do modelo, da persona e do formato.

## Metodologia

O trabalho foi dividido em quatro etapas. Cada uma tem uma pasta própria no repositório, com o código e os resultados que ele produziu.

### 1. Base de conhecimento (`01_embeddings/`)

Os slides das aulas foram convertidos em texto, divididos em *chunks* de até 300 palavras e transformados em vetores pelo modelo de embedding `intfloat/multilingual-e5-large`. Os vetores foram armazenados no ChromaDB com similaridade por cosseno. As aulas 10 (Classes e Objetos) e 11 (Prática 04) de Programação 2 foram a base da geração final. A aula 3 serviu para os testes iniciais.

### 2. Geração das questões (`02_geracao/`)

Para cada questão, o sistema recupera os 5 *chunks* mais relevantes da aula e monta o prompt com três componentes independentes:

**Persona**, que define a voz e a postura de quem avalia:

| Persona | Perfil |
|---|---|
| `academico_rigoroso` | professor universitário sênior, foco em profundidade técnica |
| `banca_concurso` | especialista CESPE/CEBRASPE e FCC, foco em precisão e formalidade |
| `pedagogico_reflexivo` | designer instrucional, foco em pensamento crítico aplicado |

**Formato**, cada um associado a uma técnica de engenharia de prompt:

| Formato | Técnica | Estrutura |
|---|---|---|
| `multipla_escolha_codigo` | Exemplar-Guided | código no enunciado e 5 alternativas (A–E) |
| `assercao_razao` | Template-Based | assertivas I e II com as 5 alternativas fixas do padrão CESPE |
| `discursiva_rubrica` | Few-Shot Situacional | cenário-problema, pontos obrigatórios e rubrica de correção |

**Nível cognitivo** da Taxonomia de Bloom: Lembrar, Compreender, Aplicar e Analisar.

A geração em lote (`generate_questions.py`) distribuiu modelos, personas, formatos e níveis de Bloom de forma balanceada: 25 questões por aula, 50 no total. Desse total, **45 questões** foram geradas com saída válida e formaram o banco avaliado:

| | LLaMA | Gemini | GPT |
|---|---|---|---|
| Questões válidas | 13 | 16 | 16 |

Os prompts completos estão em `02_geracao/prompts/prompts.json`.

### 3. Avaliação por especialistas (`03_avaliacao/`)

As 45 questões foram avaliadas de forma independente por dois especialistas, em uma aplicação web desenvolvida com Streamlit, com as respostas armazenadas em um banco PostgreSQL hospedado no Amazon RDS (AWS). Cada questão recebeu uma das notas Adequado, Parcial ou Inadequado em quatro critérios:

1. Correção técnica e gabarito
2. Clareza do enunciado
3. Qualidade das alternativas
4. Adequação pedagógica

Além das notas, cada avaliador deu uma decisão final (Aprovar ou Rejeitar) e, se quisesse, um comentário livre. O critério "alinhamento ao material" fazia parte da proposta inicial, mas foi retirado durante o projeto.

### 4. Análise dos resultados (`04_analise/`)

Os resultados foram analisados quanto a:

- distribuição de aprovação por modelo e por persona;
- adequação por critério;
- concordância entre avaliadores pelo coeficiente Kappa de Cohen, interpretado na escala de Landis & Koch (1977);
- taxa de divergência entre avaliadores por modelo.

Tudo foi consolidado no relatório `quality_report.pdf`.

## Principais resultados

- **Aprovação por modelo:** Gemini teve a maior taxa (81,2%). GPT ficou com 46,9% e LLaMA com 46,2%.
- **Persona:** `banca_concurso` teve a maior proporção de notas "Adequado", com 68,1% de todas as notas dos critérios.
- **Qualidade geral:** só 4 das 45 questões (8,9%) receberam "Adequado" dos dois avaliadores em todos os critérios. Em 24 delas (53,3%), ao menos um avaliador marcou "Inadequado" em algum critério.
- **Concordância entre avaliadores:** na decisão final, a concordância foi leve (κ = 0,14; 57,8% de concordância bruta). Entre os critérios, "adequação pedagógica" teve a maior concordância (κ = 0,33, razoável) e "clareza do enunciado" a menor (κ = 0,17, leve).
- **Divergência por modelo:** os avaliadores discordaram mais nas questões do LLaMA (40,4% dos pares questão-critério) e menos nas do GPT (32,8%).

## Organização do repositório

```
01_embeddings/        indexação dos slides no ChromaDB
02_geracao/           geradores por LLM, geração em lote e prompts
  resultados/         banco com as 45 questões geradas
03_avaliacao/         aplicação de avaliação usada pelos especialistas
  data/               banco de questões apresentado aos avaliadores
  resultados/         exportação das avaliações
04_analise/           script de análise estatística
  resultados/         gráficos e resumo por modelo
```

O material didático das aulas e os artigos consultados ficam em `materiais/`, que não é versionada.

## Anonimização dos dados

Para preservar a privacidade dos avaliadores e a segurança da infraestrutura, alguns dados deste repositório não correspondem aos reais:

- **E-mails dos avaliadores:** os e-mails em `03_avaliacao/resultados/avaliacoes.csv` são fictícios e servem só para distinguir os avaliadores. As notas, decisões e comentários são os registrados de fato.
- **Banco de dados:** o `03_avaliacao/docker-compose.yml` sobe um PostgreSQL local com credenciais genéricas. Na coleta real das avaliações, a aplicação usou um banco PostgreSQL no Amazon RDS (AWS), cujas credenciais e endereço não estão no repositório.

## Referências consultadas

- *Geração Automática de Questões de Programação Usando LLM: Um Relato de Experiência*
- *Geração de questões de programação baseada em templates e IA generativa*
- BEM, R. A.; KONZEN, A. A. *Um Estudo Acerca do Uso de IA Generativa no Apoio à Aprendizagem de Programação*. TCC, PUCRS, 2024.
- JIMENEZ, C. E. et al. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR, 2024.
