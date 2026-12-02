
# Trabalho Prático: Otimização Multiobjetivo com Algoritmos Genéticos (NSGA-II)

## 🚚 Tema 03: Logística: Carregamento Eficiente de Cargas em Caminhão

### 1. Contexto do Cenário de Aplicação

- Um operador logístico de e-commerce precisa selecionar quais lotes de mercadorias serão carregados em um caminhão de entregas intermunicipal. Estão disponíveis 20 lotes de produtos, cada um com um valor faturado total em reais e um volume físico ocupado em metros cúbicos. Deseja-se maximizar o faturamento do transporte enquanto se minimiza o volume ocupado para economizar espaço e combustível.

### 2. Estrutura do Arquivo de Entrada (dados_tema_03.csv)

- O arquivo fornecido para este tema contém 20 linhas de dados organizadas nas seguintes colunas:

| Coluna 1 | Coluna 2 | Coluna 3 ($A_i$) |	Coluna 4 ($B_i$) |
|----------|----------|------------------|------------------|
| Lote_ID | Descricao_Carga | Valor_Faturado_RS (A_i) | Volume_Ocupado_m3 (B_i) |

### 3. Definição Matemática dos Objetivos

| MAXIMIZAR ↑ |  MINIMIZAR ↓ | 
|-|-|
| Objetivo 1 ($f_1$): Valor Total Faturado (R$) | Objetivo 2 ($f_2$): Volume Total Ocupado (m³) |
| Fórmula: f_1(x) = sum(x_i * A_i) | Fórmula: f_2(x) = sum(x_i * B_i)  |
| Somatório do valor monetário dos lotes carregados no veículo. | Somatório do volume físico consumido pelos lotes selecionados.  |

### 4. Expectativa para a Análise da Fronteira de Pareto

- Desafio de Tomada de Decisão: Analise a Fronteira de Pareto identificando o carregamento de alta densidade de valor versus o carregamento ultra-compacto, recomendando a combinação mais rentável por m³. 

---

### Instalar dependências
`$ pip install -r requirements.txt`

### Rodar algoritimo
`$ python main.py`
