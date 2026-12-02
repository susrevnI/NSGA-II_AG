"""
Tema 03 — Logística: Carregamento Eficiente de Cargas em Caminhão
Implementação didática do NSGA-II para seleção binária multiobjetivo.

Objetivos:
    1. Maximizar o valor faturado (R$).
    2. Minimizar o volume ocupado (m³).

Como executar:
    1. Instale as dependências: pip install pandas matplotlib
    2. Coloque este arquivo na mesma pasta de dados_tema_03.csv.
    3. Execute: python main.py

Observação:
    O enunciado não informa uma capacidade máxima para o caminhão.
    Portanto, nenhuma restrição de capacidade é aplicada.
"""

from pathlib import Path
import random
import math
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

ARQUIVO_CSV = Path(__file__).resolve().parent / "tema03_carga_caminhao.csv"

TAMANHO_POPULACAO = 80
NUM_GERACOES = 100
TAXA_CRUZAMENTO = 0.90
TAXA_MUTACAO_GENE = None  # None = 1 / número de itens
SEMENTE_RANDOMICA = 42    # Use None para resultados diferentes a cada execução

# Não foi definida capacidade máxima no enunciado.
# Por isso, o algoritmo não rejeita soluções por volume.
CAPACIDADE_MAX = math.inf

if SEMENTE_RANDOMICA is not None:
    random.seed(SEMENTE_RANDOMICA)


# ============================================================
# 2. CARREGAMENTO E VALIDAÇÃO DO CSV
# ============================================================

def carregar_dados(caminho):
    """Carrega o CSV e padroniza os nomes das colunas esperadas."""
    if not caminho.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {caminho}\n"
            "Coloque dados_tema_03.csv na mesma pasta deste programa."
        )

    dados = pd.read_csv(caminho)
    dados.columns = [col.strip() for col in dados.columns]

    # Nomes informados no enunciado.
    aliases = {
        "Lote_ID": ["Lote_ID", "ID", "Id", "lote_id"],
        "Descricao_Carga": [
            "Descricao_Carga", "Descrição_Carga", "Nome_Item",
            "Descricao", "Descrição", "descricao_carga"
        ],
        "Valor_Faturado_RS (A_i)": [
            "Valor_Faturado_RS (A_i)", "Valor_Faturado_RS",
            "Valor_Mercadoria_R$", "Valor_Faturado_RS(A_i)"
        ],
        "Volume_Ocupado_m3 (B_i)": [
            "Volume_Ocupado_m3 (B_i)", "Volume_Ocupado_m3",
            "Volume_Ocupado_m3(B_i)"
        ],
    }

    renomear = {}
    for nome_padrao, opcoes in aliases.items():
        encontrado = next((opcao for opcao in opcoes if opcao in dados.columns), None)
        if encontrado is None:
            raise ValueError(
                f"Não foi encontrada a coluna correspondente a '{nome_padrao}'.\n"
                f"Colunas encontradas: {list(dados.columns)}"
            )
        renomear[encontrado] = nome_padrao

    dados = dados.rename(columns=renomear)

    if not 20 <= len(dados) <= 30:
        print(
            f"ATENÇÃO: o CSV possui {len(dados)} itens; "
            "o enunciado prevê entre 20 e 30."
        )

    dados["Valor_Faturado_RS (A_i)"] = pd.to_numeric(
        dados["Valor_Faturado_RS (A_i)"], errors="raise"
    )
    dados["Volume_Ocupado_m3 (B_i)"] = pd.to_numeric(
        dados["Volume_Ocupado_m3 (B_i)"], errors="raise"
    )

    if dados[["Valor_Faturado_RS (A_i)", "Volume_Ocupado_m3 (B_i)"]].isnull().any().any():
        raise ValueError("Há valores vazios nas colunas de valor ou volume.")

    if (dados["Volume_Ocupado_m3 (B_i)"] < 0).any():
        raise ValueError("O volume de um lote não pode ser negativo.")

    return dados.reset_index(drop=True)


df = carregar_dados(ARQUIVO_CSV)
NUM_ITENS = len(df)

if NUM_ITENS < 1:
    raise ValueError("O CSV não contém itens.")

TAXA_MUTACAO = (
    TAXA_MUTACAO_GENE
    if TAXA_MUTACAO_GENE is not None
    else 1.0 / NUM_ITENS
)


# ============================================================
# 3. REPRESENTAÇÃO E AVALIAÇÃO
# ============================================================

def criar_individuo(cromossomo=None):
    """Cria um indivíduo e calcula seus objetivos."""
    if cromossomo is None:
        cromossomo = [random.randint(0, 1) for _ in range(NUM_ITENS)]

    individuo = {"chrom": cromossomo[:]}
    individuo["fit"] = avaliar(individuo["chrom"])
    individuo["rank"] = None
    individuo["crowding"] = 0.0
    return individuo


def avaliar(cromossomo):
    """
    Retorna (volume, faturamento).

    O volume é minimizado e o faturamento é maximizado.
    A solução vazia é desconsiderada, pois não representa um
    carregamento e teria volume zero sem faturamento.
    """
    selecionados = [
        i for i, gene in enumerate(cromossomo) if gene == 1
    ]

    if not selecionados:
        return math.inf, 0.0

    volume = float(
        df.iloc[selecionados]["Volume_Ocupado_m3 (B_i)"].sum()
    )
    faturamento = float(
        df.iloc[selecionados]["Valor_Faturado_RS (A_i)"].sum()
    )

    # Mantido para permitir adicionar uma capacidade no futuro.
    if volume > CAPACIDADE_MAX:
        return math.inf, 0.0

    return volume, faturamento


def solucao_valida(individuo):
    return math.isfinite(individuo["fit"][0])


# ============================================================
# 4. DOMINÂNCIA DE PARETO
# ============================================================

def domina(a, b):
    """
    A domina B se A ocupa volume menor ou igual e fatura mais
    ou igual, sendo estritamente melhor em pelo menos um objetivo.
    """
    volume_a, faturamento_a = a["fit"]
    volume_b, faturamento_b = b["fit"]

    return (
        volume_a <= volume_b
        and faturamento_a >= faturamento_b
        and (
            volume_a < volume_b
            or faturamento_a > faturamento_b
        )
    )


# ============================================================
# 5. FAST NON-DOMINATED SORTING
# ============================================================

def ordenar_frentes(populacao):
    """
    Classifica a população em frentes de não dominância.
    A primeira frente (rank 0) contém as soluções não dominadas.
    """
    validos = [ind for ind in populacao if solucao_valida(ind)]
    invalidos = [ind for ind in populacao if not solucao_valida(ind)]

    dominados_por = {id(ind): [] for ind in validos}
    quantidade_dominadores = {id(ind): 0 for ind in validos}
    frentes = [[]]

    for p in validos:
        for q in validos:
            if p is q:
                continue
            if domina(p, q):
                dominados_por[id(p)].append(q)
            elif domina(q, p):
                quantidade_dominadores[id(p)] += 1

        if quantidade_dominadores[id(p)] == 0:
            p["rank"] = 0
            frentes[0].append(p)

    indice = 0
    while indice < len(frentes) and frentes[indice]:
        proxima = []

        for p in frentes[indice]:
            for q in dominados_por[id(p)]:
                quantidade_dominadores[id(q)] -= 1
                if quantidade_dominadores[id(q)] == 0:
                    q["rank"] = indice + 1
                    proxima.append(q)

        if proxima:
            frentes.append(proxima)
        indice += 1

    # Soluções inválidas ficam sempre depois das válidas.
    for ind in invalidos:
        ind["rank"] = len(frentes) + 1

    if invalidos:
        frentes.append(invalidos)

    return frentes


# ============================================================
# 6. CROWDING DISTANCE
# ============================================================

def calcular_crowding_distance(frente):
    """
    Calcula a distância de aglomeração para os dois objetivos.
    Valores maiores favorecem regiões menos densas da frente.
    """
    if not frente:
        return

    for individuo in frente:
        individuo["crowding"] = 0.0

    if len(frente) <= 2:
        for individuo in frente:
            individuo["crowding"] = math.inf
        return

    # Objetivo 1: minimizar volume.
    # Objetivo 2: maximizar faturamento.
    for indice_objetivo in (0, 1):
        ordenada = sorted(
            frente,
            key=lambda ind: ind["fit"][indice_objetivo]
        )

        minimo = ordenada[0]["fit"][indice_objetivo]
        maximo = ordenada[-1]["fit"][indice_objetivo]
        amplitude = maximo - minimo

        # Os extremos recebem distância infinita para preservação.
        ordenada[0]["crowding"] = math.inf
        ordenada[-1]["crowding"] = math.inf

        if amplitude == 0:
            continue

        for i in range(1, len(ordenada) - 1):
            atual = ordenada[i]
            if math.isinf(atual["crowding"]):
                continue

            anterior = ordenada[i - 1]["fit"][indice_objetivo]
            seguinte = ordenada[i + 1]["fit"][indice_objetivo]
            atual["crowding"] += (seguinte - anterior) / amplitude


# ============================================================
# 7. SELEÇÃO DOS PAIS POR TORNEIO
# ============================================================

def selecionar_pai(populacao):
    """Prefere menor rank e, em empate, maior crowding distance."""
    a, b = random.sample(populacao, 2)

    if a["rank"] < b["rank"]:
        return a
    if b["rank"] < a["rank"]:
        return b

    if a["crowding"] > b["crowding"]:
        return a
    if b["crowding"] > a["crowding"]:
        return b

    return random.choice([a, b])


# ============================================================
# 8. CRUZAMENTO E MUTAÇÃO
# ============================================================

def gerar_filho(pai1, pai2):
    """Aplica cruzamento de um ponto e mutação bit a bit."""
    cromossomo1 = pai1["chrom"]
    cromossomo2 = pai2["chrom"]

    if NUM_ITENS >= 2 and random.random() < TAXA_CRUZAMENTO:
        ponto = random.randint(1, NUM_ITENS - 1)
        cromossomo = cromossomo1[:ponto] + cromossomo2[ponto:]
    else:
        cromossomo = cromossomo1[:]

    for i in range(NUM_ITENS):
        if random.random() < TAXA_MUTACAO:
            cromossomo[i] = 1 - cromossomo[i]

    return criar_individuo(cromossomo)


# ============================================================
# 9. SELEÇÃO AMBIENTAL DA PRÓXIMA GERAÇÃO
# ============================================================

def selecionar_proxima_geracao(uniao, tamanho):
    """
    NSGA-II: preenche a nova população por frentes. Se a próxima
    frente não couber inteira, escolhe por crowding distance decrescente.
    """
    nova_populacao = []
    frentes = ordenar_frentes(uniao)

    for frente in frentes:
        if not frente:
            continue

        calcular_crowding_distance(frente)
        vagas = tamanho - len(nova_populacao)

        if vagas <= 0:
            break

        if len(frente) <= vagas:
            nova_populacao.extend(frente)
        else:
            frente_ordenada = sorted(
                frente,
                key=lambda ind: ind["crowding"],
                reverse=True
            )
            nova_populacao.extend(frente_ordenada[:vagas])
            break

    # Em condições normais a população será completada com válidos.
    # Esta proteção cobre casos degenerados, como todos os indivíduos inválidos.
    while len(nova_populacao) < tamanho:
        nova_populacao.append(criar_individuo())

    # Atualiza rank e crowding para a seleção de pais da próxima geração.
    frentes_novas = ordenar_frentes(nova_populacao)
    for frente in frentes_novas:
        calcular_crowding_distance(frente)

    return nova_populacao


# ============================================================
# 10. EXECUÇÃO DO NSGA-II
# ============================================================

def executar_nsga2():
    populacao = [
        criar_individuo()
        for _ in range(TAMANHO_POPULACAO)
    ]

    frentes = ordenar_frentes(populacao)
    for frente in frentes:
        calcular_crowding_distance(frente)

    for geracao in range(1, NUM_GERACOES + 1):
        filhos = []

        while len(filhos) < TAMANHO_POPULACAO:
            pai1 = selecionar_pai(populacao)
            pai2 = selecionar_pai(populacao)
            filhos.append(gerar_filho(pai1, pai2))

        populacao = selecionar_proxima_geracao(
            populacao + filhos,
            TAMANHO_POPULACAO
        )

        if geracao == 1 or geracao % 10 == 0 or geracao == NUM_GERACOES:
            frente_atual = [
                ind for ind in ordenar_frentes(populacao)[0]
                if solucao_valida(ind)
            ]
            print(
                f"Geração {geracao:3d}/{NUM_GERACOES}: "
                f"{len(frente_atual)} solução(ões) na primeira frente."
            )

    frente_final = ordenar_frentes(populacao)[0]
    frente_final = [ind for ind in frente_final if solucao_valida(ind)]

    # Remove soluções duplicadas pelo cromossomo.
    unicos = {}
    for individuo in frente_final:
        unicos[tuple(individuo["chrom"])] = individuo

    return list(unicos.values())


# ============================================================
# 11. ORGANIZAÇÃO DOS RESULTADOS
# ============================================================

def montar_resultados(pareto):
    resultados = []

    for individuo in pareto:
        indices = [
            i for i, gene in enumerate(individuo["chrom"]) if gene == 1
        ]

        ids = df.iloc[indices]["Lote_ID"].tolist()
        descricoes = df.iloc[indices]["Descricao_Carga"].astype(str).tolist()
        volume, faturamento = individuo["fit"]

        resultados.append({
            "IDs dos lotes": ", ".join(map(str, ids)),
            "Cargas selecionadas": ", ".join(descricoes),
            "Quantidade de lotes": len(indices),
            "Volume (m³)": volume,
            "Faturamento (R$)": faturamento,
            "Faturamento por m³ (R$/m³)": (
                faturamento / volume if volume > 0 else 0.0
            ),
        })

    resultados.sort(key=lambda linha: linha["Volume (m³)"])
    return pd.DataFrame(resultados)


# ============================================================
# 12. EXIBIÇÃO, ANÁLISE E GRÁFICO
# ============================================================

def apresentar_resultados(pareto):
    if not pareto:
        print("\nNenhuma solução válida foi encontrada.")
        return

    tabela = montar_resultados(pareto)

    pd.set_option("display.max_colwidth", 70)
    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", None)

    print("\n" + "=" * 80)
    print("FRONTEIRA DE PARETO — SOLUÇÕES NÃO DOMINADAS")
    print("=" * 80)
    print(tabela.to_string(index=False, formatters={
        "Volume (m³)": "{:.3f}".format,
        "Faturamento (R$)": "R$ {:.2f}".format,
        "Faturamento por m³ (R$/m³)": "R$ {:.2f}".format,
    }))

    # Alternativa compacta: menor volume entre as soluções encontradas.
    compacta = tabela.loc[tabela["Volume (m³)"].idxmin()]

    # Alternativa de maior densidade de faturamento.
    alta_densidade = tabela.loc[
        tabela["Faturamento por m³ (R$/m³)"].idxmax()
    ]

    # Alternativa de maior faturamento total.
    maior_faturamento = tabela.loc[tabela["Faturamento (R$)"].idxmax()]

    print("\n" + "=" * 80)
    print("ANÁLISE DOS TRADE-OFFS")
    print("=" * 80)

    print("\n1. Carregamento mais compacto encontrado:")
    imprimir_alternativa(compacta)

    print("\n2. Maior faturamento por metro cúbico:")
    imprimir_alternativa(alta_densidade)

    print("\n3. Maior faturamento total:")
    imprimir_alternativa(maior_faturamento)

    print(
        "\nInterpretação: essas alternativas podem ser diferentes. "
        "A maior densidade de faturamento privilegia o retorno por m³; "
        "o maior faturamento total privilegia a receita total; e a alternativa "
        "compacta privilegia ocupar menos espaço. A escolha depende da prioridade "
        "operacional, pois não existe necessariamente uma solução melhor em todos "
        "os objetivos."
    )

    # Exporta a tabela para análise e inclusão no relatório.
    

    # Criar pasta e subpastas sem erro se já existirem
    Path("output").mkdir(parents=True, exist_ok=True)

    arquivo_saida = ARQUIVO_CSV.parent / "output/resultados_fronteira_pareto.csv"
    tabela.to_csv(arquivo_saida, index=False, encoding="utf-8-sig")
    print(f"\nTabela salva em: {arquivo_saida}")

    # Gráfico da fronteira de Pareto.
    volumes = tabela["Volume (m³)"]
    faturamentos = tabela["Faturamento (R$)"]

    plt.figure(figsize=(10, 6))
    plt.scatter(
        volumes,
        faturamentos,
        label="Soluções não dominadas",
        zorder=3
    )
    plt.plot(
        volumes,
        faturamentos,
        linestyle="--",
        alpha=0.6,
        label="Fronteira ordenada por volume"
    )
    plt.xlabel("Volume total ocupado (m³) — minimizar")
    plt.ylabel("Valor total faturado (R$) — maximizar")
    plt.title("Tema 03 — Fronteira de Pareto do carregamento")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    arquivo_grafico = ARQUIVO_CSV.parent / "output/fronteira_pareto.png"
    plt.savefig(arquivo_grafico, dpi=300)
    print(f"Gráfico salvo em: {arquivo_grafico}")
    plt.show()


def imprimir_alternativa(alternativa):
    print(f"  Lotes: {alternativa['IDs dos lotes']}")
    print(f"  Cargas: {alternativa['Cargas selecionadas']}")
    print(f"  Quantidade de lotes: {int(alternativa['Quantidade de lotes'])}")
    print(f"  Volume: {alternativa['Volume (m³)']:.3f} m³")
    print(f"  Faturamento: R$ {alternativa['Faturamento (R$)']:.2f}")
    print(
        "  Faturamento por m³: "
        f"R$ {alternativa['Faturamento por m³ (R$/m³)']:.2f}"
    )


def main():
    print("Tema 03 — NSGA-II para seleção de cargas")
    print(f"Arquivo: {ARQUIVO_CSV.name}")
    print(f"Quantidade de lotes: {NUM_ITENS}")
    print(f"Tamanho da população: {TAMANHO_POPULACAO}")
    print(f"Número de gerações: {NUM_GERACOES}")
    print(f"Taxa de mutação por gene: {TAXA_MUTACAO:.4f}")
    print("Capacidade máxima: não definida (sem restrição de capacidade).")

    pareto = executar_nsga2()
    apresentar_resultados(pareto)


if __name__ == "__main__":
    main()
