import numpy as np, matplotlib.pyplot as plt, pandas as pd
import random
import math


# ============================================================
# 1. CARREGAMENTO DOS DADOS E PARÂMETROS
# ============================================================

# Carrega os dados dos itens disponíveis.
df = pd.read_csv("./tema03_carga_caminhao.csv")

# Quantidade de itens disponíveis.
NUM_ITENS = len(df)

# Capacidade máxima do caminhão em metros cúbicos.
CAPACIDADE_MAX = math.inf

# Parâmetros do algoritmo genético.
TAMANHO_POPULACAO = 80
NUM_GERACOES = 50
TAXA_MUTACAO = 0.08


# ============================================================
# 2. FUNÇÃO DE AVALIAÇÃO
# ============================================================

def avaliar(chrom):
    """
    Calcula o volume ocupado e o lucro total de uma solução.

    Cada gene do cromossomo representa um item:
    1 = item selecionado
    0 = item não selecionado

    Soluções vazias ou que excedem a capacidade são inválidas.
    """

    # Calcula o volume total dos itens selecionados.
    volume = sum(
        df.iloc[i]["Volume_Ocupado_m3"]
        for i, gene in enumerate(chrom)
        if gene == 1
    )

    # Calcula o lucro total dos itens selecionados.
    lucro = sum(
        df.iloc[i]["Valor_Mercadoria_R$"]
        for i, gene in enumerate(chrom)
        if gene == 1
    )

    # Penaliza soluções inválidas.
    if volume > CAPACIDADE_MAX or volume == 0:
        return 1e9, 0.0

    # Objetivo 1: minimizar o volume ocupado.
    # Objetivo 2: maximizar o lucro.
    return volume, lucro


# ============================================================
# 3. COMPARAÇÃO DE SOLUÇÕES
# ============================================================

def domina(a, b):
    """
    Verifica se a solução A domina a solução B.

    A domina B quando:
    - ocupa um volume menor ou igual;
    - gera um lucro maior ou igual;
    - é estritamente melhor em pelo menos um objetivo.
    """

    volume_a, lucro_a = a["fit"]
    volume_b, lucro_b = b["fit"]

    return (
        volume_a <= volume_b
        and lucro_a >= lucro_b
        and (
            volume_a < volume_b
            or lucro_a > lucro_b
        )
    )


# ============================================================
# 4. IDENTIFICAÇÃO DO FRONT DE PARETO
# ============================================================

def obter_pareto(populacao):
    """
    Retorna as soluções válidas que não são dominadas
    por nenhum outro indivíduo da população.
    """

    return [
        individuo
        for individuo in populacao
        if individuo["fit"][0] < 1e9
        and not any(
            domina(outro, individuo)
            for outro in populacao
            if outro is not individuo
        )
    ]


# ============================================================
# 5. GERAÇÃO DA POPULAÇÃO INICIAL
# ============================================================

populacao = [
    {
        "chrom": [
            1 if random.random() < 0.3 else 0
            for _ in range(NUM_ITENS)
        ]
    }
    for _ in range(TAMANHO_POPULACAO)
]

# Avalia cada indivíduo da população inicial.
for individuo in populacao:
    individuo["fit"] = avaliar(individuo["chrom"])


# ============================================================
# 6. EVOLUÇÃO DA POPULAÇÃO
# ============================================================

for geracao in range(NUM_GERACOES):

    filhos = []

    # Gera descendentes até atingir o tamanho desejado.
    while len(filhos) < TAMANHO_POPULACAO:

        # ----------------------------------------------------
        # 6.1. Seleção dos pais por torneio
        # ----------------------------------------------------

        p1, p2 = random.sample(populacao, 2)
        pai1 = p1 if domina(p1, p2) else p2

        p3, p4 = random.sample(populacao, 2)
        pai2 = p3 if domina(p3, p4) else p4

        # ----------------------------------------------------
        # 6.2. Cruzamento de um ponto
        # ----------------------------------------------------

        if NUM_ITENS >= 2:
            ponto = random.randint(1, NUM_ITENS - 1)

            cromossomo_filho = (
                pai1["chrom"][:ponto]
                + pai2["chrom"][ponto:]
            )
        else:
            # Não existe ponto de corte para um único item.
            cromossomo_filho = pai1["chrom"][:]

        # ----------------------------------------------------
        # 6.3. Mutação
        # ----------------------------------------------------

        for i in range(NUM_ITENS):
            if random.random() < TAXA_MUTACAO:
                # Inverte o gene: 0 vira 1 e 1 vira 0.
                cromossomo_filho[i] = 1 - cromossomo_filho[i]

        # ----------------------------------------------------
        # 6.4. Avaliação do descendente
        # ----------------------------------------------------

        filhos.append({
            "chrom": cromossomo_filho,
            "fit": avaliar(cromossomo_filho)
        })

    # --------------------------------------------------------
    # 6.5. Seleção da próxima geração
    # --------------------------------------------------------

    # Combina pais e filhos, identifica soluções não dominadas
    # e limita a população ao tamanho configurado.
    candidatos = obter_pareto(populacao + filhos)

    # Remove cromossomos duplicados.
    unicos = {
        tuple(individuo["chrom"]): individuo
        for individuo in candidatos
    }

    populacao = list(unicos.values())[:TAMANHO_POPULACAO]

    # Completa a população se houver menos indivíduos que o
    # tamanho desejado, utilizando os melhores candidatos
    # restantes da união entre pais e filhos.
    if len(populacao) < TAMANHO_POPULACAO:
        selecionados = {
            tuple(individuo["chrom"])
            for individuo in populacao
        }

        for individuo in populacao + filhos:
            chave = tuple(individuo["chrom"])

            if chave not in selecionados:
                populacao.append(individuo)
                selecionados.add(chave)

            if len(populacao) == TAMANHO_POPULACAO:
                break


# ============================================================
# 7. EXTRAÇÃO E EXIBIÇÃO DAS SOLUÇÕES DE PARETO
# ============================================================

# Identifica as soluções não dominadas da população final.
pareto = obter_pareto(populacao)

# Ordena as soluções pelo volume ocupado.
pareto = sorted(
    pareto,
    key=lambda individuo: individuo["fit"][0]
)

individuos = []

# Exibe os resultados.
for individuo in pareto:

    volume, lucro = individuo["fit"]

    # Recupera os IDs dos itens selecionados.
    ids = [
        int(df.iloc[i]["ID"])
        for i, gene in enumerate(individuo["chrom"])
        if gene == 1
    ]

    nomes = [
            str(df.iloc[i]["Nome_Item"])
            for i, gene in enumerate(individuo["chrom"])
            if gene == 1
        ]

    # Calcula o lucro por metro cúbico.
    lucro_por_volume = lucro / volume if volume > 0 else 0

    individuos.append(
        {
            "IDs": ids,
            "Nomes": nomes,
            "Vol": volume,
            "Lucro": lucro,
            "RS/m3": lucro_por_volume
        }
    )

def ordena(elema):
    return elema["RS/m3"]

individuos = sorted(individuos, key=ordena, reverse=True)

melhor = individuos[0]

print(
    f"IDs: {melhor["IDs"]} | "
    f"Nomes: {melhor["Nomes"]} | " 
    f"Vol: {melhor["Vol"]:.2f} m³ | "
    f"Lucro: R$ {melhor["Lucro"]:.2f} | "
    f"R$/m³: R$ {melhor["RS/m3"]:.2f}"
)
