# ruff: noqa: E501
import asyncio

import asyncpg
import httpx

DOCUMENTS = [
    # Renda Fixa
    "Treasury bonds (Tesouro Direto) are fixed-income securities issued by the Brazilian government. They are considered one of the safest investments because they are backed by the federal government. There are three main types: Tesouro Selic (post-fixed, follows the Selic rate), Tesouro Prefixado (fixed rate defined at purchase), and Tesouro IPCA+ (pays inflation plus a fixed rate).",
    "CDB (Certificado de Depósito Bancário) is a fixed-income security issued by banks. When you buy a CDB, you are lending money to the bank in exchange for interest. CDBs are protected by the FGC (Fundo Garantidor de Créditos) up to R$250,000 per institution per CPF. They can be pre-fixed, post-fixed (usually a percentage of CDI), or inflation-linked.",
    "LCI (Letra de Crédito Imobiliário) and LCA (Letra de Crédito do Agronegócio) are fixed-income bonds issued by banks to fund real estate and agribusiness sectors respectively. Their main advantage is tax exemption for individual investors — there is no income tax on returns. They are also covered by the FGC up to R$250,000.",
    "The Selic rate is the Brazilian base interest rate, set by the Central Bank's monetary policy committee (COPOM). It directly influences all other interest rates in the economy. When the Selic rises, fixed-income investments tend to yield more, while stocks may become less attractive. When it falls, the opposite tends to happen.",
    # Renda Variável
    "Stocks represent ownership shares in a company. When you buy a stock, you become a partial owner (shareholder) of that company. Returns come from two sources: capital gains (selling at a higher price than you bought) and dividends (a share of the company's profits distributed to shareholders). Stocks are traded on the stock exchange (B3 in Brazil).",
    "FIIs (Fundos de Investimento Imobiliário) are real estate investment trusts traded on the stock exchange. They pool money from multiple investors to invest in real estate assets like commercial buildings, shopping malls, or logistics warehouses. FIIs are required to distribute at least 95% of their profits as dividends, which are tax-exempt for individual investors.",
    "ETFs (Exchange-Traded Funds) are funds that replicate a market index and are traded on the stock exchange like stocks. For example, BOVA11 replicates the Ibovespa index. ETFs offer instant diversification at a low cost — by buying one ETF share, you get exposure to dozens or hundreds of assets. They are a good option for beginners who want broad market exposure.",
    # Conceitos gerais
    "Diversification is the strategy of spreading investments across different asset classes, sectors, and regions to reduce risk. The idea is that when one investment performs poorly, others may compensate. A common approach is to split between fixed income (for stability) and variable income (for growth potential), adjusting the proportion based on your risk profile and goals.",
    "The emergency fund is a financial reserve equivalent to 3 to 12 months of your living expenses, kept in a highly liquid and low-risk investment. Its purpose is to cover unexpected expenses like job loss, medical emergencies, or urgent repairs without having to sell long-term investments at a loss. Good options include Tesouro Selic and CDBs with daily liquidity.",
    "Compound interest is interest calculated on both the initial principal and the accumulated interest from previous periods. It is often called 'interest on interest'. For example, R$1,000 invested at 10% per year becomes R$1,100 after year one, R$1,210 after year two, and so on. Over long periods, compound interest creates exponential growth, which is why starting to invest early makes a significant difference.",
    "Risk profile classifies investors into three categories: conservative (prioritizes capital preservation, prefers fixed income), moderate (accepts some risk for better returns, mixes fixed and variable income), and aggressive (tolerates high volatility for potentially higher returns, heavier in stocks and other variable income). Knowing your profile helps build a portfolio aligned with your comfort level.",
    "Dollar-cost averaging (aporte regular) is the strategy of investing a fixed amount at regular intervals regardless of market conditions. Instead of trying to time the market (buy low, sell high), you buy consistently. When prices are low, your fixed amount buys more shares; when prices are high, it buys fewer. Over time, this averages out the cost and reduces the impact of short-term volatility.",
]


async def main():
    conn = await asyncpg.connect(
        "postgresql://assistant:assistant@localhost:5432/ai_financial_assistant"
    )

    async with httpx.AsyncClient(base_url="http://localhost:11434") as client:
        for doc in DOCUMENTS:
            print(f"Embedding: {doc[:60]}...")

            response = await client.post(
                "/api/embed",
                json={"model": "nomic-embed-text", "input": [doc]},
            )
            response.raise_for_status()
            embedding = response.json()["embeddings"][0]

            await conn.execute(
                "INSERT INTO documents (content, embedding) VALUES ($1, $2)",
                doc,
                str(embedding),
            )
            print("  Inserted!")

    total = await conn.fetchval("SELECT COUNT(*) FROM documents")
    print(f"\nDone! {total} documents seeded.")
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
