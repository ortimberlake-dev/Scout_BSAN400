"""Scout Tools — all agent tools for The Keepsake's Scout agent."""

import pandas as pd
import sqlite3
from langchain.tools import tool


@tool
def get_expense_value(country: str) -> float:
    """
    Use this tool ONLY when the user asks for the expenses of the
    company for EXACTLY one specific country.
    DO NOT use this tool if the user is asking about multiple countries.
    """

    print("The agent is using get_expense_value tool")

    data = pd.read_csv("tool_files/The Keepsake expenses.csv")

    if country not in data['country'].values:
        return f"Invalid country name: {country}"

    value = data.loc[data['country'] == country, 'expenses']

    return float(value.iloc[0])


@tool
def combine_expenses(country1: str, country2: str) -> float:
    """
    Use this tool ONLY when asked to combine expenses for EXACTLY two countries.
    ALWAYS use this tool when asked to add expenses for two countries.
    """

    print("The agent is using combine_expenses tool")

    data = pd.read_csv("tool_files/The Keepsake expenses.csv")

    if country1 not in data['country'].values:
        return f"Invalid country name: {country1}"

    if country2 not in data['country'].values:
        return f"Invalid country name: {country2}"

    value1 = data.loc[data['country'] == country1, 'expenses']
    value2 = data.loc[data['country'] == country2, 'expenses']

    return float(value1.iloc[0]) + float(value2.iloc[0])


@tool
def query_transactions(sql_query: str) -> str:
    """
    Use this tool when the user asks questions that require querying transaction data.
    The tool executes a SQLite query on the company database and returns the results.

    The database has one table called raw_transactions with these columns:
    - InvoiceNo (TEXT): Invoice identifier
    - StockCode (TEXT): Product stock code
    - Description (TEXT): Product name/description
    - Quantity (INTEGER): Units ordered
    - InvoiceDate (TIMESTAMP): Date and time of transaction
    - UnitPrice (REAL): Price per unit
    - CustomerID (REAL): Customer identifier (nullable)
    - Country (TEXT): Country of the transaction
    - LineRevenue (REAL): Quantity x UnitPrice for that line

    Rules:
    - Only SELECT queries are allowed
    - Use LineRevenue for revenue calculations
    - Use strftime('%Y', InvoiceDate) for date filtering
    - Exclude rows where Quantity < 0 or UnitPrice <= 0 unless asking about returns
    - Always alias aggregated columns (e.g., SUM(LineRevenue) AS total_revenue)
    """

    print("The agent is using query_transactions tool")
    print(sql_query)

    if not sql_query.strip().upper().startswith("SELECT"):
        return "Only SELECT queries are allowed."

    conn = sqlite3.connect("tool_files/company.db")
    try:
        df = pd.read_sql_query(sql_query, conn)
        return df.to_string(index=False)
    except Exception as e:
        return f"Query error: {str(e)}"
    finally:
        conn.close()


@tool
def calculate_profit(revenue: float, expenses: float) -> float:
    """
    Use this tool to calculate profit for a specific country or time period.
    ONLY call this tool AFTER you have already retrieved both revenue and expenses
    as concrete numeric values using other tools.

    Required sequence:
    1. Call query_transactions to get total revenue (SUM of LineRevenue) for the country
    2. Call get_expense_value to get expenses for that same country
    3. Then call this tool with those two values to return profit

    DO NOT call this tool with estimated or assumed values — only use real numbers
    retrieved from other tools in the same conversation turn.

    Example trigger: "What is the profit for Germany?"
    """

    print("The agent is using calculate_profit tool")

    return revenue - expenses


# All tools bundled
all_tools = [get_expense_value, combine_expenses, query_transactions, calculate_profit]
