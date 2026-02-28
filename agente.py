# =========================
# IMPORT
# =========================
from typing import TypedDict, Annotated
import operator
import json
import logging
from dotenv import load_dotenv
import os

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    ToolMessage,
    SystemMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# =========================
# CONFIGURAZIONE
# =========================
load_dotenv()

logging.basicConfig(level=logging.INFO)
MAX_ITERATIONS = 5  # Protezione anti-loop


# =========================
# TOOL SICURI
# =========================
@tool
def somma(a: float, b: float) -> float:
    """Calcola la somma tra due numeri."""
    return a + b


@tool
def differenza(a: float, b: float) -> float:
    """Calcola la differenza tra due numeri."""
    return a - b


tools = [somma, differenza]
tool_map = {t.name: t for t in tools}


# =========================
# MODELLO
# =========================
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash-lite",
    temperature=0.1,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

llm_with_tools = llm.bind_tools(tools)


# =========================
# STATE
# =========================
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    iterations: int


# =========================
# NODO LLM
# =========================
def llm_node(state: AgentState):

    if state["iterations"] >= MAX_ITERATIONS:
        logging.warning("Raggiunto limite massimo iterazioni.")
        return {
            "messages": [SystemMessage(content="Limite iterazioni raggiunto.")],
            "iterations": state["iterations"],
        }

    sys_msg = SystemMessage(
        content="""
Sei un assistente matematico preciso.

REGOLE:
1. Se servono calcoli, usa solo i tool autorizzati.
2. Non inventare funzioni.
3. Se non sei sicuro, chiedi chiarimenti.
4. Dopo aver usato un tool, fornisci SEMPRE una risposta testuale
   con il risultato. Esempio: "La somma di 5 e 2 è 7."
5. Non rispondere mai con contenuto vuoto.
"""
    )

    messages = [sys_msg] + state["messages"]

    logging.info("Invocazione LLM...")
    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response],
        "iterations": state["iterations"] + 1,
    }


# =========================
# NODO TOOL (con gestione errori)
# =========================
def tool_node(state: AgentState):

    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls

    results = []

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        if tool_name not in tool_map:
            logging.error(f"Tool non autorizzato: {tool_name}")
            results.append(
                ToolMessage(
                    content=json.dumps(
                        {"error": f"Tool '{tool_name}' non autorizzato."}
                    ),
                    tool_call_id=tool_call["id"],
                )
            )
            continue

        try:
            # Validazione base input
            if not all(isinstance(v, (int, float)) for v in tool_args.values()):
                raise ValueError("Input non numerico")

            result = tool_map[tool_name].invoke(tool_args)

            logging.info(f"Tool {tool_name} eseguito con risultato: {result}")

            results.append(
                ToolMessage(
                    content=json.dumps({"result": result}),
                    tool_call_id=tool_call["id"],
                )
            )

        except Exception as e:
            logging.error(f"Errore tool {tool_name}: {str(e)}")
            results.append(
                ToolMessage(
                    content=json.dumps({"error": str(e)}),
                    tool_call_id=tool_call["id"],
                )
            )

    return {"messages": results, "iterations": state["iterations"]}


# =========================
# ROUTING CON CONTROLLO
# =========================
def should_continue(state: AgentState):

    if state["iterations"] >= MAX_ITERATIONS:
        return "end"

    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "end"


# =========================
# GRAFO
# =========================
workflow = StateGraph(AgentState)

workflow.add_node("llm", llm_node)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("llm")

workflow.add_conditional_edges(
    "llm",
    should_continue,
    {
        "tools": "tools",
        "end": END,
    },
)

workflow.add_edge("tools", "llm")

app = workflow.compile()


# =========================
# STAMPA FORMATTATA
# =========================
def stampa_risultato(messages: list[BaseMessage]):
    print("\n--- RISULTATO ---\n")
    for msg in messages:
        print(f"[{msg.type.upper()}]")

        # Mostra tool calls se presenti (messaggi AI intermedi)
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"  → Tool call: {tc['name']}({tc['args']})")

        if msg.content:
            print(msg.content)
        else:
            print("(nessun contenuto testuale)")

        print("-" * 20)


# =========================
# TEST
# =========================
if __name__ == "__main__":

    testo = input("Inserisci un messaggio: ")

    if testo:
        result = app.invoke(
            {
                "messages": [HumanMessage(content=testo)],
                "iterations": 0,
            }
        )

        stampa_risultato(result["messages"])
