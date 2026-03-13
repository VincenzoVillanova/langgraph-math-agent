import asyncio
import operator
import json
import logging
import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    ToolMessage,
    SystemMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# ---> IMPORT MCP <---
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools

load_dotenv()
logging.basicConfig(level=logging.INFO)
MAX_ITERATIONS = 5


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    iterations: int


async def run_mcp_agent():

    # 1. PARAMETRI DI CONNESSIONE AL SERVER MCP
    # Il Client "accende" il server lanciando il comando Python
    server_params = StdioServerParameters(
        command="python",
        args=["server_mcp.py"],
    )

    logging.info("Avvio connessione al Server MCP...")

    # 2. CREAZIONE DELLA SESSIONE (Apertura del canale di comunicazione)
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 3. DISCOVERY DINAMICA DEI TOOL
            # Chiediamo al server: "Che tool hai?" e li passiamo a LangChain
            mcp_tools = await load_mcp_tools(session)
            tool_map = {t.name: t for t in mcp_tools}
            logging.info(f"Tool caricati dal server: {list(tool_map.keys())}")

            # 4. CONFIGURAZIONE LLM
            llm = ChatGoogleGenerativeAI(
                model="models/gemini-2.5-flash-lite",
                temperature=0.1,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
            )
            llm_with_tools = llm.bind_tools(mcp_tools)

            # =========================
            # NODI DEL GRAFO (Ora Asincroni)
            # =========================
            async def llm_node(state: AgentState):
                if state["iterations"] >= MAX_ITERATIONS:
                    return {
                        "messages": [SystemMessage(content="Limite iterazioni.")],
                        "iterations": state["iterations"],
                    }

                sys_msg = SystemMessage(
                    content="Sei un assistente. Usa i tool MCP per i calcoli. Rispondi testualmente."
                )
                messages = [sys_msg] + state["messages"]

                # Invocazione asincrona
                response = await llm_with_tools.ainvoke(messages)
                return {"messages": [response], "iterations": state["iterations"] + 1}

            async def tool_node(state: AgentState):
                last_message = state["messages"][-1]
                results = []

                for tool_call in last_message.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]

                    if tool_name not in tool_map:
                        results.append(
                            ToolMessage(
                                content="Tool non autorizzato",
                                tool_call_id=tool_call["id"],
                            )
                        )
                        continue

                    try:
                        # Esecuzione del tool SUL SERVER MCP tramite RPC asincrona
                        result = await tool_map[tool_name].ainvoke(tool_args)
                        results.append(
                            ToolMessage(
                                content=str(result), tool_call_id=tool_call["id"]
                            )
                        )
                    except Exception as e:
                        results.append(
                            ToolMessage(
                                content=json.dumps({"error": str(e)}),
                                tool_call_id=tool_call["id"],
                            )
                        )

                return {"messages": results, "iterations": state["iterations"]}

            def should_continue(state: AgentState):
                if state["iterations"] >= MAX_ITERATIONS:
                    return "end"
                last_message = state["messages"][-1]
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    return "tools"
                return "end"

            # =========================
            # COSTRUZIONE GRAFO
            # =========================
            workflow = StateGraph(AgentState)
            workflow.add_node("llm", llm_node)
            workflow.add_node("tools", tool_node)
            workflow.set_entry_point("llm")
            workflow.add_conditional_edges(
                "llm", should_continue, {"tools": "tools", "end": END}
            )
            workflow.add_edge("tools", "llm")
            app = workflow.compile()

            # =========================
            # TEST
            # =========================
            testo = input("\nInserisci un messaggio per l'agente MCP: ")
            if testo:
                result = await app.ainvoke(
                    {"messages": [HumanMessage(content=testo)], "iterations": 0}
                )

                print("\n--- RISPOSTA FINALE ---")
                print(result["messages"][-1].content)


if __name__ == "__main__":
    # Avviamo il loop asincrono
    asyncio.run(run_mcp_agent())
