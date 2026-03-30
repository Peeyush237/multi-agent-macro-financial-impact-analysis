import json
import re
from typing import Annotated, Any, Literal, TypedDict

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_experimental.tools import PythonREPLTool
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field


# State & Schemas


class GraphState(TypedDict):
    query: str
    session_id: str
    route: str  # Added for cleaner typing
    macro_report: str | None
    exposure_report: str | None
    impact_report: str | None
    final_brief: str | None
    execution_trace: list[str]
    iteration_count: int
    token_usage: dict[str, int]
    messages: Annotated[list[Any], add_messages]

class RouteDecision(BaseModel):
    next_step: Literal["macroscout", "exposuremapper", "impactquant", "final"]
    reason: str = Field(..., description="Why this route is chosen.")


# Utilities


def init_tokens() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

def track_tokens(current: dict[str, int], message: AIMessage | None) -> dict[str, int]:
    if not message:
        return current
    
    usage = {}
    metadata = getattr(message, "response_metadata", {}) or {}
    if isinstance(metadata, dict):
        usage = metadata.get("token_usage", {}) or {}
        
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        current[key] = current.get(key, 0) + int(usage.get(key, 0) or 0)
    return current

def is_company_query(query: str) -> bool:
    ticker_pattern = r"\b[A-Z]{1,5}\b"
    company_hint = any(
        phrase in query.lower()
        for phrase in ["exposure to", "impact on", "ticker", "stock", "company", "shares"]
    )
    return company_hint or re.search(ticker_pattern, query) is not None


# Tools Setup


ddg_search = DuckDuckGoSearchRun()
wiki_search = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=2000))
python_repl = PythonREPLTool()

@tool
def yfinance_event_impact(ticker: str, lookback_days: int = 365) -> str:
    """Fetch market data for a ticker to estimate historical sensitivity and financial impact."""
    import yfinance as yf
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        hist = stock.history(period=f"{max(30, lookback_days)}d")

        if hist.empty:
            return json.dumps({"ticker": ticker, "error": "No historical data available."})

        start_price = float(hist["Close"].iloc[0])
        end_price = float(hist["Close"].iloc[-1])
        pct_change = ((end_price - start_price) / start_price) * 100 if start_price else 0.0

        return json.dumps({
            "ticker": ticker,
            "sector": info.get("sector", "Unknown"),
            "market_cap": info.get("marketCap", "Unknown"),
            "one_year_price_change_pct": round(pct_change, 2),
            "current_price": round(float(end_price), 2),
        })
    except Exception as e:
        return json.dumps({"ticker": ticker, "error": str(e)})


# Agents & LLM Setup (Global instantiation for efficiency)


llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
router_llm = llm.with_structured_output(RouteDecision)

macro_agent = create_react_agent(
    llm,
    tools=[ddg_search, wiki_search],
    prompt=(
        "You are an elite Macroeconomic Strategist. Your job is to dissect global events "
        "(geopolitics, trade, disasters) and provide foundational context for financial analysis. "
        "ALWAYS use your search tools to verify recent events before answering. Do not hallucinate dates."
    ),
)

exposure_agent = create_react_agent(
    llm,
    tools=[ddg_search, wiki_search],
    prompt=(
        "You are a Supply Chain and Equity Analyst. Your expertise is identifying "
        "which publicly traded companies are exposed to global events. "
        "You must distinguish between DIRECT exposure (e.g., factories in the region) "
        "and INDIRECT exposure (e.g., reliant on suppliers in the region)."
    ),
)

impact_agent = create_react_agent(
    llm,
    tools=[yfinance_event_impact, python_repl],
    prompt=(
        "You are a Quantitative Researcher. Your role is to attach real data to market narratives. "
        "You MUST use the `yfinance_event_impact` tool to fetch real market caps, sectors, and "
        "price changes for the tickers provided in the exposure report. Do NOT make up financial metrics."
    ),
)


# Graph Nodes


def supervisor_node(state: GraphState) -> dict[str, Any]:
    iteration = state.get("iteration_count", 0) + 1
    trace = list(state.get("execution_trace", []))

    if iteration > 8:
        trace.append("Supervisor Failsafe: Max iterations reached, forcing final brief.")
        return {"iteration_count": iteration, "execution_trace": trace, "route": "final"}

    query = state["query"]
    snapshot = {
        "has_macro_report": bool(state.get("macro_report")),
        "has_exposure_report": bool(state.get("exposure_report")),
        "has_impact_report": bool(state.get("impact_report")),
        "specific_company_query": is_company_query(query),
    }

    decision_prompt = (
        "You are the Lead Portfolio Manager orchestrating a team of financial analysts. "
        "Your job is to route the workflow based on missing intelligence.\n\n"
        "RULES:\n"
        "1. If 'has_macro_report' is false AND the query is a broad event, route to 'macroscout'.\n"
        "2. If 'specific_company_query' is true, you MAY skip 'macroscout' and go straight to 'exposuremapper'.\n"
        "3. If 'has_exposure_report' is false, route to 'exposuremapper'.\n"
        "4. If 'has_impact_report' is false, route to 'impactquant'.\n"
        "5. If all reports are present, route to 'final'.\n\n"
        f"User Query: {query}\n"
        f"Current State: {json.dumps(snapshot)}\n"
    )

    try:
        decision = router_llm.invoke(decision_prompt)
        route, reason = decision.next_step, decision.reason
    except Exception:
        if not state.get("macro_report") and not is_company_query(query):
            route, reason = "macroscout", "Fallback: Need macro context."
        elif not state.get("exposure_report"):
            route, reason = "exposuremapper", "Fallback: Need exposure map."
        elif not state.get("impact_report"):
            route, reason = "impactquant", "Fallback: Need quant impact."
        else:
            route, reason = "final", "Fallback: Moving to synthesis."

    trace.append(f"Supervisor routed to [{route}] because: {reason}")
    return {"iteration_count": iteration, "execution_trace": trace, "route": route}


def macro_node(state: GraphState) -> dict[str, Any]:
    prompt = (
        f"Analyze this query: '{state['query']}'\n\n"
        "Produce a crisp, institutional-grade Event Intelligence Note. "
        "Use Markdown formatting with the following exact headings:\n"
        "### 1. Event Classification (e.g., POLICY, CONFLICT, DISASTER)\n"
        "### 2. Primary Geographies Affected\n"
        "### 3. Primary Sectors Affected\n"
        "### 4. Historical Analogues (Provide 1-2 past similar events and their market impact)\n"
        "Keep it factual, concise, and focused on economic realities."
    )
    result = macro_agent.invoke({"messages": [("user", prompt)]})
    last_msg = result["messages"][-1] if result.get("messages") else None
    
    trace = list(state.get("execution_trace", []))
    trace.append("MacroScout generated Event Intelligence Note.")

    return {
        "macro_report": getattr(last_msg, "content", ""),
        "execution_trace": trace,
        "token_usage": track_tokens(dict(state.get("token_usage", init_tokens())), last_msg),
    }


def exposure_node(state: GraphState) -> dict[str, Any]:
    context = state.get("macro_report") or "No prior macro report provided."
    prompt = (
        f"User query: {state['query']}\n"
        f"Macro context: {context}\n\n"
        "Create a structured Company Exposure Map. Use a Markdown table or bullet points. "
        "You MUST identify at least 2 potential 'Losers' (negatively impacted) and "
        "2 potential 'Winners' (positively impacted or competitors who gain market share). "
        "For every company, provide:\n"
        "- Company Name & Ticker Symbol\n"
        "- Exposure Type (Direct/Indirect)\n"
        "- The specific mechanism of impact (e.g., 'Revenue relies 40% on targeted tariffs')."
    )
    result = exposure_agent.invoke({"messages": [("user", prompt)]})
    last_msg = result["messages"][-1] if result.get("messages") else None
    
    trace = list(state.get("execution_trace", []))
    trace.append("ExposureMapper generated Company List.")

    return {
        "exposure_report": getattr(last_msg, "content", ""),
        "execution_trace": trace,
        "token_usage": track_tokens(dict(state.get("token_usage", init_tokens())), last_msg),
    }


def impact_node(state: GraphState) -> dict[str, Any]:
    exposure_context = state.get("exposure_report") or "No exposure report available."
    prompt = (
        f"Exposure mapping: {exposure_context}\n\n"
        "1. Extract the ticker symbols from the exposure map.\n"
        "2. Run the `yfinance_event_impact` tool on the most important tickers.\n"
        "3. Output a Quantitative Risk Summary. For each company, assign a 'Risk Score' (1-10) "
        "based on the data you retrieved and briefly justify the score based on their market cap and recent price action."
    )
    result = impact_agent.invoke({"messages": [("user", prompt)]})
    last_msg = result["messages"][-1] if result.get("messages") else None
    
    trace = list(state.get("execution_trace", []))
    trace.append("ImpactQuant gathered financial metrics.")

    return {
        "impact_report": getattr(last_msg, "content", ""),
        "execution_trace": trace,
        "token_usage": track_tokens(dict(state.get("token_usage", init_tokens())), last_msg),
    }


def final_node(state: GraphState) -> dict[str, Any]:
    prompt = (
        "You are the Chief Investment Officer. Synthesize the following intelligence reports "
        "into a final, highly readable 'MACRO SHOCK DECISION BRIEF' for portfolio managers.\n\n"
        f"--- MACRO CONTEXT ---\n{state.get('macro_report') or 'N/A'}\n\n"
        f"--- EXPOSURE MAP ---\n{state.get('exposure_report') or 'N/A'}\n\n"
        f"--- QUANTITATIVE IMPACT ---\n{state.get('impact_report') or 'N/A'}\n\n"
        "FORMAT REQUIREMENTS:\n"
        "Start with an 'Executive Summary'. Then, combine the insights seamlessly without "
        "referencing 'Report 1' or 'Report 2'. Conclude with a 'Key Risks / Caveats' section. "
        "Use bold text, bullet points, and clean spacing."
    )
    response = llm.invoke(prompt)
    
    trace = list(state.get("execution_trace", []))
    trace.append("Final Synthesizer generated Decision Brief.")

    return {
        "final_brief": response.content,
        "execution_trace": trace,
        "token_usage": track_tokens(dict(state.get("token_usage", init_tokens())), response),
    }


# Graph Routing & Compilation


def route_workflow(state: GraphState) -> str:
    return state.get("route", "final")

def build_graph(checkpointer: Any | None = None):
    workflow = StateGraph(GraphState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("macroscout", macro_node)
    workflow.add_node("exposuremapper", exposure_node)
    workflow.add_node("impactquant", impact_node)
    workflow.add_node("final", final_node)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_workflow,
        {
            "macroscout": "macroscout",
            "exposuremapper": "exposuremapper",
            "impactquant": "impactquant",
            "final": "final",
        },
    )

    workflow.add_edge("macroscout", "supervisor")
    workflow.add_edge("exposuremapper", "supervisor")
    workflow.add_edge("impactquant", "supervisor")
    workflow.add_edge("final", END)

    return workflow.compile(checkpointer=checkpointer)