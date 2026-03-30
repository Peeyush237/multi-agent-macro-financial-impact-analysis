Here is the content for your `EVAL.md` file. It is written to sound like a thoughtful, analytical breakdown from a senior engineer, addressing each of the prompt's requirements clearly and professionally.

***

# System Evaluation: MacroLens Agentic Workflow

## 1. Agent Persona & Architecture Rationale
**The Problem:** Translating a sudden macroeconomic shock (like a geopolitical conflict, natural disaster, or policy change) into actionable portfolio intelligence is a highly manual, multi-disciplinary process. It typically requires an economist to define the event, an equity analyst to map supply chains, and a quant to pull financial metrics. A single LLM prompt fails at this because it tends to hallucinate numbers or lose the thread of reasoning when handling too many distinct analytical lenses at once.

**The Solution & Agent Selection:** To solve this, the system uses a Supervisor-Worker architecture with three highly specialized agents, each restricted to a specific persona and toolset to prevent scope creep:

* **MacroScout (The Economist):** Solves the "context" problem. Before we can assess stock impact, we need to know the blast radius of the event. It uses web search tools to verify recent facts and find historical analogues, ensuring the downstream agents are operating on reality rather than hallucinated scenarios.
* **ExposureMapper (The Supply Chain/Equity Analyst):** Solves the "linkage" problem. It takes the broad macro context and narrows it down to specific entities, distinguishing between direct operational exposure and indirect supply chain exposure.
* **ImpactQuant (The Quantitative Researcher):** Solves the "hallucination" problem. LLMs are notoriously bad at guessing financial metrics. By restricting this agent to the `yfinance` tool, it is forced to ground the narrative in actual market caps, sectors, and historical price changes, providing an objective "Risk Score."

all this information is then passed to final node to synthesize the formatted answer.
---

## 2. Routing Logic: Skips and Loops
**Did the Supervisor ever skip an agent?**
Yes. The Supervisor was explicitly engineered with a "fast-path" heuristic (`is_company_query`). If a user submits a highly specific query (e.g., *"What is Apple's exposure to the new European Union tech tariffs?"*), the Supervisor detects the company-specific focus. It bypasses the broad `MacroScout` phase and routes directly to `ExposureMapper`. This skip logic saves token costs, reduces latency, and prevents the system from generating unnecessary high-level economic context when the user just wants stock-specific data.

**Did the system ever get stuck in a loop?**
In agentic workflows, looping is a common failure mode. During testing, the system can experience looping under two conditions:
1.  **Tool Failure (ReAct Loop):** If a tool like `DuckDuckGoSearchRun` times out or returns an error, a worker agent might repeatedly try to call the tool with slightly different syntax, getting stuck in a "Thought -> Action" loop.
2.  **State Write Failure (Supervisor Loop):** If a worker agent finishes but fails to properly format its output to update the `GraphState` (e.g., `exposure_report` remains `None`), the Supervisor will see that the state is still missing and route the task right back to the same agent. 

*Note: This is exactly why the `iteration_count > 8` failsafe was implemented. It guarantees that if the Supervisor gets trapped in a routing loop, it will gracefully degrade and force the graph to the `final` synthesis node rather than spinning infinitely.*

---

## 3. Optimization: Upgrading the Supervisor for Ambiguity
Currently, if a user submits a highly ambiguous query (e.g., *"What about the shipping thing?"*), the Supervisor assumes it is a macro event and blindly routes it to `MacroScout`. `MacroScout` will then waste time searching for vague terms, resulting in a poor-quality cascade through the rest of the agents.

**How to change the Supervisor's system prompt:**
To handle ambiguity more effectively, the Supervisor needs the ability to "reject" or "clarify" rather than just route. I would update the Supervisor's prompt and schema in the following ways:

* **Add an `Off-Topic` Route:** Instruct the Supervisor to evaluate relevance. *Prompt addition: "If the query is entirely unrelated to finance, economics, or market events (e.g., coding help, general trivia), route to 'final' immediately with a polite refusal."*
* **Add a `Clarify` Route:** Give the Supervisor a new permitted output step called `clarify`. *Prompt addition: "If the user's query is too vague to identify a specific macro event or company, select 'clarify'. Formulate a single, direct follow-up question to ask the user for more specifics before initiating the research pipeline."*
* **Confidence Scoring:** Require the Supervisor to output a `confidence_score` (1-10) alongside its route decision. If the LLM generates a score below a certain threshold (e.g., < 6), the API can intercept the request and return an error to the user asking for more detail, saving backend compute costs.


