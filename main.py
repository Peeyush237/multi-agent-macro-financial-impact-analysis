from __future__ import annotations

import os
from contextlib import ExitStack

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graph import build_graph


class ExecuteRequest(BaseModel):
    query: str = Field(..., min_length=3)
    session_id: str = Field(..., min_length=1)


class ExecuteResponse(BaseModel):
    final_brief: str
    execution_trace: list[str]
    token_usage: dict[str, int]


app = FastAPI(title="MacroLens AI", version="1.0.0")


load_dotenv()


def _ensure_groq_key() -> None:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        os.environ["GROQ_API_KEY"] = key
        return
    raise RuntimeError(
        "GROQ_API_KEY is missing. Set it in .env as GROQ_API_KEY=<your_key> "
        "or export it in the shell before starting the app."
    )


_ensure_groq_key()


_resource_stack = ExitStack()


try:
    from langgraph.checkpoint.sqlite import SqliteSaver

    checkpointer = _resource_stack.enter_context(SqliteSaver.from_conn_string("checkpoints.sqlite"))
except Exception as exc:
    raise RuntimeError(
        "Failed to initialize SQLite checkpointing. Ensure langgraph-checkpoint-sqlite is installed."
    ) from exc


graph = build_graph(checkpointer=checkpointer)


@app.post("/v1/execute", response_model=ExecuteResponse)
def execute(request: ExecuteRequest) -> ExecuteResponse:
    initial_state = {
        "query": request.query,
        "session_id": request.session_id,
        "macro_report": None,
        "exposure_report": None,
        "impact_report": None,
        "final_brief": None,
        "execution_trace": [],
        "iteration_count": 0,
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "messages": [],
    }

    try:
        final_state = graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": request.session_id}},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Execution failed: {exc}") from exc

    brief = final_state.get("final_brief")
    if not brief:
        raise HTTPException(status_code=500, detail="Graph execution completed without a final brief.")

    return ExecuteResponse(
        final_brief=brief,
        execution_trace=final_state.get("execution_trace", []),
        token_usage=final_state.get(
            "token_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        ),
    )


@app.on_event("shutdown")
def shutdown_event() -> None:
    _resource_stack.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
