import uuid
from ..schemas import AgentRunRequest, AgentRunResponse

# Safe v1 boundary: this records requests but does not claim to perform scientific reasoning.
def submit_agent_run(request: AgentRunRequest) -> AgentRunResponse:
    return AgentRunResponse(run_id=str(uuid.uuid4()),agent=request.agent,status="not_configured",
        message="Agent execution interface is ready. Connect and validate a model/provider and approved tools before enabling autonomous execution.")
