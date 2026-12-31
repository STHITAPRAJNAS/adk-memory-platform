import sys
from agentic_memory_sdk import *  # noqa: F401,F403
from agentic_memory_sdk import __all__  # noqa: F401
from agentic_memory_sdk import (
    act_r,
    adapter_registry,
    adapters,
    adk_integration,
    auth,
    background_tasks,
    cli,
    governance,
    harmonic,
    langgraph_integration,
    llm_extractors,
    models,
    ontology_loader,
    ports,
    security,
    semantic_cache,
    server,
    service,
)

# Register submodule aliases so `from agentic_composite_memory.<submodule> import ...` works seamlessly
for _sub_name, _sub_mod in (
    ("act_r", act_r),
    ("adapter_registry", adapter_registry),
    ("adapters", adapters),
    ("adk_integration", adk_integration),
    ("auth", auth),
    ("background_tasks", background_tasks),
    ("cli", cli),
    ("governance", governance),
    ("harmonic", harmonic),
    ("langgraph_integration", langgraph_integration),
    ("llm_extractors", llm_extractors),
    ("models", models),
    ("ontology_loader", ontology_loader),
    ("ports", ports),
    ("security", security),
    ("semantic_cache", semantic_cache),
    ("server", server),
    ("service", service),
):
    sys.modules[f"{__name__}.{_sub_name}"] = _sub_mod

try:
    from agentic_memory_sdk import grpo_policy as _grpo_policy_mod

    sys.modules[f"{__name__}.grpo_policy"] = _grpo_policy_mod
except ImportError:
    pass
