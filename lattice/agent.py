import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from .tools import delegate_task, list_sandbox_files, read_sandbox_file
from .utils import load_instructions

ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(ENV_FILE)

# Configuration
MODEL = os.getenv("AGENT_MODEL")
if not MODEL:
    raise RuntimeError(
        f"AGENT_MODEL is not set. Copy {ENV_FILE.with_name('.env.example')} to {ENV_FILE} "
        'and set AGENT_MODEL, e.g. AGENT_MODEL="openrouter/openai/gpt-5.5".'
    )

# Main agent
main_agent = LlmAgent(
    name="MainAgent",
    model=LiteLlm(model=MODEL),
    description="The main agent that makes sure the user's machine learning requests are successfully fulfilled",
    instruction=load_instructions("main_agent"),
    tools=[delegate_task, list_sandbox_files, read_sandbox_file],
    output_key="final_output",
)
