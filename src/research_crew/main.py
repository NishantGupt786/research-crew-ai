#!/usr/bin/env python
import os
import sys
import warnings
from datetime import datetime
from langfuse import get_client
from openinference.instrumentation.crewai import CrewAIInstrumentor
from openinference.instrumentation.litellm import LiteLLMInstrumentor
from research_crew.crew import ResearchCrew

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# ========== LANGFUSE CONFIG ==========
os.environ["LANGFUSE_PUBLIC_KEY"] = os.getenv("LANGFUSE_PUBLIC_KEY")
os.environ["LANGFUSE_SECRET_KEY"] = os.getenv("LANGFUSE_SECRET_KEY")
os.environ["LANGFUSE_HOST"] = "https://hipaa.cloud.langfuse.com"

# Initialize Langfuse client
langfuse = get_client()
if langfuse.auth_check():
    print("✅ Langfuse client authenticated successfully")
else:
    print("❌ Langfuse authentication failed. Check credentials.")

# Initialize instrumentation (must be done before running any CrewAI operations)
CrewAIInstrumentor().instrument(skip_dep_check=True)
LiteLLMInstrumentor().instrument()

# ========== CREW RUNNERS ==========
def run():
    inputs = {"topic": "Artificial Intelligence in Healthcare"}
    with langfuse.start_as_current_span(name="research-crew-run-trace"):
        result = ResearchCrew().crew().kickoff(inputs=inputs)
        print("\n\n=== FINAL REPORT ===\n\n")
        print(result.raw)
        print("\n\nReport has been saved to output/report.md")
    langfuse.flush()


def train():
    inputs = {"topic": "AI LLMs", "current_year": str(datetime.now().year)}
    try:
        with langfuse.start_as_current_span(name="research-crew-train-trace"):
            ResearchCrew().crew().train(
                n_iterations=int(sys.argv[1]),
                filename=sys.argv[2],
                inputs=inputs,
            )
        langfuse.flush()
    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    try:
        with langfuse.start_as_current_span(name="research-crew-replay-trace"):
            ResearchCrew().crew().replay(task_id=sys.argv[1])
        langfuse.flush()
    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


def test():
    inputs = {"topic": "AI LLMs", "current_year": str(datetime.now().year)}
    try:
        with langfuse.start_as_current_span(name="research-crew-test-trace"):
            ResearchCrew().crew().test(
                n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs
            )
        langfuse.flush()
    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "run":
        run()
    elif command == "train":
        train()
    elif command == "replay":
        replay()
    elif command == "test":
        test()
    else:
        print(f"Unknown command: {command}")
