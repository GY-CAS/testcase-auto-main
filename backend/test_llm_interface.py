
import asyncio
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.core.config import settings
from app.agents.factory import agent_factory
from app.core.llms import get_llm_model_client
from autogen_core import CancellationToken
from autogen_core.models import UserMessage as CoreUserMessage
from autogen_agentchat.messages import TextMessage

async def test_generic_llm_interface():
    print("Testing Generic LLM Interface...")
    print(f"Current LLM_MODEL: {settings.LLM_MODEL}")
    print(f"Current LLM_BASE_URL: {settings.LLM_BASE_URL}")

    try:
        # Test 1: Create client directly
        print("\n[Test 1] Creating LLM client directly...")
        client = get_llm_model_client()
        print(f"Client created successfully.")
        
        # Test 2: Create client with specific model name
        print("\n[Test 2] Creating LLM client with specific model name 'qwen-plus'...")
        client_custom = get_llm_model_client(model_name="qwen-plus")
        print(f"Client created successfully.")

        # Test 3: Create agent via factory with default settings (should use LLM_MODEL)
        print("\n[Test 3] Creating agent via factory (default)...")
        agent_default = agent_factory.create_assistant_agent(
            name="test_agent_default",
            system_message="test",
            model_client_type=None 
        )
        print(f"Agent created.")
        
        # Test 4: Create agent via factory with explicit model name
        print("\n[Test 4] Creating agent via factory (explicit 'qwen-plus')...")
        agent_custom = agent_factory.create_assistant_agent(
            name="test_agent_custom",
            system_message="test",
            model_client_type="qwen-plus"
        )
        print(f"Agent created.")

        # Test 5: Chat Completion
        print("\n[Test 5] Testing Chat Completion (Hello)...")
        try:
            # Use the client from Test 1
            response = await client.create([CoreUserMessage(content="Hello, are you working?", source="user")], cancellation_token=CancellationToken())
            print(f"Model Response: {response.content}")
        except Exception as e:
            print(f"Test 5 Failed: {str(e)}")
            print("Tip: Please check your LLM_API_KEY in .env file.")

        # Test 6: Agent Tool Calling
        print("\n[Test 6] Testing Agent Tool Calling...")
        
        async def get_weather(city: str) -> str:
            """Get weather for a city."""
            print(f"--- Tool get_weather called for {city} ---")
            return f"The weather in {city} is sunny."

        try:
            agent_with_tools = agent_factory.create_assistant_agent(
                name="tool_agent",
                system_message="You are a helpful assistant. Use tools when needed.",
                model_client_type=None, # Use default model
                tools=[get_weather],
            )
            
            print("Sending message: 'What is the weather in Seattle?'")
            response = await agent_with_tools.on_messages(
                [TextMessage(content="What is the weather in Seattle?", source="user")],
                cancellation_token=CancellationToken()
            )
            
            print(f"Agent Response Content: {response.chat_message.content}")
        except Exception as e:
            print(f"Test 6 Failed: {str(e)}")

        print("\nAll tests finished!")

    except Exception as e:
        print(f"\nTest failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_generic_llm_interface())
