import asyncio
import json
import sys
from contextlib import AsyncExitStack
from typing import Any

from dotenv import load_dotenv
from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent, Tool
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from appconfig import config

load_dotenv()

LLAMA_CPP_HOST = config.llama_cpp_host
LLAMA_CPP_PORT = config.llama_cpp_port
LLAMA_CPP_MODEL = config.llama_cpp_model





def convert_tools_to_llama_cpp_format(tool: Tool) -> ChatCompletionToolParam:
    """Convert an MCP tool to llama.cpp's tool format."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "parameters": tool.input_schema,
        },
    }


# {
#         "type": "function",
#         "function": {
#           "name": "UserDetail",
#           "parameters": {
#             "type": "object",
#             "title": "UserDetail",
#             "properties": {
#               "name": {
#                 "title": "Name",
#                 "type": "string"
#               },
#               "age": {
#                 "title": "Age",
#                 "type": "integer"
#               }
#             },
#             "required": [ "name", "age" ]
#           }
#         }
#       }


class MCPClient:
    def __init__(self, filepath: str = "mcp.json"):
        self.client: Client | None = None
        self.exit_stack = AsyncExitStack()
        self.openai_client = AsyncOpenAI(
            api_key="llama_cpp",
            base_url=f"http://{LLAMA_CPP_HOST}:{LLAMA_CPP_PORT}/v1/",
        )
        self.config = self.read_config(filepath)

    def read_config(self, filepath: str) -> dict[str, Any]:
        """Read configuration from mcp.json."""
        with open(filepath) as config_file:
            data = json.load(config_file)

        servers = data["mcpServers"]
        return servers[next(iter(servers))]

    def get_config_url(self) -> str:
        """Return the configured Streamable HTTP URL."""
        url = self.config["url"]
        if not isinstance(url, str):
            raise TypeError("The configured MCP server URL must be a string")
        return url

    async def connect_to_server(self, server: str | StdioServerParameters) -> None:
        """Connect to an MCP server over Streamable HTTP or stdio."""
        if isinstance(server, str) and server.endswith((".py", ".js")):
            is_python = server.endswith(".py")
            server = StdioServerParameters(
                command=sys.executable if is_python else "node",
                args=[server],
                env=None,
            )

        self.client = await self.exit_stack.enter_async_context(Client(server))
        response = await self.client.list_tools()
        print(
            "\nConnected to server with tools:", [tool.name for tool in response.tools]
        )

    @staticmethod
    def get_tool_result_text(result: CallToolResult) -> str:
        """Convert an MCP tool result to text for the model."""
        if result.structured_content is not None:
            return json.dumps(
                result.structured_content, ensure_ascii=False, default=str
            )

        text_content = [
            item.text for item in result.content if isinstance(item, TextContent)
        ]
        if text_content:
            return "\n".join(text_content)
        if result.content:
            raise ValueError("Unsupported content type from tool")
        return "Tool returned no content"

    async def process_query(self, query: str) -> str:
        """Process a query using llama.cpp and available MCP tools."""
        if self.client is None:
            raise RuntimeError("Not connected to any MCP server")

        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": query}
        ]
        response = await self.client.list_tools()
        llama_cpp_tools = [
            convert_tools_to_llama_cpp_format(tool) for tool in response.tools
        ]

        response = await self.openai_client.chat.completions.create(
            model=LLAMA_CPP_MODEL, messages=messages, tools=llama_cpp_tools
        )

        final_text = []
        message = response.choices[0].message
        if message.content:
            final_text.append(message.content)

        if message.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                        for tool_call in message.tool_calls
                        if tool_call.type == "function"
                    ],
                }
            )
            for tool_call in message.tool_calls:
                if tool_call.type != "function":
                    raise TypeError("Only function tool calls are supported")
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                if not isinstance(tool_args, dict):
                    raise TypeError("Tool call arguments must be a JSON object")
                result = await self.client.call_tool(tool_name, tool_args)
                final_text.append(f"[Calling tool {tool_name} with args {tool_args}]")
                messages.append(
                    {
                        "role": "tool",
                        "content": self.get_tool_result_text(result),
                        "tool_call_id": tool_call.id,
                    }
                )

            response = await self.openai_client.chat.completions.create(
                model=LLAMA_CPP_MODEL, messages=messages
            )
            if response.choices[0].message.content:
                final_text.append(response.choices[0].message.content)

        return "\n".join(final_text)

    async def chat_loop(self) -> None:
        """Run an interactive chat loop."""
        print("\nMCP Client Started!")
        print("Type your queries or 'quit' to exit.")

        while True:
            try:
                query = input("\nQuery: ").strip()

                if query.lower() == "quit":
                    break

                response = await self.process_query(query)
                print("\n" + response)

            except Exception as e:
                print(f"\nError: {e!s}")

    async def cleanup(self) -> None:
        """Clean up resources."""
        await self.exit_stack.aclose()
        await self.openai_client.close()


async def main() -> None:
    client = MCPClient()
    try:
        await client.connect_to_server(client.get_config_url())
        await client.chat_loop()
    finally:
        await client.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
