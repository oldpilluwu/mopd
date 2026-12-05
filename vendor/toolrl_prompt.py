"""Single-turn formatter adapted from ToolRL benchmarks/BFCL/rlla_qwen.py. See NOTICE.md."""

import json


json_string = """{\"name\": \"Tool name\", \"parameters\": {\"Parameter name\": \"Parameter content\", \"... ...\": \"... ...\"}}
{\"name\": \"... ...\", \"parameters\": {\"... ...\": \"... ...\", \"... ...\": \"... ...\"}}"""

# Define the system prompt as a constant
SYS = """You are a helpful multi-turn dialogue assistant capable of leveraging tool calls to solve user tasks and provide structured chat responses.

**Available Tools**
In your response, you can use the following tools:
{tools}

**Steps for Each Turn**
1. **Think:** Recall relevant context and analyze the current user goal.
2. **Decide on Tool Usage:** If a tool is needed, specify the tool and its parameters.
3. **Respond Appropriately:** If a response is needed, generate one while maintaining consistency across user queries.

**Output Format**
```plaintext
<think> Your thoughts and reasoning </think>
<tool_call>
{json_string}
...
</tool_call>
<response> AI's final response </response>
```

**Important Notes**
1. You must always include the `<think>` field to outline your reasoning. Provide at least one of `<tool_call>` or `<response>`. Decide whether to use `<tool_call>` (possibly multiple times), `<response>`, or both.
2. You can invoke multiple tool calls simultaneously in the `<tool_call>` fields. Each tool call should be a JSON object with a "name" field and an "parameters" field containing a dictionary of parameters. If no parameters are needed, leave the "parameters" field an empty dictionary.
3. Refer to the previous dialogue records in the history, including the user's queries, previous `<tool_call>`, `<response>`, and any tool feedback noted as `<obs>` (if exists).
"""


def format_prompt(messages, functions):
    tools = []
    for index, tool in enumerate(functions, 1):
        params = json.dumps(tool["parameters"].get("properties", {}))
        tools.append(f"{index}. Name: {tool['name']}\nDescription: {tool['description']}\nParameters: {params}")
    system = SYS.format(tools="\n".join(tools), json_string=json_string)
    user = "**Dialogue Records History**\n"
    for message in messages:
        if message["role"] == "system":
            system += "\n" + message["content"]
        elif message["role"] == "user":
            user += (f"<user> {message['content'].strip()}\nIf there's no appropriate tools to apply or "
                     "required parameters are missing, please directly inform me in your response without "
                     "any tool call, or call the tool with the name as 'None'. Otherwise, you should use "
                     "one or more necessary tool calls to complete the given task in this turn. </user>\n")
        else:
            raise ValueError(f"Unexpected BFCL single-turn role: {message['role']}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user.strip()}]
